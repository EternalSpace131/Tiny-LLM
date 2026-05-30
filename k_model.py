import torch
import torch.nn as nn
import math
import torch.nn.functional as F
from transformers import PretrainedConfig
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast
from typing import Optional

class ModelConfig(PretrainedConfig):
    model_type = "Tiny_k"
    def __init__(
        self,
        dim: int = 512, #模型维度
        n_layers: int = 8, #Transformer的层数，也就是DecoderLayer的层数
        n_heads: int = 8, #多头注意力机制的头数
        n_kv_heads: int = 4, #kv头的数量，用于GQA（多个Q head共享较少个KV）
        vocab_size: int = 6144, #词汇表大小
        hidden_dim: int = None, #隐藏层维度
        multiple_of: int = 64, #让MLP对齐到64的倍数，方便GPU计算
        norm_eps: int = 1e-5, #归一化的eps，防止出现0的错误
        max_seq_len: int = 256, #最大的序列长度
        dropout: float = 0.0, #dropout的概率
        flash_attn: bool = True , #是否使用Flash Attention(分块计算与重计算)
        **kwargs,
    ):
        self.dim = dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.multiple_of = multiple_of
        self.norm_eps = norm_eps
        self.max_seq_len = max_seq_len
        self.dropout = dropout
        self.flash_attn = flash_attn
        super().__init__(**kwargs)

class RMSNorm(nn.Module):
    def __init__(self, dim: int , eps: float):
        super().__init__()
        self.eps = eps
        #weight是一个可学习的参数，初始化为1
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self , x):
        #RMSNorm
        return x * torch.rsqrt(x.pow(2).mean(dim=-1 , keepdim=True) + self.eps)
        
    def forward(self , x):
        #x转为float类型并在Norm后转回原来的类型
        output = self._norm(x.float()).type_as(x)
        return output * self.weight
    
#GQA 把较少数量的 K/V heads 复制扩展到和 Q heads 一样多
def repeat_kv(x: torch.Tensor , n_rep: int) -> torch.Tensor:
    # n_rep = n_heads // n_kv_heads
    #x : [batch_size, seq_len, n_kv_heads, head_dim]
    batch_size , seq_len , n_kv_heads , head_dim = x.shape
    if n_rep == 1:
        return x
    
    #将较少的K/V heads复用给多个Q heads
    return (
        x[: , : , : , None , :]
        .expand(batch_size , seq_len , n_kv_heads , n_rep , head_dim)
        .reshape(batch_size , seq_len , n_kv_heads * n_rep , head_dim)
    )

#旋转嵌入,计算RoPE所需的sin与cos表
def precompute_freqs_cis(head_dim: int , seq_len: int , theta: float = 10000.0):
    """
    head_dim: Q head的维数
    seq_len:最大序列长度
    theta:RoPE频率基数 
    """
    #计算频率
    freqs = 1.0 / (theta ** (torch.arange(0 , head_dim , 2)[ : head_dim // 2].float() / head_dim))

    #生成从0到end的序列，也就是位置编号
    #device保证Tensor在同一设备
    t = torch.arange(seq_len , device=freqs.device)

    #计算外积
    freqs = torch.outer(t , freqs).float()

    #计算cos，sin ,得到实部与虚部
    freq_sin = torch.sin(freqs)
    freq_cos = torch.cos(freqs)

    return freq_cos , freq_sin

#调整freqs_cis的形状
def reshape_for_broadcast(freqs_cis: torch.Tensor , x: torch.Tensor):
    #x:[B , T , H , D]
    #freqs_cis:[T , D]
    ndim = x.ndim

    assert 0 <= 1 < ndim
    assert freqs_cis.shape == (x.shape[1] , x.shape[-1])

    #freqs_cis -> [1 , T , 1 , D]
    shape = [d if i == 1 or i == ndim - 1 else 1 for i , d in enumerate(x.shape)]

    return freqs_cis.view(shape)


#RoPE旋转嵌入,注入位置信息
def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
):
    #r为偶数维，i为奇数维
    xq_r , xq_i = xq.float().reshape(xq.shape[:-1] + (-1 , 2)).unbind(-1)
    xk_r , xk_i = xk.float().reshape(xk.shape[:-1] + (-1 , 2)).unbind(-1)

    freqs_cos = reshape_for_broadcast(freqs_cos, xq_r)
    freqs_sin = reshape_for_broadcast(freqs_sin, xq_r)

    xq_out_r = xq_r * freqs_cos - xq_i * freqs_sin
    xq_out_i = xq_r * freqs_sin + xq_i * freqs_cos
    xk_out_r = xk_r * freqs_cos - xk_i * freqs_sin
    xk_out_i = xk_r * freqs_sin + xk_i * freqs_cos

    xq_out = torch.stack([xq_out_r , xq_out_i] , dim=-1).flatten(3)
    xk_out = torch.stack([xk_out_r , xk_out_i] , dim=-1).flatten(3)

    return xq_out.type_as(xq) , xk_out.type_as(xk)


#组装LLaMA2 Attention
class Attention(nn.Module):
    def __init__(self, args: ModelConfig):
        super().__init__()

        self.n_kv_heads = args.n_heads if args.n_kv_heads is None else args.n_kv_heads

        assert args.n_heads % args.n_kv_heads == 0

        #模型并行处理大小
        model_parallel_size = 1
        #本地计算的头数
        self.n_local_heads = args.n_heads // model_parallel_size
        #本地的K/V头数
        self.n_local_kv_heads = args.n_kv_heads // model_parallel_size
        #扩展K/V尺寸的重复次数
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        #头的维度
        self.head_dim = args.dim // args.n_heads

        #权重矩阵
        self.wq = nn.Linear(args.dim , args.n_heads * self.head_dim , bias=False)
        self.wk = nn.Linear(args.dim , self.n_kv_heads * self.head_dim , bias=False)
        self.wv = nn.Linear(args.dim , self.n_kv_heads * self.head_dim , bias=False)
        #输出权重矩阵
        self.wo = nn.Linear(args.n_heads * self.head_dim , args.dim , bias=False)

        #dropout
        self.attn_dropout = nn.Dropout(args.dropout)
        self.resid_dropout = nn.Dropout(args.dropout)
        self.dropout = args.dropout

        #是否使用Flash Attention
        self.flash = hasattr(torch.nn.functional , 'scaled_dot_product_attention')

        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            # 创建一个上三角矩阵，用于遮蔽未来信息。
            mask = torch.full((1, 1, args.max_seq_len, args.max_seq_len), float("-inf"))
            mask = torch.triu(mask, diagonal=1)
            # 注册为模型的缓冲区
            self.register_buffer("mask", mask)

    def forward(self , x: torch.Tensor , freqs_cos: torch.Tensor , freqs_sin: torch.Tensor):
        bsz , seq_len , _ = x.shape

        xq , xk , xv = self.wq(x) , self.wk(x) , self.wv(x)

        xq = xq.view(bsz , seq_len , self.n_local_heads , self.head_dim)
        xk = xk.view(bsz , seq_len , self.n_local_kv_heads , self.head_dim)
        xv = xv.view(bsz , seq_len , self.n_local_kv_heads , self.head_dim)

        #RoPE
        xq , xk = apply_rotary_emb(xq , xk , freqs_cos , freqs_sin)

        #K/V扩展
        xk = repeat_kv(xk , self.n_rep)
        xv = repeat_kv(xv , self.n_rep)

        xq = xq.transpose(1 , 2)
        xk = xk.transpose(1 , 2)
        xv = xv.transpose(1 , 2)

        if self.flash:
            output = torch.nn.functional.scaled_dot_product_attention(
                xq,
                xk,
                xv,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True
            )
        else:
            #手动实现注意力机制
            scores = torch.matmul(xq , xk.transpose(-2 , -1)) / math.sqrt(self.head_dim)
            assert hasattr(self , 'mask')
            scores = scores + self.mask[: , : , :seq_len , :seq_len]
            scores = F.softmax(scores.float() , dim=-1).type_as(xq)
            scores = self.attn_dropout(scores)
            output = torch.matmul(scores , xv)

        #恢复维度
        output = output.transpose(1 , 2).contiguous().view(bsz , seq_len , -1)

        #最终投影回残差流
        output = self.wo(output)
        output = self.resid_dropout(output)
        return output
    
#构建MLP
class MLP(nn.Module):
    def __init__(self, dim: int , hidden_dim: int , multiple_of: int , dropout: float):
        super().__init__()
        # 如果没有指定隐藏层的维度，我们将其设置为输入维度的4倍
        # 然后将其减少到2/3，最后确保它是multiple_of的倍数
        if hidden_dim is None:
            hidden_dim = 4 * dim
            hidden_dim = int(2 * hidden_dim / 3)
            hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
        #定义三层线性变换，前两层dim->hidden_dim，第三层hidden_dim->dim
        self.w1 = nn.Linear(dim , hidden_dim , bias=False)
        self.w2 = nn.Linear(dim , hidden_dim , bias=False)
        self.w3 = nn.Linear(hidden_dim , dim , bias=False)

        self.dropout = nn.Dropout(dropout)

    def forward(self , x):
        return self.dropout(self.w3(F.silu(self.w1(x)) * self.w2(x)))


#构建DecoderLayer
class DecoderLayer(nn.Module):
    def __init__(self, layer_id: int , args: ModelConfig):
        super().__init__()

        self.n_heads = args.n_heads
        self.dim = args.dim
        self.head_dim = self.dim // self.n_heads

        self.attention = Attention(args)

        self.feed_forward = MLP(
            dim=args.dim,
            hidden_dim=args.hidden_dim,
            multiple_of=args.multiple_of,
            dropout=args.dropout,
        )

        self.layer_id = layer_id
        self.attention_norm = RMSNorm(args.dim , eps=args.norm_eps)
        self.ffn_norm = RMSNorm(args.dim , eps=args.norm_eps)

    def forward(self , x , freqs_cos , freqs_sin):
        h = x + self.attention.forward(self.attention_norm(x) , freqs_cos , freqs_sin)
        output = h + self.feed_forward.forward(self.ffn_norm(x))
        return output
    

#构建LLaMA2模型
class Transformer(PreTrainedModel):
    config_class = ModelConfig #配置类
    last_loss: Optional[torch.Tensor] #记录最后一次计算的loss

    def __init__(self, args: ModelConfig = None):
        super().__init__(args)

        #初始化参数
        self.args = args
        self.vocab_size = args.vocab_size
        self.n_layers = args.n_layers

        self.tok_embeddings = nn.Embedding(args.vocab_size , args.dim)
        self.dropout = nn.Dropout(args.dropout)
        self.layers = torch.nn.ModuleList()
        for layer_id in range(args.n_layers):
            self.layers.append(DecoderLayer(layer_id , args))
        self.norm = RMSNorm(args.dim , args.norm_eps)

        self.output = nn.Linear(args.dim , args.vocab_size , bias=False)
        #词嵌入层的权重与输出层的权重共享
        self.tok_embeddings.weight = self.output.weight

        #预计算RoPE的频率
        freqs_cos , freqs_sin = precompute_freqs_cis(args.dim // args.n_heads , args.max_seq_len)
        self.register_buffer("freqs_cos" , freqs_cos , persistent=False)
        self.register_buffer("freqs_sin" , freqs_sin , persistent=False)

        #初始化所有权重
        self.apply(self._init_weights)

        # 对残差投影进行特殊的缩放初始化       
        # 模型层数越深，残差路径累积越容易变大；
        # 缩小这些输出投影的初始化，可以让深层训练更稳定。
        for pn, p in self.named_parameters():
            if pn.endswith('w3.weight') or pn.endswith('wo.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * args.n_layers))

        # 初始化最后一次前向传播的损失属性
        self.last_loss = None
        self.OUT = CausalLMOutputWithPast()  # 输出容器
        self._no_split_modules = [name for name, _ in self.named_modules()]  # 不分割的模块列表

    def forward(self , tokens: torch.Tensor , targets: Optional[torch.Tensor] = None , **kwargs):
        """
        - tokens: Optional[torch.Tensor], 输入 token 张量。
        - targets: Optional[torch.Tensor], 目标 token 张量。
        - kv_cache: bool, 是否使用键值缓存。
        - kwargs: 其他关键字参数。
        - self.OUT: CausalLMOutputWithPast, 包含 logits 和损失。
        """
        if 'input_ids' in kwargs:
            tokens = kwargs['input_ids']
        if 'labels' in kwargs:
            targets = kwargs['labels']

        _bsz , seqlen = tokens.shape

        #通过词嵌入层与dropout‘
        h = self.tok_embeddings(tokens)
        h = self.dropout(h)

        #获取相对位置嵌入的频率
        freqs_cos = self.freqs_cos[:seqlen]
        freqs_sin = self.freqs_sin[:seqlen]

        for layer in self.layers:
            h = layer(h , freqs_cos , freqs_sin)
        h = self.norm(h)

        if targets is not None:
            logits = self.output(h)
            self.last_loss = F.cross_entropy(
                logits.view(-1 , logits.size(-1)), 
                targets.view(-1),
                ignore_index=0,
                reduction='none',
            )
        else:
            logits = self.output(h[: , [-1] , :])
            self.last_loss = None

        # 设置输出
        self.OUT.__setitem__('logits', logits)
        self.OUT.__setitem__('last_loss', self.last_loss)
        return self.OUT

    @torch.inference_mode()
    def generate(self, idx, stop_id=None, max_new_tokens=256, temperature=1.0, top_k=None):
        """
        给定输入序列 idx（形状为 (bz,seq_len) 的长整型张量），通过多次生成新 token 来完成序列。
        在 model.eval() 模式下运行。效率较低的采样版本，没有使用键k/v cache。
        """
        index = idx.shape[1]
        for _ in range(max_new_tokens):
            # 如果序列上下文过长，截断它到最大长度
            idx_cond = idx if idx.size(1) <= self.args.max_seq_len else idx[:, -self.args.max_seq_len:]
            
            # 前向传播获取序列中最后一个位置的 logits
            logits = self(idx_cond).logits
            logits = logits[:, -1, :] # 只保留最后一个时间步的输出
            
            if temperature == 0.0:
                # 选择最有可能的索引
                _, idx_next = torch.topk(logits, k=1, dim=-1)
            else:
                # 缩放 logits 并应用 softmax
                logits = logits / temperature
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float('Inf')
                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)
            

            if stop_id is not None and idx_next.item() == stop_id:
                break

            # 将采样的索引添加到序列中并继续
            idx = torch.cat((idx, idx_next), dim=1)

        return idx[:, index:] # 只返回生成的token