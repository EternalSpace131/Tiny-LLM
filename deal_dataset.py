import os
import json
from tqdm import tqdm

# 数据路径
pretrain_data = r'DL\LLaMA2\data\pre_data\mobvoi_seq_monkey_general_open_corpus.jsonl'
output_pretrain_data = r'DL\LLaMA2\data_process\seq_monkey_datawhale.jsonl'

sft_data = r'DL\LLaMA2\data\sft_data\BelleGroup\train_3.5M_CN.json'
output_sft_data = r'DL\LLaMA2\data_process\BelleGroup_sft.jsonl'

ratio = 1


def split_text(text, chunk_size=512):
    """将文本按指定长度切分成块"""
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]


def process_pretrain_data():
    """处理预训练数据"""
    os.makedirs(os.path.dirname(output_pretrain_data), exist_ok=True)

    with open(output_pretrain_data, 'w', encoding='utf-8') as pretrain:
        with open(pretrain_data, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()
            lines = lines[:int(len(lines) * ratio)]

            for line in tqdm(lines, desc="Processing pretrain data"):
                try:
                    item = json.loads(line)
                    text = item['text']
                    chunks = split_text(text)

                    for chunk in chunks:
                        if chunk.strip():
                            pretrain.write(
                                json.dumps({'text': chunk}, ensure_ascii=False) + '\n'
                            )
                except Exception:
                    continue


def convert_message(data):
    """将原始SFT数据转换为标准chat格式"""
    message = [
        {"role": "system", "content": "你是一个AI助手"},
    ]

    for item in data:
        if item.get('from') == 'human':
            message.append({'role': 'user', 'content': item.get('value', '')})
        elif item.get('from') == 'assistant':
            message.append({'role': 'assistant', 'content': item.get('value', '')})

    return message


def process_sft_data():
    """处理SFT数据；如果SFT文件不存在，就自动跳过"""
    if not os.path.exists(sft_data):
        print(f"[Skip] SFT数据不存在：{sft_data}")
        return

    os.makedirs(os.path.dirname(output_sft_data), exist_ok=True)

    with open(output_sft_data, 'w', encoding='utf-8') as sft:
        with open(sft_data, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()
            lines = lines[:int(len(lines) * ratio)]

            for line in tqdm(lines, desc="Processing SFT data"):
                try:
                    item = json.loads(line)
                    message = convert_message(item['conversations'])
                    sft.write(json.dumps(message, ensure_ascii=False) + '\n')
                except Exception:
                    continue


if __name__ == '__main__':
    process_pretrain_data()
    process_sft_data()
    print("数据处理完成。")