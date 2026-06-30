from pathlib import Path
import random
import json
import torch
import os
from transformers import PreTrainedTokenizerBase
from torch.utils.data import Dataset

class PackedSFTDataset(Dataset):
    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):  # ty:ignore[invalid-method-override]
        return self.examples[idx]


def packed_sft_dataset(
    tokenizer: PreTrainedTokenizerBase,
    dataset_path: str | os.PathLike,
    seq_length: int,
    shuffle: bool,
) -> Dataset:
    template = Path("cs336_alignment/prompts/alpaca_sft.prompt").read_text(encoding="utf-8")

    docs = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            # 读取 jsonl
            row = json.loads(line)
            # tokenize prompt+response
            text = template.format(
                instruction=row["prompt"],
                response=row["response"],
            )
            docs.append(text)

    if shuffle:
        random.shuffle(docs)

    all_token_ids = []
    for text in docs:
        # 拼成 token 流
        token_ids = tokenizer.encode(text.rstrip())
        token_ids.append(tokenizer.eos_token_id)
        all_token_ids.extend(token_ids)
    
    examples = []
    # 按 seq_length+1 切块
    chunk_size = seq_length + 1
    for start in range(0, len(all_token_ids) - chunk_size + 1, seq_length):
        chunk = all_token_ids[start:start + chunk_size]
        # 每块构造 input_ids / labels
        examples.append({
            "input_ids": torch.tensor(chunk[:-1], dtype=torch.long),
            "labels": torch.tensor(chunk[1:], dtype=torch.long),
        })
    return PackedSFTDataset(examples)