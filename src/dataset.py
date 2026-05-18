import os
from typing import Tuple
import torch
from torch.utils.data import Dataset, DataLoader


class CharDataset(Dataset):
    def __init__(self, data: str, tokenizer, block_size: int = 128):
        self.data = data
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.tokens = tokenizer.encode(data)

    def __len__(self):
        return max(0, len(self.tokens) - self.block_size)

    def __getitem__(self, idx):
        x = self.tokens[idx: idx + self.block_size]
        y = self.tokens[idx + 1: idx + 1 + self.block_size]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


def load_text(path: str) -> str:
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()


def get_dataloaders(data_path: str, tokenizer, block_size=128, batch_size=16, split=0.9) -> Tuple[DataLoader, DataLoader]:
    text = load_text(data_path)
    n = len(text)
    split_idx = int(n * split)
    train_text = text[:split_idx]
    val_text = text[split_idx:]
    train_ds = CharDataset(train_text, tokenizer, block_size)
    val_ds = CharDataset(val_text, tokenizer, block_size)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=True)
    return train_loader, val_loader
