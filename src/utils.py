import os
import torch
import math


def set_seed(seed: int):
    import random
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def top_k_logits(logits, k):
    if k == 0:
        return logits
    v, _ = torch.topk(logits, k)
    minv = v[:, -1].unsqueeze(-1)
    return torch.where(logits < minv, torch.full_like(logits, -float('Inf')), logits)


def save_checkpoint(state, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path: str, device='cpu'):
    return torch.load(path, map_location=device)
