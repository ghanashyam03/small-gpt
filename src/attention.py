import torch
import torch.nn as nn
import torch.nn.functional as F


def causal_mask(seq_len, device):
    return torch.tril(torch.ones((seq_len, seq_len), device=device)).unsqueeze(0).unsqueeze(0)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim, heads=8, head_dim=None, dropout=0.1):
        super().__init__()
        self.heads = heads
        self.dim = dim
        self.head_dim = head_dim or (dim // heads)
        self.scale = self.head_dim ** -0.5
        inner = self.heads * self.head_dim
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(dropout))

    def forward(self, x, mask=None):
        b, t, d = x.shape
        qkv = self.to_qkv(x)  # b t (3*inner)
        qkv = qkv.reshape(b, t, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        # transpose for attention: b, heads, t, head_dim
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if mask is None:
            mask = causal_mask(t, x.device)
        scores = scores.masked_fill(mask[:, :, :t, :t] == 0, float('-inf'))

        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(b, t, -1)
        out = self.to_out(out)
        return out, attn
