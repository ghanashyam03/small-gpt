import torch.nn as nn
from .attention import MultiHeadSelfAttention
from .layers import LayerNorm, FeedForward


class TransformerBlock(nn.Module):
    def __init__(self, dim, heads=8, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.ln1 = LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, heads=heads, dropout=dropout)
        self.ln2 = LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ff = FeedForward(dim, hidden, dropout=dropout)

    def forward(self, x, mask=None):
        attn_out, attn_map = self.attn(self.ln1(x), mask=mask)
        x = x + attn_out
        x = x + self.ff(self.ln2(x))
        return x, attn_map


class TransformerStack(nn.Module):
    def __init__(self, depth, dim, heads=8, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.blocks = nn.ModuleList([TransformerBlock(dim, heads, mlp_ratio, dropout) for _ in range(depth)])

    def forward(self, x, mask=None):
        attn_maps = []
        for blk in self.blocks:
            x, attn = blk(x, mask=mask)
            attn_maps.append(attn)
        return x, attn_maps
