import torch
import torch.nn as nn
from .layers import TokenEmbedding, PositionalEmbedding, LayerNorm
from .transformer import TransformerStack


class GPT(nn.Module):
    def __init__(self, vocab_size, block_size=128, n_layer=4, n_head=4, n_embd=128, dropout=0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.tok_emb = TokenEmbedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = TransformerStack(n_layer, n_embd, heads=n_head, dropout=dropout)
        self.ln_f = LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

    def forward(self, idx, targets=None):
        b, t = idx.size()
        assert t <= self.block_size, "Sequence length exceeds block size"
        tok = self.tok_emb(idx)
        pos = self.pos_emb(torch.arange(t, device=idx.device).unsqueeze(0))
        x = self.drop(tok + pos)
        x, attn_maps = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss, attn_maps
