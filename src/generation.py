import torch
import torch.nn.functional as F


@torch.no_grad()
def generate(model, idx, max_new_tokens=100, temperature=1.0, top_k=0):
    model.eval()
    device = next(model.parameters()).device
    idx = idx.to(device)
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.block_size:]
        logits, _, _ = model(idx_cond)
        logits = logits[:, -1, :] / max(temperature, 1e-8)
        
        if top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, -1:]] = -float('inf')
        
        probs = F.softmax(logits, dim=-1)
        probs = torch.where(torch.isnan(probs), torch.zeros_like(probs), probs)
        probs = probs / (probs.sum(dim=-1, keepdim=True) + 1e-8)
        
        next_tok = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, next_tok), dim=1)
        yield next_tok.squeeze(1), probs


def sample_single(model, tokenizer, prompt: str, max_new_tokens=100, temperature=1.0, top_k=0):
    ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
    out_tokens = []
    for tok, probs in generate(model, ids, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k):
        out_tokens.extend(tok.cpu().numpy().tolist())
    return tokenizer.decode(out_tokens)
