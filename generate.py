import os
import torch
import argparse
from src.tokenizer import CharTokenizer
from src.model import GPT
from src.generation import sample_single
from src.config import Config


def main():
    parser = argparse.ArgumentParser(description='Generate text from a trained GPT model')
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--top_k', type=int, default=10)
    parser.add_argument('--max_new_tokens', type=int, default=200)
    args = parser.parse_args()

    cfg = Config()
    if not os.path.exists(cfg.checkpoint_path):
        print(f'Checkpoint not found: {cfg.checkpoint_path}. Run python train.py first.')
        return
    tok = CharTokenizer.load_or_build(cfg.vocab_path, source_path=cfg.data_path)
    device = cfg.device
    model = GPT(tok.vocab_size, block_size=cfg.block_size, n_layer=cfg.n_layer, n_head=cfg.n_head, n_embd=cfg.n_embd)
    checkpoint = torch.load(cfg.checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state'])
    model.to(device)
    prompt = input('Prompt: ')
    out = sample_single(model, tok, prompt, max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_k=args.top_k)
    print(out)


if __name__ == '__main__':
    main()
