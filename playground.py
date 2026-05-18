import argparse
import os
import time
import torch
from src.tokenizer import CharTokenizer
from src.model import GPT
from src.generation import sample_single
from src.config import Config


def main():
    parser = argparse.ArgumentParser(description='Interactive GPT chat interface')
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--top_k', type=int, default=5)
    parser.add_argument('--max_new_tokens', type=int, default=120)
    args = parser.parse_args()

    cfg = Config()
    if not os.path.exists(cfg.checkpoint_path):
        print(f'Checkpoint not found: {cfg.checkpoint_path}. Run python train.py first.')
        return
    tok = CharTokenizer.load_or_build(cfg.vocab_path, source_path=cfg.data_path)
    device = cfg.device
    model = GPT(tok.vocab_size, block_size=cfg.block_size, n_layer=cfg.n_layer, n_head=cfg.n_head, n_embd=cfg.n_embd)
    ckpt = torch.load(cfg.checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model_state'])
    model.to(device)

    print('GPT chat ready. Type "quit" or "exit" to stop.')
    while True:
        prompt = input('User: ').strip()
        if prompt.lower() in {'quit', 'exit'}:
            break
        t0 = time.time()
        response = sample_single(model, tok, prompt, max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_k=args.top_k)
        print('Model:', response)
        print(f'Elapsed: {time.time() - t0:.2f}s\n')


if __name__ == '__main__':
    main()
