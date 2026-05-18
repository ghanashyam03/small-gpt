import os
from src.tokenizer import build_tokenizer_from_file, CharTokenizer
from src.dataset import get_dataloaders
from src.model import GPT
from src.trainer import Trainer
from src.config import Config


def main():
    cfg = Config()
    tok = CharTokenizer.load_or_build(cfg.vocab_path, source_path=cfg.data_path)

    train_loader, val_loader = get_dataloaders(cfg.data_path, tok, block_size=cfg.block_size, batch_size=cfg.batch_size)
    model = GPT(tok.vocab_size, block_size=cfg.block_size, n_layer=cfg.n_layer, n_head=cfg.n_head, n_embd=cfg.n_embd)
    trainer = Trainer(model, cfg, train_loader, val_loader)
    trainer.fit()


if __name__ == '__main__':
    main()
