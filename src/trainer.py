import time
import torch
from torch.optim import AdamW
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR
from .utils import save_checkpoint


class Trainer:
    def __init__(self, model, config, train_loader, val_loader=None):
        self.model = model.to(config.device)
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optim = AdamW(self.model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        self.scaler = GradScaler()
        self.scheduler = CosineAnnealingLR(self.optim, T_max=100)

    def train_epoch(self):
        self.model.train()
        total_loss = 0.0
        t0 = time.time()
        for i, (x, y) in enumerate(self.train_loader):
            x = x.to(self.config.device)
            y = y.to(self.config.device)
            with autocast():
                logits, loss, _ = self.model(x, targets=y)
            self.optim.zero_grad()
            self.scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.step(self.optim)
            self.scaler.update()
            total_loss += loss.item()
        self.scheduler.step()
        return total_loss / len(self.train_loader), time.time() - t0

    def validate(self):
        if self.val_loader is None or len(self.val_loader) == 0:
            return None
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for x, y in self.val_loader:
                x = x.to(self.config.device)
                y = y.to(self.config.device)
                logits, loss, _ = self.model(x, targets=y)
                total_loss += loss.item()
        return total_loss / len(self.val_loader)

    def fit(self):
        for epoch in range(self.config.epochs):
            train_loss, t = self.train_epoch()
            val_loss = self.validate()
            print(f"Epoch {epoch+1}/{self.config.epochs} — train_loss={train_loss:.4f} val_loss={val_loss if val_loss is not None else 'N/A'} time={t:.1f}s")
            save_checkpoint({'model_state': self.model.state_dict(), 'optim_state': self.optim.state_dict(), 'epoch': epoch}, self.config.checkpoint_path)
