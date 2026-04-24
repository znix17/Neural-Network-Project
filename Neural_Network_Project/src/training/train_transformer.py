import os, sys, time, math, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm


PROJECT = "/content/drive/MyDrive/Neural_Network_Project"
sys.path.insert(0, os.path.join(PROJECT, "src"))

import config as C
from models.transformer import MusicTransformer

# Reproducibility
torch.manual_seed(C.RANDOM_SEED)
np.random.seed(C.RANDOM_SEED)
if C.DEVICE == "cuda":
    torch.cuda.manual_seed_all(C.RANDOM_SEED)


class MIDITokenDataset(Dataset):

    def __init__(self, npy_path: str):
        self.data = np.load(npy_path)   # (N, T)  int32

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        seq = torch.tensor(self.data[idx], dtype=torch.long)   # (T,)
        src = seq[:-1]   # (T-1,)  model input
        tgt = seq[1:]    # (T-1,)  prediction target (shifted right by 1)
        return src, tgt

class WarmupCosineScheduler(torch.optim.lr_scheduler._LRScheduler):

    def __init__(self, optimizer, warmup_steps: int, total_steps: int,
                 min_lr: float = 1e-6, last_epoch: int = -1):
        self.warmup_steps = warmup_steps
        self.total_steps  = total_steps
        self.min_lr       = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step = self.last_epoch + 1
        lrs  = []
        for base_lr in self.base_lrs:
            if step < self.warmup_steps:
                lr = base_lr * step / max(self.warmup_steps, 1)
            else:
                progress = (step - self.warmup_steps) / max(
                    self.total_steps - self.warmup_steps, 1
                )
                lr = self.min_lr + 0.5 * (base_lr - self.min_lr) * (
                    1 + math.cos(math.pi * progress)
                )
            lrs.append(lr)
        return lrs

def run_epoch(model, loader, criterion, device, pad_idx, optimizer=None, scheduler=None, clip=1.0):
    model.train() if optimizer else model.eval()
    total_loss = 0

    desc = "  Training" if optimizer else "  Validating"
    pbar = tqdm(loader, desc=desc, leave=False)
    
    for src, tgt in pbar:
        src, tgt = src.to(device), tgt.to(device)
        
        if optimizer:
            optimizer.zero_grad()
            logits = model(src)
            loss = criterion(logits.transpose(1, 2), tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
            if scheduler:
                scheduler.step()
        else:
            with torch.no_grad():
                logits = model(src)
                loss = criterion(logits.transpose(1, 2), tgt)
        
        total_loss += loss.item()
        
        pbar.set_postfix(loss=f"{loss.item():.4f}")
        
    return total_loss / len(loader)
def evaluate_perplexity(model, test_path, criterion, device, pad_idx):

    test_ds     = MIDITokenDataset(test_path)
    test_loader = DataLoader(test_ds, batch_size=C.BATCH_SIZE,
                             shuffle=False, num_workers=C.NUM_WORKERS)
    test_loss   = run_epoch(model, test_loader, criterion, device,
                            pad_idx, optimizer=None)
    ppl = math.exp(min(test_loss, 500))   # cap to avoid overflow
    return test_loss, ppl


def save_loss_curve(train_losses, val_losses, path):
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(9, 4))
    plt.plot(epochs, train_losses, label="Train",      linewidth=2)
    plt.plot(epochs, val_losses,   label="Validation", linewidth=2, linestyle="--")
    plt.xlabel("Epoch")
    plt.ylabel("L_TR  (Cross-Entropy per token)")
    plt.title("Task 3 – Transformer: Training Loss  (L_TR = -Σ log pθ(xt|x<t))")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Loss curve     → {path}")


def save_perplexity_report(test_loss, ppl, path):
    report = (
        "=" * 52 + "\n"
        "  Task 3 – Transformer Perplexity Report\n"
        "=" * 52 + "\n"
        f"\n  Formula  : PPL = exp( (1/T) * L_TR )\n"
        f"  Test Loss (L_TR / token) : {test_loss:.4f}\n"
        f"  Test Perplexity          : {ppl:.2f}\n"
        "\n  Interpretation:\n"
        "    Lower perplexity = model is more certain about next token.\n"
        f"    PPL {ppl:.1f} means the model is as uncertain as choosing\n"
        f"    uniformly among ~{ppl:.0f} tokens at each step.\n"
        "\n  Baseline comparison (from spec Table 3):\n"
        "    Random generator  PPL = undefined\n"
        "    Markov chain      PPL ≈ high\n"
        "    Transformer       PPL ≈ 12.5  (target)\n"
    )
    with open(path, "w") as f:
        f.write(report)
    print(report)
    print(f"  Perplexity report → {path}")


def main():
    with open(C.VOCAB_PATH, "rb") as f:
        token2idx, idx2token = pickle.load(f)
    
    vocab_size = len(token2idx)
    pad_idx    = token2idx[C.TOK_PAD]
    end_idx    = token2idx[C.TOK_END]

    print("=" * 60)
    print("  Task 3 – Transformer Training with Early Stopping")
    print("=" * 60)

    train_ds = MIDITokenDataset(C.TRAIN_SEQ_PATH)
    val_ds   = MIDITokenDataset(C.VAL_SEQ_PATH)

    train_loader = DataLoader(
        train_ds, batch_size=C.BATCH_SIZE, shuffle=True,
        num_workers=C.NUM_WORKERS, pin_memory=(C.DEVICE == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=C.BATCH_SIZE, shuffle=False,
        num_workers=C.NUM_WORKERS, pin_memory=(C.DEVICE == "cuda"),
    )

    model = MusicTransformer(
        vocab_size   = vocab_size,
        embed_dim    = C.TF_EMBED_DIM,
        num_heads    = C.TF_NUM_HEADS,
        num_layers   = C.TF_NUM_LAYERS,
        ffn_dim      = C.TF_FFN_DIM,
        max_seq_len  = C.TF_MAX_SEQ_LEN,
        dropout      = C.TF_DROPOUT,
        pad_idx      = pad_idx,
    ).to(C.DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=C.TF_LR, betas=(0.9, 0.98), eps=1e-9)
    total_steps = len(train_loader) * C.TF_EPOCHS
    scheduler   = WarmupCosineScheduler(
        optimizer,
        warmup_steps = C.TF_WARMUP_STEPS,
        total_steps  = total_steps,
    )

    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)

    os.makedirs(C.CHECKPOINTS, exist_ok=True)
    os.makedirs(C.PLOTS,       exist_ok=True)

    best_val_loss = float("inf")
    patience = 7  
    epochs_no_improve = 0
    train_losses, val_losses = [], []

    header = f"{'Epoch':>6}  {'Train':>9}  {'Val':>9}  {'LR':>9}  {'Time':>7}"
    print(header)
    print("─" * len(header))

    for epoch in range(1, C.TF_EPOCHS + 1):
        t0 = time.time()

        train_loss = run_epoch(model, train_loader, criterion, C.DEVICE, pad_idx, optimizer=optimizer, scheduler=scheduler, clip=C.TF_CLIP_GRAD)                              

        val_loss   = run_epoch(model, val_loader, criterion, C.DEVICE, pad_idx, optimizer=None)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        lr  = optimizer.param_groups[0]["lr"]
        dt  = time.time() - t0
        

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0  
            tag = "  ✓ best"
            torch.save({
                "epoch"       : epoch,
                "model_state" : model.state_dict(),
                "val_loss"    : val_loss,
                "vocab_size"  : vocab_size,
                "pad_idx"     : pad_idx,
                "end_idx"     : end_idx,
                "config"      : {
                    "embed_dim"   : C.TF_EMBED_DIM,
                    "num_heads"   : C.TF_NUM_HEADS,
                    "num_layers"  : C.TF_NUM_LAYERS,
                    "ffn_dim"     : C.TF_FFN_DIM,
                    "max_seq_len" : C.TF_MAX_SEQ_LEN,
                    "dropout"     : C.TF_DROPOUT,
                },
            }, C.TF_CKPT) #
        else:
            epochs_no_improve += 1
            tag = ""

        print(f"{epoch:>6}  {train_loss:>9.4f}  {val_loss:>9.4f}  "
              f"{lr:>9.2e}  {dt:>6.1f}s{tag}")

        if epochs_no_improve >= patience:
            print(f"\n  Early stopping: No improvement in validation loss for {patience} epochs.")
            break

    curve_path = os.path.join(C.PLOTS, "tf_loss_curve.png")
    save_loss_curve(train_losses, val_losses, curve_path)
    
    print("\n  Evaluating perplexity on test set …")
    ckpt = torch.load(C.TF_CKPT, map_location=C.DEVICE)
    model.load_state_dict(ckpt["model_state"])

    test_loss, ppl = evaluate_perplexity(model, C.TEST_SEQ_PATH, criterion, C.DEVICE, pad_idx)
    ppl_path = os.path.join(C.PLOTS, "tf_perplexity.txt")
    save_perplexity_report(test_loss, ppl, ppl_path)

    print(f"\n  Best val loss  : {best_val_loss:.4f}")
    print(f"  Test PPL       : {ppl:.2f}")


if __name__ == "__main__":
    main()