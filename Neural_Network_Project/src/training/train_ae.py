import os, sys, time, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau

PROJECT = "/content/drive/MyDrive/Neural_Network_Project"
sys.path.insert(0, os.path.join(PROJECT, "src"))

import config as C
from models.autoencoder import LSTMAutoencoder

torch.manual_seed(C.RANDOM_SEED)
np.random.seed(C.RANDOM_SEED)
if C.DEVICE == "cuda":
    torch.cuda.manual_seed_all(C.RANDOM_SEED)

class MIDITokenDataset(Dataset):
    def __init__(self, npy_path, start_idx):
        self.data      = np.load(npy_path)   # (N, T)  int32
        self.start_idx = start_idx

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        seq = torch.tensor(self.data[idx], dtype=torch.long)   # (T,)

        src     = seq                       
        tgt_out = seq.clone()               
        tgt_in  = torch.cat([
            torch.tensor([self.start_idx], dtype=torch.long),
            seq[:-1],                       # right-shift: drop last token
        ])                                  # (T,)

        return src, tgt_in, tgt_out

def run_epoch(model, loader, criterion, device, pad_idx, optimizer=None, clip=1.0):

    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss   = 0.0
    total_tokens = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for src, tgt_in, tgt_out in loader:
            src     = src.to(device)
            tgt_in  = tgt_in.to(device)
            tgt_out = tgt_out.to(device)

            logits = model(src, tgt_in)        # (B, T, vocab_size)
            B, T, V = logits.shape

            loss = criterion(
                logits.contiguous().view(B * T, V),
                tgt_out.contiguous().view(B * T),
            )

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()

            valid_tokens  = (tgt_out != pad_idx).sum().item()
            total_loss   += loss.item() * valid_tokens
            total_tokens += valid_tokens

    return total_loss / max(total_tokens, 1)  # guard against empty loader


def save_loss_curve(train_losses, val_losses, path):
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(9, 4))
    plt.plot(epochs, train_losses, label="Train",      linewidth=2)
    plt.plot(epochs, val_losses,   label="Validation", linewidth=2, linestyle="--")
    plt.xlabel("Epoch")
    plt.ylabel("Reconstruction Loss  (Cross-Entropy per token)")
    plt.title("Task 1 – LSTM Autoencoder: Reconstruction Loss Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Loss curve → {path}")



def main():

    with open(C.VOCAB_PATH, "rb") as f:
        token2idx, idx2token = pickle.load(f)

    vocab_size = len(token2idx)
    start_idx  = token2idx[C.TOK_START]
    pad_idx    = token2idx[C.TOK_PAD]

    print("=" * 60)
    print("  Task 1 – LSTM Autoencoder Training")
    print("=" * 60)
    print(f"  Device       : {C.DEVICE}")
    print(f"  Vocab size   : {vocab_size}")
    print(f"  Seq length   : {C.SEQ_LEN}")
    print(f"  Epochs       : {C.AE_EPOCHS}")
    print(f"  Batch size   : {C.BATCH_SIZE}")
    print(f"  Embed dim    : {C.AE_EMBED_DIM}")
    print(f"  Hidden dim   : {C.AE_HIDDEN_DIM}")
    print(f"  Latent dim   : {C.AE_LATENT_DIM}")
    print(f"  Num layers   : {C.AE_NUM_LAYERS}")
    print(f"  Dropout      : {C.AE_DROPOUT}")
    print(f"  LR           : {C.AE_LR}")
    print()

    train_ds = MIDITokenDataset(C.TRAIN_SEQ_PATH, start_idx)
    val_ds   = MIDITokenDataset(C.VAL_SEQ_PATH,   start_idx)

    train_loader = DataLoader(
        train_ds, batch_size=C.BATCH_SIZE, shuffle=True,
        num_workers=C.NUM_WORKERS, pin_memory=(C.DEVICE == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=C.BATCH_SIZE, shuffle=False,
        num_workers=C.NUM_WORKERS, pin_memory=(C.DEVICE == "cuda"),
    )

    print(f"  Train windows : {len(train_ds):,}")
    print(f"  Val   windows : {len(val_ds):,}\n")

    model = LSTMAutoencoder(
        vocab_size = vocab_size,
        embed_dim  = C.AE_EMBED_DIM,
        hidden_dim = C.AE_HIDDEN_DIM,
        num_layers = C.AE_NUM_LAYERS,
        latent_dim = C.AE_LATENT_DIM,
        dropout    = C.AE_DROPOUT,
        pad_idx    = pad_idx,  
    ).to(C.DEVICE)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable params : {n_params:,}\n")

    optimizer = torch.optim.Adam(model.parameters(), lr=C.AE_LR)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)

    os.makedirs(C.CHECKPOINTS, exist_ok=True)
    os.makedirs(C.PLOTS,       exist_ok=True)

    best_val_loss          = float("inf")
    train_losses, val_losses = [], []

    header = f"{'Epoch':>6}  {'Train':>9}  {'Val':>9}  {'LR':>9}  {'Time':>7}"
    print(header)
    print("─" * len(header))

    for epoch in range(1, C.AE_EPOCHS + 1):
        t0 = time.time()

        train_loss = run_epoch(model, train_loader, criterion, C.DEVICE, pad_idx, optimizer=optimizer, clip=C.AE_CLIP_GRAD)
        val_loss   = run_epoch(model, val_loader,   criterion,C.DEVICE, pad_idx, optimizer=None)

        scheduler.step(val_loss)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        lr  = optimizer.param_groups[0]["lr"]
        dt  = time.time() - t0
        tag = "  ✓ best" if val_loss < best_val_loss else ""

        print(f"{epoch:>6}  {train_loss:>9.4f}  {val_loss:>9.4f}  "
              f"{lr:>9.2e}  {dt:>6.1f}s{tag}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "epoch"       : epoch,
                "model_state" : model.state_dict(),
                "optim_state" : optimizer.state_dict(),
                "val_loss"    : val_loss,
                "vocab_size"  : vocab_size,
                "config"      : {
                    "embed_dim"  : C.AE_EMBED_DIM,
                    "hidden_dim" : C.AE_HIDDEN_DIM,
                    "num_layers" : C.AE_NUM_LAYERS,
                    "latent_dim" : C.AE_LATENT_DIM,
                    "dropout"    : C.AE_DROPOUT,
                },
            }, C.AE_CKPT)

    curve_path = os.path.join(C.PLOTS, "ae_loss_curve.png")
    save_loss_curve(train_losses, val_losses, curve_path)

    print(f"\n  Best val loss  : {best_val_loss:.4f}")
    print(f"  Checkpoint     : {C.AE_CKPT}")
    print(f"  Loss curve     : {curve_path}")
    print("  Training complete.")


if __name__ == "__main__":
    main()