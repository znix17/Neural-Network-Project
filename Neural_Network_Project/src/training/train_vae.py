import os, sys, time, pickle
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

PROJECT = "/content/drive/MyDrive/Neural_Network_Project"
sys.path.insert(0, os.path.join(PROJECT, "src"))

import config as C
from models.vae import LSTMVAE
from training.train_ae import MIDITokenDataset

def vae_loss_fn(logits, target, mu, logvar, beta, pad_idx):

    recon_loss = nn.functional.cross_entropy(
        logits.transpose(1, 2), target, ignore_index=pad_idx
    )
    # KL Divergence: -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    kl_loss /= logits.size(0) # Normalize by batch size
    
    total_loss = recon_loss + (beta * kl_loss)
    return total_loss, recon_loss, kl_loss

def main():
    device = C.DEVICE
    with open(C.VOCAB_PATH, "rb") as f:
        token2idx, _ = pickle.load(f)
    
    train_ds = MIDITokenDataset(C.TRAIN_SEQ_PATH, token2idx[C.TOK_START])
    val_ds = MIDITokenDataset(C.VAL_SEQ_PATH, token2idx[C.TOK_START])
    train_loader = DataLoader(train_ds, batch_size=C.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=C.BATCH_SIZE)
    
    model = LSTMVAE(
        vocab_size=len(token2idx), embed_dim=C.VAE_EMBED_DIM,
        hidden_dim=C.VAE_HIDDEN_DIM, num_layers=C.VAE_NUM_LAYERS,
        latent_dim=C.VAE_LATENT_DIM, dropout=C.VAE_DROPOUT, pad_idx=token2idx[C.TOK_PAD]
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=C.VAE_LR)
    
    train_history = []
    val_history = []
    best_val_loss = float('inf')
    patience = 5
    patience_counter = 0

    print(f"Training Task 2: VAE for {C.VAE_EPOCHS} epochs on {device}...")
    for epoch in range(1, C.VAE_EPOCHS + 1):
        # Beta scheduling (Warmup)
        beta = min(C.VAE_BETA, C.VAE_BETA * (epoch / C.VAE_BETA_WARMUP_EPOCHS))
        
        # Training loop
        model.train()
        total_train_loss = 0
        for src, tgt_in, tgt_out in train_loader:
            src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
            optimizer.zero_grad()
            logits, mu, logvar = model(src, tgt_in)
            loss, _, _ = vae_loss_fn(logits, tgt_out, mu, logvar, beta, token2idx[C.TOK_PAD])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), C.VAE_CLIP_GRAD)
            optimizer.step()
            total_train_loss += loss.item()

        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for src, tgt_in, tgt_out in val_loader:
                src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
                logits, mu, logvar = model(src, tgt_in)
                v_loss, _, _ = vae_loss_fn(logits, tgt_out, mu, logvar, beta, token2idx[C.TOK_PAD])
                total_val_loss += v_loss.item()
        
        avg_train = total_train_loss / len(train_loader)
        avg_val = total_val_loss / len(val_loader)
        train_history.append(avg_train)
        val_history.append(avg_val)

        print(f"Epoch {epoch:02d}: Train Loss={avg_train:.4f}, Val Loss={avg_val:.4f}, Beta={beta:.2f}")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            patience_counter = 0
            torch.save({
                "model_state": model.state_dict(),
                "config": {"embed_dim": C.VAE_EMBED_DIM, "hidden_dim": C.VAE_HIDDEN_DIM, 
                           "num_layers": C.VAE_NUM_LAYERS, "latent_dim": C.VAE_LATENT_DIM, 
                           "dropout": C.VAE_DROPOUT},
                "vocab_size": len(token2idx)
            }, C.VAE_CKPT)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    plt.figure(figsize=(10, 6))
    plt.plot(train_history, label='Train Loss')
    plt.plot(val_history, label='Val Loss')
    plt.title('Task 2: VAE Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(C.PLOTS, "vae_loss_curve.png"))
    print(f"Loss curve saved to {C.PLOTS}")

if __name__ == "__main__":
    main()