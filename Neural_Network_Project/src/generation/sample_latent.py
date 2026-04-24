import os, sys, pickle
import numpy as np
import torch

PROJECT = "/content/drive/MyDrive/Neural_Network_Project"
sys.path.insert(0, os.path.join(PROJECT, "src"))

import config as C
from models.autoencoder import LSTMAutoencoder

torch.manual_seed(C.RANDOM_SEED)
np.random.seed(C.RANDOM_SEED)

AE_TEMPERATURE = 1.0

def load_model(ckpt_path, device):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    with open(C.VOCAB_PATH, "rb") as f:
        token2idx, _ = pickle.load(f)
    pad_idx = token2idx[C.TOK_PAD]

    ckpt = torch.load(ckpt_path, map_location=device)
    cfg  = ckpt["config"]
    
    model = LSTMAutoencoder(
        vocab_size = ckpt["vocab_size"],
        embed_dim  = cfg["embed_dim"],
        hidden_dim = cfg["hidden_dim"],
        num_layers = cfg["num_layers"],
        latent_dim = cfg["latent_dim"],
        dropout    = cfg["dropout"],
        pad_idx    = pad_idx
    ).to(device)

    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, cfg, pad_idx

def sample_from_prior(model, cfg, token2idx, idx2token, n_samples, seq_len, device, temperature=1.0):

    start_idx = token2idx[C.TOK_START]
    latent_dim = cfg["latent_dim"]

    with torch.no_grad():

        z = torch.randn(n_samples, latent_dim).to(device)
        

        token_ids = model.generate(
            z, start_idx, seq_len, device,
            temperature=temperature
        )

    sequences = []
    for i in range(n_samples):
        tokens = [idx2token[int(tid)] for tid in token_ids[i]]
        sequences.append(tokens)
        preview = " ".join(tokens[:8])
        print(f"  Sample {i+1:02d}: {preview} …")

    return sequences

def main():
    device = C.DEVICE

    print("=" * 58)
    print("  Task 1 – Generating 5 MIDI samples  (prior sampling)")
    print("=" * 58)
    print(f"  Device      : {device}")
    print(f"  Temperature : {AE_TEMPERATURE}")


    with open(C.VOCAB_PATH, "rb") as f:
        token2idx, idx2token = pickle.load(f)
    
    print(f"  Vocab size  : {len(token2idx)}\n")

    model, cfg, _ = load_model(C.AE_CKPT, device)

    os.makedirs(C.GENERATED_MIDIS, exist_ok=True)

    print(f"\n  Sampling 5 sequences …")
    

    sequences = sample_from_prior(
        model       = model,
        cfg         = cfg,
        token2idx   = token2idx,
        idx2token   = idx2token,
        n_samples   = 5,
        seq_len     = C.SEQ_LEN,
        device      = device,
        temperature = AE_TEMPERATURE
    )


    out_file = os.path.join(C.GENERATED_MIDIS, "ae_token_sequences.pkl")
    with open(out_file, "wb") as f:
        pickle.dump({"prior": sequences}, f)
    
    print(f"\n  Saved token sequences to: {out_file}")

if __name__ == "__main__":
    main()