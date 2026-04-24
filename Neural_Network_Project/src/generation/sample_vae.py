import os, sys, pickle, torch
PROJECT = "/content/drive/MyDrive/Neural_Network_Project"
sys.path.insert(0, os.path.join(PROJECT, "src"))
import config as C
from models.vae import LSTMVAE

def main():
    device = C.DEVICE
    with open(C.VOCAB_PATH, "rb") as f:
        token2idx, idx2token = pickle.load(f)


    if not os.path.exists(C.VAE_CKPT):
        print("Error: VAE checkpoint not found. Run training first.")
        return

    ckpt = torch.load(C.VAE_CKPT, map_location=device)
    model = LSTMVAE(vocab_size=ckpt["vocab_size"], **ckpt["config"], pad_idx=token2idx[C.TOK_PAD]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    print("Generating 8 samples from VAE prior z ~ N(0, I)...")
    n_samples = 8
    latent_dim = ckpt["config"]["latent_dim"]
    
    with torch.no_grad():

        z = torch.randn(n_samples, latent_dim).to(device)
        token_ids = model.generate(z, token2idx[C.TOK_START], C.SEQ_LEN, device)

    sequences = [[idx2token[int(tid)] for tid in seq] for seq in token_ids]
    
    save_path = os.path.join(C.GENERATED_MIDIS, "vae_token_sequences.pkl")
    with open(save_path, "wb") as f:
        pickle.dump({"prior": sequences}, f)
    
    print(f"8 sequences saved to {save_path}. Next, run midi_export.py to hear them.")

if __name__ == "__main__":
    main()