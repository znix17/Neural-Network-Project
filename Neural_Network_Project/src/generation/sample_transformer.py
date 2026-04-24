import os, sys, pickle, argparse
import numpy as np
import torch

PROJECT = "/content/drive/MyDrive/Neural_Network_Project"
sys.path.insert(0, os.path.join(PROJECT, "src"))

import config as C
from models.transformer import MusicTransformer

torch.manual_seed(C.RANDOM_SEED)
np.random.seed(C.RANDOM_SEED)

def load_model(ckpt_path: str, device: str):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt       = torch.load(ckpt_path, map_location=device)
    
    if "config" in ckpt:
        cfg        = ckpt["config"]
        vocab_size = ckpt["vocab_size"]
        pad_idx    = ckpt["pad_idx"]
        end_idx    = ckpt["end_idx"]
        state_dict = ckpt["model_state"]
    else:
        with open(C.VOCAB_PATH, "rb") as f:
            v_data = pickle.load(f)
        token2idx, idx2token = v_data
        vocab_size = len(token2idx)
        pad_idx    =token2idx[C.TOK_PAD]
        end_idx    = token2idx[C.TOK_END]
        cfg = {
            "embed_dim": C.TF_EMBED_DIM, "num_heads": C.TF_NUM_HEADS,
            "num_layers": C.TF_NUM_LAYERS, "ffn_dim": C.TF_FFN_DIM,
            "max_seq_len": C.TF_MAX_SEQ_LEN, "dropout": C.TF_DROPOUT
        }
        state_dict = ckpt

    model = MusicTransformer(
        vocab_size=vocab_size, embed_dim=cfg["embed_dim"],
        num_heads=cfg["num_heads"], num_layers=cfg["num_layers"],
        ffn_dim=cfg["ffn_dim"], max_seq_len=cfg["max_seq_len"],
        dropout=cfg["dropout"], pad_idx=pad_idx,
    ).to(device)
    
    model.load_state_dict(state_dict)
    model.eval()
    return model, pad_idx, end_idx, vocab_size

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--rlhf", action="store_true", help="Use the Task 4 RLHF model")
    parser.add_argument("--n_samples", type=int, default=10, help="Number of MIDI samples")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    

    if args.rlhf:
        ckpt_path = os.path.join(C.CHECKPOINTS, "transformer_rlhf.pt")
        output_file = "tf_after_rl.pkl"
        print(">>> Loading TASK 4 (RLHF) Model...")
    else:
        ckpt_path = C.TF_CKPT
        output_file = "tf_token_sequences.pkl"
        print(">>> Loading TASK 3 (Base) Model...")

    with open(C.VOCAB_PATH, "rb") as f:
        vocab_data = pickle.load(f)
    token2idx, idx2token = vocab_data

    model, pad_idx, end_idx, vocab_size = load_model(ckpt_path, device)


    MAX_NEW_TOKENS = 128
    
    os.makedirs(C.GENERATED_MIDIS, exist_ok=True)
    prompt = torch.tensor([[token2idx[C.TOK_START]]] * args.n_samples, device=device)

    print(f"  Generating {args.n_samples} samples...")
    with torch.no_grad():
        generated_ids = model.generate(
            prompt=prompt,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=C.TF_TEMPERATURE,
            top_k=C.TF_TOP_K,
            top_p=C.TF_TOP_P,
            end_idx=end_idx,
        )

    sequences = []
    for i in range(args.n_samples):
        tokens = [idx2token[tid.item()] for tid in generated_ids[i]]
        sequences.append(tokens)
        
    save_path = os.path.join(C.GENERATED_MIDIS, output_file)
    with open(save_path, "wb") as f:
        pickle.dump({"prior": sequences}, f)
    
    print(f"Saved results to: {save_path}")

if __name__ == "__main__":
    main()