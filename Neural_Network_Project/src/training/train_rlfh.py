import torch
import torch.optim as optim
import os, sys, pickle
from tqdm import tqdm

PROJECT = "/content/drive/MyDrive/Neural_Network_Project"
sys.path.insert(0, os.path.join(PROJECT, "src"))

import config as C
from models.transformer import MusicTransformer
from evaluation.reward_model import MusicRewardModel

def train_rlhf():
    device = torch.device(C.DEVICE)
    
    with open(C.VOCAB_PATH, "rb") as f:
        vocab_data = pickle.load(f)
    token2idx, idx2token = vocab_data
    ckpt = torch.load(C.TF_CKPT, map_location=device)
    model = MusicTransformer(
        vocab_size=len(token2idx), embed_dim=C.TF_EMBED_DIM, 
        num_heads=C.TF_NUM_HEADS, num_layers=C.TF_NUM_LAYERS, 
        ffn_dim=C.TF_FFN_DIM, max_seq_len=C.TF_MAX_SEQ_LEN, 
        dropout=C.TF_DROPOUT, pad_idx=token2idx[C.TOK_PAD]
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    
    reward_model = MusicRewardModel(token2idx)
    optimizer = optim.Adam(model.parameters(), lr=1e-4) # Tiny LR for fine-tuning
    
    print("="*40)
    print("  Task 4: RLHF Preference Tuning")
    print("="*40)

    for i in range(50): 
        optimizer.zero_grad()
        

        prompt = torch.tensor([[token2idx[C.TOK_START]]], device=device)
        generated_ids, log_probs = generate_rl_step(model, prompt, max_len=128)

        tokens = [idx2token[idx.item()] for idx in generated_ids[0]]
        r = reward_model.get_reward(tokens)

        loss = -(r * log_probs.sum())
        
        loss.backward()
        optimizer.step()
        
        if i % 10 == 0:
            print(f"Iter {i:03d} | Reward: {r:.2f} | Loss: {loss.item():.4f}")

    torch.save(model.state_dict(), os.path.join(C.CHECKPOINTS, "transformer_rlhf.pt"))
    print("Task 4 Tuning Complete.")

def generate_rl_step(model, prompt, max_len):
    
    model.train() 
    curr = prompt
    log_probs = []
    for _ in range(max_len):
        logits = model(curr)[:, -1, :]
        probs = torch.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        
        next_token = dist.sample()
        log_probs.append(dist.log_prob(next_token))
        
        curr = torch.cat([curr, next_token.unsqueeze(0)], dim=1)
        if next_token.item() == model.pad_idx: break
    return curr, torch.stack(log_probs)

if __name__ == "__main__":
    train_rlhf()