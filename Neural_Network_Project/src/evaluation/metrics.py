import os, sys, pickle
import numpy as np

PROJECT = "/content/drive/MyDrive/Neural_Network_Project"
sys.path.insert(0, os.path.join(PROJECT, "src"))

import config as C
from evaluation.pitch_histogram import get_pitch_histogram, pitch_similarity
from evaluation.rhythm_score import get_rhythm_metrics

def load_pkl(filename):
    path = os.path.join(C.GENERATED_MIDIS, filename)
    if not os.path.exists(path): 
        print(f"  [Warning] {filename} not found.")
        return None
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data.get("prior", [])

def main():
    with open(C.VOCAB_PATH, "rb") as f:
        vocab_data = pickle.load(f)
    token2idx, idx2token = vocab_data
    
    val_data = np.load(C.VAL_SEQ_PATH)
    val_tokens = [[idx2token[idx] for idx in seq] for seq in val_data[:100]] 
    gt_hist = get_pitch_histogram(val_tokens)
    
    
    model_files = [
        ("Random Baseline", "random_samples.pkl"),
        ("Markov Baseline", "markov_samples.pkl"),
        ("Task 1: AE",      "ae_token_sequences.pkl"),
        ("Task 2: VAE",     "vae_token_sequences.pkl"),
        ("Task 3: Base TF", "tf_token_sequences.pkl"),
        ("Task 4: RLHF TF", "tf_after_rl.pkl") 
    ]

    results = []
    for name, filename in model_files:
        samples = load_pkl(filename)
        if samples is None: continue
            
        hist = get_pitch_histogram(samples)
        p_sim = pitch_similarity(gt_hist, hist)
        r_div = get_rhythm_metrics(samples)
        
        results.append({
            "Model": name,
            "Pitch Sim": f"{p_sim:.4f}",
            "Rhythm Div": f"{r_div:.4f}"
        })

    print("\n" + "="*60)
    print("      FINAL PROJECT PERFORMANCE COMPARISON")
    print("="*60)
    print(f"{'Model':<20} | {'Pitch Sim (↓)':<15} | {'Rhythm Div (↑)':<15}")
    print("-" * 60)
    for r in results:
        print(f"{r['Model']:<20} | {r['Pitch Sim']:<15} | {r['Rhythm Div']:<15}")
    print("="*60)

if __name__ == "__main__":
    main()