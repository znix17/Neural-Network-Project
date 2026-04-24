import numpy as np
import pickle, os, sys

PROJECT = "/content/drive/MyDrive/Neural_Network_Project"
sys.path.insert(0, os.path.join(PROJECT, "src"))
import config as C

def train_markov(data, vocab_size):
    transitions = np.zeros((vocab_size, vocab_size))
    for seq in data:
        for i in range(len(seq)-1):
            transitions[seq[i], seq[i+1]] += 1
    row_sums = transitions.sum(axis=1, keepdims=True)
    return transitions / (row_sums + 1e-9)

def sample_markov(matrix, start_idx, length=128):
    current = start_idx
    seq = [current]
    for _ in range(length-1):
        probs = matrix[current]
        if probs.sum() == 0: break
        current = np.random.choice(len(probs), p=probs)
        seq.append(current)
    return seq

def main():
    with open(C.VOCAB_PATH, "rb") as f:
        vocab_data = pickle.load(f)
    token2idx, idx2token = vocab_data
    
    train_data = np.load(C.TRAIN_SEQ_PATH)
    matrix = train_markov(train_data, len(token2idx))
    
    samples = []
    for _ in range(5):
        ids = sample_markov(matrix, token2idx[C.TOK_START])
        samples.append([idx2token[i] for i in ids])
        
    save_path = os.path.join(C.GENERATED_MIDIS, "markov_samples.pkl")
    with open(save_path, "wb") as f:
        pickle.dump({"prior": samples}, f)
    print(f"Generated 5 Markov samples -> {save_path}")

if __name__ == "__main__":
    main()