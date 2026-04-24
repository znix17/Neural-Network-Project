import os, sys, pickle, random
import numpy as np

PROJECT = "/content/drive/MyDrive/Neural_Network_Project"
sys.path.insert(0, os.path.join(PROJECT, "src"))
import config as C

def generate_random_music(vocab_size, length=128):
    return [random.randint(4, vocab_size-1) for _ in range(length)]

def main():
    with open(C.VOCAB_PATH, "rb") as f:
        vocab_data = pickle.load(f)
    token2idx, idx2token = vocab_data

    samples = []
    for _ in range(5):
        ids = generate_random_music(len(token2idx))
        samples.append([idx2token[i] for i in ids])
    
    save_path = os.path.join(C.GENERATED_MIDIS, "random_samples.pkl")
    with open(save_path, "wb") as f:
        pickle.dump({"prior": samples}, f)
    print(f"Generated 5 Random samples -> {save_path}")

if __name__ == "__main__":
    main()