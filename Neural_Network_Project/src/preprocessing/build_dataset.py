import os
import numpy as np
import pickle
from tqdm import tqdm
from sklearn.model_selection import train_test_split

def build_vocab(train_files, tokenizer_fn, config):
    vocab_tokens = {
        config.TOK_START,
        config.TOK_END,
        config.TOK_PAD,
        "UNK"
    }

    for path in tqdm(train_files):
        tokens = tokenizer_fn(path)
        vocab_tokens.update(tokens)

    vocab = sorted(vocab_tokens)
    token2idx = {t: i for i, t in enumerate(vocab)}
    idx2token = {i: t for t, i in token2idx.items()}

    return token2idx, idx2token


def encode_split(files, tokenizer_fn, token2idx, config):
    sequences = []
    unk = token2idx.get("UNK", 0)

    for path in tqdm(files):
        tokens = tokenizer_fn(path)

        if len(tokens) < config.SEQ_LEN:
            continue

        for i in range(0, len(tokens) - config.SEQ_LEN, config.STEP_SIZE):
            window = tokens[i:i + config.SEQ_LEN]
            encoded = [token2idx.get(t, unk) for t in window]
            sequences.append(encoded)

    return np.array(sequences, dtype=np.int32)