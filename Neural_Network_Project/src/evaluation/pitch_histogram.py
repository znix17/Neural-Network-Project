import numpy as np

def get_pitch_histogram(sequences):
    counts = np.zeros(12)
    total = 0
    for seq in sequences:
        for tok in seq:
            if tok.startswith("NOTE_ON_"):
                pitch = int(tok.split("_")[-1])
                counts[pitch % 12] += 1
                total += 1
    return counts / (total + 1e-9)

def pitch_similarity(hist_p, hist_q):
    return (1/12) * np.sum(np.abs(hist_p - hist_q))