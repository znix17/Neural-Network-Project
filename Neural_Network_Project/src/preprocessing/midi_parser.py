import os
import pickle
import pretty_midi
from tqdm import tqdm

def find_midi_files(root):
    paths = []
    for dirpath, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith((".mid", ".midi")):
                paths.append(os.path.join(dirpath, f))
    return paths


def filter_midi_files(paths, min_notes, max_notes, cache_path=None):
    if cache_path and os.path.exists(cache_path):
        return pickle.load(open(cache_path, "rb"))

    filtered = []
    for p in tqdm(paths):
        try:
            midi = pretty_midi.PrettyMIDI(p)
            notes = midi.instruments[0].notes if midi.instruments else []
            if min_notes < len(notes) < max_notes:
                filtered.append(p)
        except:
            continue

    if cache_path:
        pickle.dump(filtered, open(cache_path, "wb"))

    return filtered