import pretty_midi
import numpy as np

def midi_to_piano_roll(path, fs=8):
    try:
        midi = pretty_midi.PrettyMIDI(path)
        roll = midi.get_piano_roll(fs=fs)
        return (roll > 0).astype(np.uint8)
    except:
        return None