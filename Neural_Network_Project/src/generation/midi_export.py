import os, sys, pickle
import pretty_midi

PROJECT = "/content/drive/MyDrive/Neural_Network_Project"
sys.path.insert(0, os.path.join(PROJECT, "src"))

import config as C

MIDI_MIN_PITCH = 0
MIDI_MAX_PITCH = 127


def tokens_to_midi(tokens,
                   time_step = C.TIME_STEP,
                   dur_step  = C.DUR_STEP,
                   min_dur   = C.MIN_DUR,
                   instrument_program = 0):
    midi  = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(program=instrument_program)

    current_time  = 0.0
    pending_pitch = None  
    for tok in tokens:
        if tok == C.TOK_END:
            break                        
        if tok in (C.TOK_START, C.TOK_PAD, C.TOK_UNK):
            continue                     

        if tok.startswith("TIME_SHIFT_"):
            try:
                n = int(tok.split("_")[-1])
            except ValueError:
                continue                   
            current_time += n * time_step

        elif tok.startswith("NOTE_ON_"):
            try:
                pitch = int(tok.split("_")[-1])
            except ValueError:
                continue

            
            pitch = max(MIDI_MIN_PITCH, min(MIDI_MAX_PITCH, pitch))
            pending_pitch = pitch
        elif tok.startswith("DURATION_"):
            if pending_pitch is None:
                continue                   

            try:
                d = int(tok.split("_")[-1])
            except ValueError:
                pending_pitch = None
                continue

            duration = max(d * dur_step, min_dur)   # never zero / negative
            note = pretty_midi.Note(
                velocity = 80,
                pitch    = pending_pitch,
                start    = current_time,
                end      = current_time + duration,
            )
            piano.notes.append(note)
            pending_pitch = None   # note has been emitted — clear queue
    if pending_pitch is not None:
        note = pretty_midi.Note(
            velocity = 80,
            pitch    = pending_pitch,
            start    = current_time,
            end      = current_time + min_dur,
        )
        piano.notes.append(note)
    piano.notes.sort(key=lambda n: n.start)
    midi.instruments.append(piano)
    return midi

def export_sequences(token_sequences, out_dir, prefix="ae_sample"):

    os.makedirs(out_dir, exist_ok=True)
    written_paths = []

    for i, tokens in enumerate(token_sequences, start=1):
        midi     = tokens_to_midi(tokens)
        n_notes  = len(midi.instruments[0].notes) if midi.instruments else 0

        if n_notes == 0:
            print(f"  Sample {i:02d}: WARNING — 0 notes generated, skipping.")
            continue

        duration = midi.get_end_time()
        out_path = os.path.join(out_dir, f"{prefix}_{i:02d}.mid")
        midi.write(out_path)
        written_paths.append(out_path)
        print(f"  Sample {i:02d}: {n_notes:>4} notes  {duration:>6.1f}s  → {out_path}")

    return written_paths


def main():

    tasks = [
        {"file": "tf_token_sequences.pkl",  "prefix": "tf_sample",  "name": "Task 3 – Transformer"},
        {"file": "vae_token_sequences.pkl", "prefix": "vae_sample", "name": "Task 2 – VAE"},
        {"file": "ae_token_sequences.pkl",  "prefix": "ae_sample",  "name": "Task 1 – Autoencoder"}
    ]

    selected_task = None
    for t in tasks:
        full_path = os.path.join(C.GENERATED_MIDIS, t["file"])
        if os.path.exists(full_path):
            selected_task = t
            selected_task["path"] = full_path
            break 

    if not selected_task:
        print("=" * 62)
        print(" ERROR: No generated token sequences found.")
        print(f" Checked in: {C.GENERATED_MIDIS}")
        print(" Please run a sampling script (Task 1, 2, or 3) first.")
        print("=" * 62)
        return

    print("=" * 62)
    print(f"  {selected_task['name']} – Exporting MIDI files")
    print("=" * 62)

    with open(selected_task["path"], "rb") as f:
        data = pickle.load(f)

   
    sequences = data.get("prior", [])
    
    if not sequences:
        print(" Error: No sequences found in the .pkl file.")
        return

    print(f"\n  Sequences loaded : {len(sequences)}")
    print(f"  Source file      : {selected_task['file']}")
    print(f"  Output directory : {C.GENERATED_MIDIS}\n")

    written = export_sequences(sequences, C.GENERATED_MIDIS, prefix=selected_task["prefix"])

    print(f"\n  {len(written)} MIDI file(s) written successfully.")

if __name__ == "__main__":
    main()