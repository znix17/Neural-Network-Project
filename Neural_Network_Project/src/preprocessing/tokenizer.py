import pretty_midi

def midi_to_tokens(path, time_step, max_shift, dur_step, min_dur,
                   TOK_START, TOK_END):

    try:
        midi = pretty_midi.PrettyMIDI(path)
        notes = midi.instruments[0].notes
    except:
        return []

    if not notes:
        return []

    tokens = [TOK_START]
    prev_time = 0.0
    notes = sorted(notes, key=lambda n: n.start)

    for note in notes:
        delta = note.start - prev_time
        shift = max(1, min(max_shift, int(round(delta / time_step))))
        tokens.append(f"TIME_SHIFT_{shift}")

        tokens.append(f"NOTE_ON_{note.pitch}")

        dur = max(min_dur, note.end - note.start)
        dur_bin = max(1, int(round(dur / dur_step)))
        tokens.append(f"DURATION_{dur_bin}")

        prev_time = note.end

    tokens.append(TOK_END)
    return tokens