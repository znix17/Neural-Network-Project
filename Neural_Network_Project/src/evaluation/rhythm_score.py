def get_rhythm_metrics(sequences):

    unique_durations = set()
    total_notes = 0
    
    for seq in sequences:
        for tok in seq:
            if tok.startswith("TIME_SHIFT_"):
                unique_durations.add(tok)
            elif tok.startswith("NOTE_ON_"):
                total_notes += 1
                
    diversity = len(unique_durations) / (total_notes + 1e-9)
    return diversity