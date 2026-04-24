import numpy as np

class MusicRewardModel:
    def __init__(self, token2idx):
        self.token2idx = token2idx

    def get_reward(self, sequence_tokens):
        reward = 1.0  #base reward
        
        note_ons = [t for t in sequence_tokens if t.startswith("NOTE_ON_")]
        time_shifts = [t for t in sequence_tokens if t.startswith("TIME_SHIFT_")]

        if not note_ons: return 0.0

        #ess High Notes
        high_note_count = 0
        for t in note_ons:
            pitch = int(t.split("_")[-1])
            if pitch > 80:  
                high_note_count += 1
        
        #penalize too many high-notes
        high_note_ratio = high_note_count / len(note_ons)
        reward -= high_note_ratio * 2.0 
        # Reward diversity of durations 
        unique_shifts = len(set(time_shifts))
        # More unique shifts 
        reward += min(1.0, unique_shifts / 10.0)

        #avoid awkward silence
        if len(time_shifts) > len(note_ons) * 2:
            reward -= 0.5

        return max(0.1, reward) 