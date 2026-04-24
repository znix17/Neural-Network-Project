import os

def get_device():
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except:
        return "cpu"

# ========================
# PATHS
# ========================
BASE = "/content/drive/MyDrive/Neural_Network_Project"

DATA = os.path.join(BASE, "data")
RAW_MIDI = os.path.join(DATA, "raw_midi")
PROCESSED = os.path.join(DATA, "processed")
SPLIT_DIR = os.path.join(DATA, "train_test_split")

OUTPUTS = os.path.join(BASE, "outputs")
CHECKPOINTS = os.path.join(OUTPUTS, "checkpoints")
GENERATED_MIDIS = os.path.join(OUTPUTS, "generated_midis")
PLOTS = os.path.join(OUTPUTS, "plots")
SURVEY_RESULTS = os.path.join(OUTPUTS, "survey_results")

# Dataset paths
MAESTRO_ZIP = os.path.join(RAW_MIDI, "maestro-v3.0.0-midi.zip")
EXTRACTED_DIR = os.path.join(RAW_MIDI, "maestro-v3.0.0")

# Processed files
VOCAB_PATH = os.path.join(PROCESSED, "vocab.pkl")
TRAIN_SEQ_PATH = os.path.join(PROCESSED, "train.npy")
VAL_SEQ_PATH = os.path.join(PROCESSED, "val.npy")
TEST_SEQ_PATH = os.path.join(PROCESSED, "test.npy")

# ========================
# PREPROCESSING
# ========================
SEQ_LEN = 128
STEP_SIZE = 64

TIME_STEP = 0.125
MAX_SHIFT = 100
DUR_STEP = 0.125
MIN_DUR = 0.125

MIN_NOTES = 50
MAX_NOTES = 2000

TEST_SIZE = 0.2
VAL_SIZE = 0.1
RANDOM_SEED = 42

# Tokens
TOK_PAD = "<PAD>"
TOK_START = "<START>"
TOK_END = "<END>"
TOK_UNK = "<UNK>"

# ========================
# TRAINING
# ========================
BATCH_SIZE = 64
NUM_WORKERS = 0
DEVICE = get_device()

# ========================
# TASK 1: AUTOENCODER
# ========================
AE_EMBED_DIM = 128
AE_HIDDEN_DIM = 256
AE_NUM_LAYERS = 2
AE_LATENT_DIM = 128
AE_DROPOUT = 0.3
AE_LR = 1e-3
AE_EPOCHS = 30
AE_CLIP_GRAD = 1.0
AE_CKPT = os.path.join(CHECKPOINTS, "ae_best.pt")

# ========================
# TASK 2: VAE
# ========================
VAE_EMBED_DIM = 128
VAE_HIDDEN_DIM = 256
VAE_NUM_LAYERS = 2
VAE_LATENT_DIM = 128
VAE_DROPOUT = 0.3
VAE_LR = 1e-3
VAE_EPOCHS = 40
VAE_CLIP_GRAD = 1.0
VAE_BETA = 1.0
VAE_BETA_WARMUP_EPOCHS = 10
VAE_CKPT = os.path.join(CHECKPOINTS, "vae_best.pt")

# ========================
# TASK 3: TRANSFORMER
# ========================
TF_EMBED_DIM = 256
TF_NUM_HEADS = 8
TF_NUM_LAYERS = 4
TF_FFN_DIM = 1024
TF_DROPOUT = 0.1
TF_MAX_SEQ_LEN = 512
TF_LR = 5e-4
TF_WARMUP_STEPS = 4000
TF_EPOCHS = 50
TF_CLIP_GRAD = 1.0
TF_CKPT = os.path.join(CHECKPOINTS, "transformer_best.pt")

TF_TEMPERATURE = 1.0
TF_TOP_K = 50
TF_TOP_P = 0.9

# ========================
# TASK 4: RLHF
# ========================
RL_LR = 1e-5
RL_EPOCHS = 10
RL_CLIP_GRAD = 0.5
RL_BASELINE = True
RL_SAMPLES_PER_STEP = 8
RL_CKPT = os.path.join(CHECKPOINTS, "rl_finetuned.pt")

REWARD_HIDDEN_DIM = 128
REWARD_LR = 1e-3
REWARD_EPOCHS = 20
REWARD_CKPT = os.path.join(CHECKPOINTS, "reward_model.pt")

# ========================
# EVALUATION
# ========================
PIANO_ROLL_FS = 8
NUM_PITCH_BINS = 12