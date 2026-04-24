# Multi-Genre Music Generation with RLHF-Tuned Transformers

The entire Project folder and zip file can be found in the following drive link
https://drive.google.com/drive/folders/1rNy4OkxJpQQtRBcNgZ1UaSVbfj77DD9H?usp=drive_link

## Project Overview
This project explores the evolution of generative music models, moving from 
stochastic baselines to a Transformer-based architecture aligned with human 
preferences via Reinforcement Learning from Human Feedback (RLHF).

This project was developed and tested in a Google Colab environment with an NVIDIA T4 GPU.

## Project Structure
- Task 1: Autoencoder for latent representation of MIDI sequences.
- Task 2: Variational Autoencoder (VAE) for multi-genre distribution.
- Task 3: Base Transformer for long-range dependency modeling.
- Task 4: RLHF-Tuning to reduce aesthetic "noise" (high-pitched outliers).

## How to Run
1. **Environment Setup**:
   `pip install -r requirements.txt`

2. **Preprocessing**:
   Run `src/data/preprocess.py` to tokenize the MIDI dataset.

3. **Training**:
   - For Base Transformer: `python src/training/train_transformer.py`
   - For RLHF Tuning: `python src/training/train_rlhf.py`

4. **Generation**:
   - `python src/generation/sample_transformer.py` (Base)
   - `python src/generation/sample_transformer.py --rlhf` (Tuned)

5. **Evaluation**:
   Run `src/evaluation/metrics.py` to generate the final comparison table.
