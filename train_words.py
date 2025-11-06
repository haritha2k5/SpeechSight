"""
train_words.py – FIXED VERSION
Trains a Hidden Markov Model (HMM) for each word from GRID Corpus 
using basic visual (non-DL) features with proper handling for limited data.
"""

import os
import pickle
import numpy as np
from hmmlearn.hmm import GaussianHMM
from lip_extraction import LipExtractor
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATA_DIR = "data/s1_processed"
MODEL_DIR = "models_word_hmms"

# ✅ FIXED: Adaptive HMM complexity based on sample size


def get_n_components(n_samples):
    """
    Determine appropriate number of HMM states based on training samples.
    Rule of thumb: at least 10 samples per state
    """
    if n_samples < 50:
        return 2  # Minimal for letters with 40 samples
    elif n_samples < 100:
        return 3
    else:
        return 4  # Maximum for words with 250+ samples


os.makedirs(MODEL_DIR, exist_ok=True)
extractor = LipExtractor()


def extract_features(video_path):
    """Extract consistent 6-dimensional features from video."""
    lips, _ = extractor.extract_from_video(video_path)
    if len(lips) < 10:
        return None

    # ✅ FIXED: Same 6 features as prediction
    intensity = [np.mean(lip) for lip in lips]
    motion = [np.mean(np.abs(np.diff(lip, axis=0))) for lip in lips]
    aspect_ratio = [lip.shape[1] / (lip.shape[0] + 1e-8) for lip in lips]
    pixel_var = [np.var(lip) for lip in lips]

    X = np.array([[lip.shape[1], lip.shape[0], i, m, a, v]
                  for lip, i, m, a, v in zip(lips, intensity, motion, aspect_ratio, pixel_var)], float)

    # ✅ FIXED: Consistent normalization
    X_min = X.min(axis=0)
    X_max = X.max(axis=0)
    X = (X - X_min) / (X_max - X_min + 1e-8)

    return X


def main():
    word_sequences = {}

    # Collect all videos and extract features
    for root, _, files in os.walk(DATA_DIR):
        for f in files:
            if not f.endswith(".mpg"):
                continue

            vid = os.path.join(root, f)
            txt = vid.replace(".mpg", ".txt")

            if not os.path.exists(txt):
                continue

            with open(txt) as fh:
                words = fh.read().strip().split()

            if not words:
                continue

            X = extract_features(vid)
            if X is None:
                continue

            # Train on all words in the sentence
            for target_word in words:
                word_sequences.setdefault(target_word, []).append(X)

    logger.info(f"✅ Found {len(word_sequences)} unique words")

    # Train an HMM for each word with adaptive complexity
    for word, sequences in word_sequences.items():
        if len(sequences) < 5:  # ✅ Skip words with too few samples
            logger.warning(
                f"⚠️ Skipping '{word}': only {len(sequences)} samples")
            continue

        all_data = np.vstack(sequences)
        n_components = get_n_components(len(sequences))

        logger.info(
            f"Training word '{word}' on {len(sequences)} samples, "
            f"shape={all_data.shape}, n_states={n_components}")

        # ✅ FIXED: Better HMM configuration
        model = GaussianHMM(
            n_components=n_components,
            covariance_type='diag',
            n_iter=50,  # Reduced from 100
            init_params='stmc',  # Initialize all parameters
            params='stmc',  # Update all parameters
            min_covar=1e-3  # ✅ Prevent singular covariance matrices
        )

        try:
            # ✅ FIXED: Add sequence lengths for proper training
            lengths = [len(seq) for seq in sequences]
            model.fit(all_data, lengths=lengths)

            # ✅ FIXED: Check if model converged
            if hasattr(model.monitor_, 'converged') and not model.monitor_.converged:
                logger.warning(f"⚠️ Model for '{word}' did not fully converge")

            pickle.dump(model, open(os.path.join(
                MODEL_DIR, f"{word}.pkl"), "wb"))

        except Exception as e:
            logger.error(f"⚠️ Failed to train '{word}': {e}")

    logger.info("✅ Trained all word HMMs.")


if __name__ == "__main__":
    main()
