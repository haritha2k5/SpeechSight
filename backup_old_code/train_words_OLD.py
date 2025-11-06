"""
train_words.py – trains a Hidden Markov Model (HMM) for each word
from GRID Corpus using basic visual (non-DL) features.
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
N_COMPONENTS = 5  # number of HMM states

os.makedirs(MODEL_DIR, exist_ok=True)

extractor = LipExtractor()


def extract_features(video_path):
    lips, _ = extractor.extract_from_video(video_path)
    if len(lips) < 10:
        return None

    intensity = [np.mean(lip) for lip in lips]
    motion = [np.mean(np.abs(np.diff(lip, axis=0))) for lip in lips]
    aspect_ratio = [lip.shape[1] / (lip.shape[0] + 1e-8) for lip in lips]
    pixel_var = [np.var(lip) for lip in lips]

    X = np.array([[lip.shape[1], lip.shape[0], i, m, a, v]
                  for lip, i, m, a, v in zip(lips, intensity, motion, aspect_ratio, pixel_var)], float)
    return X


def main():
    word_sequences = {}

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

    # Train an HMM for each word
    for word, sequences in word_sequences.items():
        all_data = np.vstack(sequences)
        logger.info(
            f"Training word '{word}' on {len(sequences)} samples, {all_data.shape}")

        model = GaussianHMM(n_components=N_COMPONENTS,
                            covariance_type='diag', n_iter=100)
        try:
            model.fit(all_data)
            pickle.dump(model, open(os.path.join(
                MODEL_DIR, f"{word}.pkl"), "wb"))
        except Exception as e:
            logger.warning(f"⚠️ Skipping {word}: {e}")

    logger.info("✅ Trained all word HMMs.")


if __name__ == "__main__":
    main()
