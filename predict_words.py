"""
predict_words.py – predict word or sentence using trained HMMs.
"""

import os
import pickle
import numpy as np
from lip_extraction import LipExtractor

MODEL_DIR = "models_word_hmms"


class WordHMMRecognizer:
    def __init__(self):
        if not os.path.exists(MODEL_DIR):
            raise FileNotFoundError(f"Model directory '{MODEL_DIR}' not found.")

        self.models = {}
        for f in os.listdir(MODEL_DIR):
            if f.endswith(".pkl"):
                word = f.replace(".pkl", "")
                with open(os.path.join(MODEL_DIR, f), "rb") as fh:
                    self.models[word] = pickle.load(fh)

        if not self.models:
            raise RuntimeError("No models found. Run train_words.py first.")

        self.ex = LipExtractor()

    def _extract_features(self, lips):
        intensity = [np.mean(lip) for lip in lips]
        motion = [np.mean(np.abs(np.diff(lip, axis=0))) for lip in lips]
        aspect_ratio = [lip.shape[1] / (lip.shape[0] + 1e-8) for lip in lips]
        pixel_var = [np.var(lip) for lip in lips]
        X = np.array([[lip.shape[1], lip.shape[0], i, m, a, v]
                      for lip, i, m, a, v in zip(lips, intensity, motion, aspect_ratio, pixel_var)], float)
        return X

    def predict_word(self, video_path):
        lips, _ = self.ex.extract_from_video(video_path)
        if len(lips) < 10:
            return "too_short"

        X = self._extract_features(lips)
        best_word, best_score = None, -1e9

        for w, model in self.models.items():
            try:
                score = model.score(X)
                if score > best_score:
                    best_score, best_word = score, w
            except Exception:
                continue

        return best_word or "unknown"

    def predict_word_with_score(self, video_path):
        lips, _ = self.ex.extract_from_video(video_path)
        if len(lips) < 10:
            return "too_short", None

        X = self._extract_features(lips)
        scores = {}

        for w, model in self.models.items():
            try:
                scores[w] = model.score(X)
            except Exception:
                pass

        if not scores:
            return "unknown", None

        best_word = max(scores, key=scores.get)
        return best_word, scores[best_word]

    def predict_sentence(self, video_path, segments=6):
        """
        Split a long video into N segments and predict each word separately.
        """
        lips, _ = self.ex.extract_from_video(video_path)
        if len(lips) < 12:
            return ["too_short"]

        step = max(8, len(lips) // segments)
        results = []

        for i in range(segments):
            sub = lips[i * step:(i + 1) * step]
            if len(sub) < 5:
                continue

            X = self._extract_features(sub)
            best_word, best_score = None, -1e9

            for w, model in self.models.items():
                try:
                    score = model.score(X)
                    if score > best_score:
                        best_score, best_word = score, w
                except Exception:
                    continue
            results.append(best_word or "unknown")

        # clean duplicates
        cleaned = [w for i, w in enumerate(results) if i == 0 or w != results[i-1]]
        return cleaned


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python predict_words.py <path_to_video>")
        sys.exit(1)

    rec = WordHMMRecognizer()
    video_path = sys.argv[1]
    print("🟢 Predicted sentence:", " ".join(rec.predict_sentence(video_path)))
