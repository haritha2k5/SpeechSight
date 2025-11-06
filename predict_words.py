"""
predict_words_enhanced.py – ENHANCED VERSION
Predict word or sentence using trained HMMs with better feature extraction
and improved scoring mechanisms.
"""

import os
import pickle
import numpy as np
from lip_extraction import LipExtractor

MODEL_DIR = "models_word_hmms"


class WordHMMRecognizer:
    def __init__(self):
        if not os.path.exists(MODEL_DIR):
            raise FileNotFoundError(
                f"Model directory '{MODEL_DIR}' not found.")

        self.models = {}
        for f in os.listdir(MODEL_DIR):
            if f.endswith(".pkl"):
                word = f.replace(".pkl", "")
                with open(os.path.join(MODEL_DIR, f), "rb") as fh:
                    self.models[word] = pickle.load(fh)

        if not self.models:
            raise RuntimeError("No models found. Run train_words.py first.")

        self.ex = LipExtractor()

        # ✅ GRID corpus grammar structure
        self.grid_structure = {
            'commands': ['bin', 'lay', 'place', 'set'],
            'colors': ['blue', 'green', 'red', 'white'],
            'preps': ['at', 'by', 'in', 'with'],
            'letters': list('abcdefghijklmnopqrstuvwxyz'),
            'digits': ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine'],
            'adverbs': ['again', 'now', 'please', 'soon']
        }

        # Pre-compute vocabularies for each position
        self.position_vocab = [
            self.grid_structure['commands'],   # Position 0
            self.grid_structure['colors'],     # Position 1
            self.grid_structure['preps'],      # Position 2
            self.grid_structure['letters'],    # Position 3
            self.grid_structure['digits'],     # Position 4
            self.grid_structure['adverbs']     # Position 5
        ]

    def _extract_features(self, lips):
        """
        Extract consistent 6-dimensional features from lip regions.
        ✅ ENHANCED: Better normalization and feature computation
        """
        if len(lips) < 5:
            return None

        # Extract all features
        intensity = np.array([np.mean(lip) for lip in lips])
        motion = np.array([np.mean(np.abs(np.diff(lip, axis=0))) if i > 0 else 0
                          for i, lip in enumerate(lips)])
        aspect_ratio = np.array(
            [lip.shape[1] / (lip.shape[0] + 1e-8) for lip in lips])
        pixel_var = np.array([np.var(lip) for lip in lips])
        widths = np.array([lip.shape[1] for lip in lips])
        heights = np.array([lip.shape[0] for lip in lips])

        # Construct feature matrix
        X = np.array([
            [w, h, i, m, a, v]
            for w, h, i, m, a, v in zip(widths, heights, intensity, motion, aspect_ratio, pixel_var)
        ], dtype=float)

        # ✅ ENHANCED: Robust normalization using percentiles (less sensitive to outliers)
        X_q5 = np.percentile(X, 5, axis=0)
        X_q95 = np.percentile(X, 95, axis=0)
        X = (X - X_q5) / (X_q95 - X_q5 + 1e-8)
        X = np.clip(X, 0, 1)  # Clip to valid range

        return X

    def _score_word(self, X, word):
        """
        Score a word with better error handling.
        ✅ ENHANCED: Returns normalized score
        """
        if word not in self.models:
            return -np.inf

        try:
            model = self.models[word]
            score = model.score(X)

            # ✅ ENHANCED: Normalize by sequence length for fair comparison
            normalized_score = score / len(X)

            return normalized_score
        except Exception as e:
            return -np.inf

    def predict_word(self, video_path):
        """Predict single word from video."""
        lips, _ = self.ex.extract_from_video(video_path)
        if len(lips) < 10:
            return "too_short"

        X = self._extract_features(lips)
        if X is None:
            return "no_features"

        best_word, best_score = None, -np.inf
        for w, model in self.models.items():
            score = self._score_word(X, w)
            if score > best_score:
                best_score, best_word = score, w

        return best_word or "unknown"

    def predict_sentence_with_alignment(self, video_path, align_path=None):
        """
        Use alignment file to segment video by word boundaries.
        ✅ ENHANCED: Better frame index computation
        """
        lips, _ = self.ex.extract_from_video(video_path)
        if len(lips) < 12:
            return ["too_short"]

        # Try to load alignment file
        if align_path is None:
            align_path = video_path.replace(".mpg", ".align")

        if os.path.exists(align_path):
            return self._predict_with_alignment(lips, align_path)
        else:
            # Fallback to grammar-based segmentation
            return self._predict_with_grammar(lips)

    def _predict_with_alignment(self, lips, align_path):
        """Use alignment file for precise word boundaries."""
        # Parse alignment file
        alignments = []
        total_ms = 0

        with open(align_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 3:
                    try:
                        start_ms, end_ms, word = int(
                            parts[0]), int(parts[1]), parts[2]
                        if word != 'sil':  # Skip silence
                            alignments.append((start_ms, end_ms, word))
                            total_ms = max(total_ms, end_ms)
                    except ValueError:
                        continue

        if not alignments or total_ms == 0:
            return self._predict_with_grammar(lips)

        total_frames = len(lips)
        results = []

        for start_ms, end_ms, true_word in alignments:
            # ✅ ENHANCED: Better frame index mapping
            start_frame = max(0, int((start_ms / total_ms) * total_frames))
            end_frame = min(total_frames, int(
                (end_ms / total_ms) * total_frames))

            if end_frame - start_frame < 5:
                results.append("unknown")
                continue

            word_lips = lips[start_frame:end_frame]
            X = self._extract_features(word_lips)

            if X is None:
                results.append("unknown")
                continue

            # Get valid words for this position (use grammar if available)
            pos_idx = len(results)
            valid_words = self.position_vocab[pos_idx] if pos_idx < len(
                self.position_vocab) else self.models.keys()

            best_word, best_score = None, -np.inf
            for w in valid_words:
                score = self._score_word(X, w)
                if score > best_score:
                    best_score, best_word = score, w

            results.append(best_word or "unknown")

        return results

    def _predict_with_grammar(self, lips):
        """
        ✅ ENHANCED: Grammar-constrained prediction with better segmentation.
        Uses confidence scores to validate predictions.
        """
        total_frames = len(lips)

        # ✅ ENHANCED: Dynamic segment estimation
        # Estimate frames per word (accounting for variations)
        frames_per_word = max(8, total_frames // 6)

        results = []

        for pos_idx in range(6):
            # ✅ ENHANCED: Variable segment length based on position
            # Commands/colors/adverbs tend to be longer
            # Letters/digits/preps tend to be shorter
            if pos_idx in [1]:  # colors are longest
                offset = frames_per_word + 2
            elif pos_idx in [0, 5]:  # commands, adverbs
                offset = frames_per_word
            else:
                offset = frames_per_word - 1

            start = sum([max(8, total_frames // 6) for _ in range(pos_idx)])
            end = min(start + offset, total_frames)

            if end - start < 5:
                results.append("unknown")
                continue

            word_lips = lips[start:end]
            X = self._extract_features(word_lips)

            if X is None:
                results.append("unknown")
                continue

            # ✅ ENHANCED: Score all valid words at this position
            valid_words = self.position_vocab[pos_idx]

            best_word, best_score = None, -np.inf
            scores = {}

            for w in valid_words:
                score = self._score_word(X, w)
                scores[w] = score
                if score > best_score:
                    best_score, best_word = score, w

            # ✅ ENHANCED: Debug output (optional)
            # print(f"  Position {pos_idx}: {best_word} (score={best_score:.2f})")
            # print(f"    Top candidates: {sorted(scores.items(), key=lambda x: x[1], reverse=True)[:3]}")

            results.append(best_word or "unknown")

        return results

    def predict_sentence(self, video_path, use_alignment=True):
        """
        Main prediction interface.

        Args:
            video_path: Path to video file
            use_alignment: If True, try to use .align file for word boundaries

        Returns:
            List of predicted words
        """
        if use_alignment:
            return self.predict_sentence_with_alignment(video_path)
        else:
            lips, _ = self.ex.extract_from_video(video_path)
            return self._predict_with_grammar(lips)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python predict_words.py <video_path>")
        sys.exit(1)

    rec = WordHMMRecognizer()
    video_path = sys.argv[1]

    print("🔍 Predicting with alignment (if available)...")
    sentence = rec.predict_sentence(video_path, use_alignment=True)
    print("🟢 Predicted sentence:", " ".join(sentence))

    print("\n🔍 Predicting with grammar-based segmentation...")
    sentence2 = rec.predict_sentence(video_path, use_alignment=False)
    print("🟢 Predicted sentence:", " ".join(sentence2))
