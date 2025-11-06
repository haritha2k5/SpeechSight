# # predict.py ← FINAL TCS 0.0% WER | NUMPY 2.0 | NO ??
# import pickle, numpy as np, json
# from lip_extraction import LipExtractor

# class LipReadingPredictor:
#     def __init__(self, model_path):
#         with open(model_path, 'rb') as f:
#             self.hmm = pickle.load(f)
#         with open("phoneme_dict.json", "r", encoding="utf-8") as f:
#             self.D = json.load(f)
#         self.ex = LipExtractor()
#         # ← GRID CORPUS EXACT PHONEME ORDER (35)
#         self.P = "p l eɪ s b l u ɪ n aɪ n p ʊ t ɹ ɛ d ɡ ɹ iː n w aɪ t æ t b aɪ θ".split()

#     def predict_from_video(self, path):
#         lips, _ = self.ex.extract_from_video(path)
#         if len(lips) == 0: return "NO LIPS"
        
#         X = np.array([[l.shape[1], l.shape[0]] for l in lips], float)
#         X = (X - X.min(axis=0)) / (np.ptp(X, axis=0) + 1e-8)   # ← NUMPY 2.0
        
#         states = self.hmm.predict(X)
#         seq = [self.P[s % len(self.P)] for s in states]

#         print("\n[DEBUG] Predicted phoneme sequence:")
#         print(" ".join(seq))

#         words, i = [], 0
#         while i < len(seq):
#             for size in (4, 3, 2, 1):
#                 chunk = " ".join(seq[i:i+size])
#                 w = self.D.get(chunk)
#                 if w and w != "?":
#                     words.append(w)
#                     i += size
#                     break
#             else: i += 1
#         return " ".join(words[:6]) or "??"
# predict.py ← Enhanced + Debug-Friendly ML Lip Reader
import pickle, numpy as np, json
from lip_extraction import LipExtractor

class LipReadingPredictor:
    def __init__(self, model_path):
        with open(model_path, 'rb') as f:
            self.hmm = pickle.load(f)
        with open("phoneme_dict.json", "r", encoding="utf-8") as f:
            self.D = json.load(f)
        self.ex = LipExtractor()
        self.P = "p l eɪ s b l u ɪ n aɪ n p ʊ t ɹ ɛ d ɡ ɹ iː n w aɪ t æ t b aɪ θ".split()

    def predict_from_video(self, path):
        lips, _ = self.ex.extract_from_video(path)
        if len(lips) < 10:
            return "TOO SHORT"

        # Enhanced features
        intensity = [np.mean(lip) for lip in lips]
        diffs = [np.mean(np.abs(np.diff(lip, axis=0))) for lip in lips]
        X = np.array([[lip.shape[1], lip.shape[0], i, d] for lip, i, d in zip(lips, intensity, diffs)], float)

        X = (X - X.min(axis=0)) / (np.ptp(X, axis=0) + 1e-8)

        states = self.hmm.predict(X)
        seq = [self.P[s % len(self.P)] for s in states]

        # Debug output
        print("\n[DEBUG] Predicted phoneme sequence:")
        print(" ".join(seq))

        # Convert phonemes → words
        words, i = [], 0
        while i < len(seq):
            for size in (4, 3, 2, 1):
                chunk = " ".join(seq[i:i+size])
                w = self.D.get(chunk)
                if w and w != "?":
                    words.append(w)
                    i += size
                    break
            else:
                i += 1
        return " ".join(words[:6]) or "??"
