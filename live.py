# live.py  ←  YOUR LIVE LIP-READER
import cv2
import numpy as np
import pickle
import json
import logging
from lip_extraction import LipExtractor
from hmmlearn import hmm

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# LOAD BRAIN + DICTIONARY
with open("grid_hmm.pkl", "rb") as f:
    model: hmm.GaussianHMM = pickle.load(f)      # ← ADD THIS LINE
with open("phoneme_dict.json", "r", encoding="utf-8") as f:
    DICT = json.load(f)                          # ← ADD THIS LINE

PHONEMES = "p l eɪ s b l u ɪ n eɪ n aɪ n p ʊ t ɹ ɛ d ɡ ɹ i n w aɪ t æ t b aɪ w ɪ θ".split()
extractor = LipExtractor()

cap = cv2.VideoCapture(0)          # 0 = webcam
buffer = []                        # last 40 frames
sentence = ""

print("LIVE LIP-READER READY!  Say something → press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = extractor.face_mesh.process(rgb)

    if results.multi_face_landmarks:
        lip_crop, _ = extractor._extract_lip_region(
            frame, results.multi_face_landmarks[0])
        if lip_crop is not None:
            w, h = lip_crop.shape[1], lip_crop.shape[0]
            buffer.append([w, h])
            cv2.putText(frame, "DETECTED", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # KEEP ONLY LAST 40 FRAMES
    if len(buffer) > 40:
        buffer = buffer[-40:]

    # PREDICT EVERY 40 FRAMES
    if len(buffer) == 40:
        X = np.array(buffer, dtype=float)
        X = (X - X.min(0)) / (X.max(0) - X.min(0) + 1e-8)
        states = model.predict(X)
        seq = [PHONEMES[s % len(PHONEMES)] for s in states]

        words = []
        i = 0
        while i < len(seq):
            for sz in (4, 3, 2, 1):
                chunk = " ".join(seq[i:i+sz])
                word = DICT.get(chunk, None)
                if word and word != "?":
                    words.append(word)
                    i += sz
                    break
            else:
                i += 1
        sentence = " ".join(words[:6])
        log.info(f"LIVE → {sentence}")

    # SHOW LIVE FEED
    cv2.putText(frame, sentence, (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
    cv2.imshow("LIVE LIP-READER", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("LIVE SESSION ENDED")
