# main.py  ←  Optimized ML Lip Reading Trainer (with MAX_VIDEOS limiter)
import os
import numpy as np
import pickle
import logging
import json
from hmmlearn import hmm
from lip_extraction import LipExtractor
from predict import LipReadingPredictor
from jiwer import wer

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# ==============================================================
# CONFIGURATION
# ==============================================================
BASE_PATH = "data"
# choose which speakers to include
SPEAKERS = [f"s{i}_processed" for i in range(1, 6)]
# ✅ limit for faster training
MAX_VIDEOS = 300
MODEL_PATH = "grid_hmm.pkl"

# ==============================================================
# 1. COLLECT TRAINING VIDEOS
# ==============================================================
videos = []
for spk in SPEAKERS:
    folder = os.path.join(BASE_PATH, spk)
    if not os.path.exists(folder):
        log.warning(f"Missing folder {folder}")
        continue
    clips = [os.path.join(spk, f) for f in os.listdir(folder)
             if f.lower().endswith(('.mpg', '.mp4', '.avi'))]
    videos.extend(clips)
    log.info(f"{spk}: {len(clips)} clips found")

# limit total count
videos = videos[:MAX_VIDEOS]
if not videos:
    log.error("No videos found! Check your dataset structure.")
    exit()

log.info(f"Training on {len(videos)} GRID videos (subset)")

# ==============================================================
# 2. FEATURE EXTRACTION  (width, height, intensity, motion)
# ==============================================================
extractor = LipExtractor()
all_X, all_len = [], []

for vid_path in sorted(videos):
    full = os.path.join(BASE_PATH, vid_path)
    try:
        lips, _ = extractor.extract_from_video(full)
    except Exception as e:
        log.error(f"Error processing {vid_path}: {e}")
        continue

    if len(lips) < 10:
        log.warning(f"Too few frames ({len(lips)}) in {vid_path}")
        continue

    intensity = [np.mean(lip) for lip in lips]
    motion = [np.mean(np.abs(np.diff(lip, axis=0))) for lip in lips]
    X = np.array([[lip.shape[1], lip.shape[0], i, m]
                  for lip, i, m in zip(lips, intensity, motion)], dtype=float)

    X = (X - X.min(0)) / (X.max(0) - X.min(0) + 1e-8)
    all_X.append(X)
    all_len.append(len(X))

X = np.vstack(all_X)
log.info(f"Final training matrix: {X.shape}")

# ==============================================================
# 3. TRAIN HMM MODEL
# ==============================================================
model = hmm.GaussianHMM(
    n_components=50,
    covariance_type="diag",
    n_iter=300,
    verbose=True
)
model.fit(X, lengths=all_len)

with open(MODEL_PATH, "wb") as f:
    pickle.dump(model, f)
log.info(f"✅ Model trained & saved to {MODEL_PATH}")

# ==============================================================
# 4. QUICK TEST ON ONE CLIP
# ==============================================================
with open("phoneme_dict.json", "r", encoding="utf-8") as f:
    DICT = json.load(f)

sample_vid = os.path.join(BASE_PATH, "s1_processed", "bbaf2n.mpg")
if os.path.exists(sample_vid):
    pred = LipReadingPredictor(MODEL_PATH)
    result = pred.predict_from_video(sample_vid)
    gt = "place blue in A nine"
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETE — SAMPLE TEST")
    print("="*60)
    print(f"VIDEO  → {sample_vid}")
    print(f"PRED   → {result}")
    print(f"TRUE   → {gt}")
    print(f"WER    → {wer(gt, result):.1%}")
    print("="*60)
else:
    log.warning("Sample test video not found — skip quick test.")
