"""
test_fixed.py – Updated test script using fixed prediction code
"""

from predict_words import WordHMMRecognizer

# Initialize recognizer
rec = WordHMMRecognizer()

# Test video
video_path = "data/s1_processed/bbaf2n.mpg"

print("=" * 80)
print("TESTING FIXED LIP READING SYSTEM")
print("=" * 80)

# Method 1: Using alignment file (if available)
print("\n🔍 Method 1: Prediction with alignment file")
print("-" * 80)
sentence1 = rec.predict_sentence(video_path, use_alignment=True)
print(f"Predicted: {' '.join(sentence1)}")

# Method 2: Using grammar-based segmentation
print("\n🔍 Method 2: Prediction with grammar-based segmentation")
print("-" * 80)
sentence2 = rec.predict_sentence(video_path, use_alignment=False)
print(f"Predicted: {' '.join(sentence2)}")

# Expected result
print("\n✅ Expected: bin blue at f two now")
print("=" * 80)

print("\n📊 COMPARISON:")
print(f"  Method 1 (alignment): {' '.join(sentence1)}")
print(f"  Method 2 (grammar):   {' '.join(sentence2)}")
print(f"  Ground truth:         bin blue at f two now")