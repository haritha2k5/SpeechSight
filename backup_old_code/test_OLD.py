# test.py – simple CLI tester
from predict_words import WordHMMRecognizer

rec = WordHMMRecognizer()
video_path = "data/s1_processed/bbaf2n.mpg"

sentence = rec.predict_sentence(video_path)
print("\n🟢 Predicted Sentence:\n", " ".join(sentence))
