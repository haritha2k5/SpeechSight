import os

ALIGN_BASE = r"data\s1_processed\align"  # change if align files are elsewhere

for file in os.listdir(ALIGN_BASE):
    if file.endswith(".align"):
        align_path = os.path.join(ALIGN_BASE, file)
        txt_path = align_path.replace(".align", ".txt")

        with open(align_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        words = [l.strip().split()[-1] for l in lines if l.strip()]
        # remove 'sil' and any timestamps
        words = [w for w in words if w != "sil"]

        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(" ".join(words))

        print(f"✅ Created {os.path.basename(txt_path)} -> {' '.join(words)}")
