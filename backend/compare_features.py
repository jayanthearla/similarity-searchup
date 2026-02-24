import os
import numpy as np

from feature_extractor import FeatureExtractor
from feature_extractor_cross_attention import FeatureExtractor as CAFeatureExtractor

DATA_DIR = "../data"        # <-- direct PNG files here
PLOT_DIR = "plots"

os.makedirs(PLOT_DIR, exist_ok=True)

def get_images(folder):
    return [
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp"))
    ]

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def main():
    images = get_images(DATA_DIR)

    if len(images) < 2:
        print("❌ Need at least 2 images to compare")
        return

    base_extractor = FeatureExtractor()
    ca_extractor = CAFeatureExtractor()

    base_features = []
    ca_features = []

    print(f"🔍 Processing {len(images)} images...")

    for img in images:
        base_features.append(base_extractor.extract_features(img))
        ca_features.append(ca_extractor.extract_features(img))

    base_features = np.array(base_features)
    ca_features = np.array(ca_features)

    np.save(f"{DATA_DIR}/baseline_features.npy", base_features)
    np.save(f"{DATA_DIR}/cross_attention_features.npy", ca_features)

    # Similarity between consecutive images
    base_sims = []
    ca_sims = []

    for i in range(len(images) - 1):
        base_sims.append(cosine_similarity(base_features[i], base_features[i + 1]))
        ca_sims.append(cosine_similarity(ca_features[i], ca_features[i + 1]))

    np.save(f"{DATA_DIR}/baseline_sims.npy", base_sims)
    np.save(f"{DATA_DIR}/cross_sims.npy", ca_sims)

    print("✅ Feature extraction & similarity comparison done")

if __name__ == "__main__":
    main()