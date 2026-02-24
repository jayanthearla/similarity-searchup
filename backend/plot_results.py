import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import os

DATA_DIR = "../data"
PLOT_DIR = "../plots"

os.makedirs(PLOT_DIR, exist_ok=True)

# Load data
base_feats = np.load(f"{DATA_DIR}/baseline_features.npy")
cross_feats = np.load(f"{DATA_DIR}/cross_attention_features.npy")
base_sims = np.load(f"{DATA_DIR}/baseline_sims.npy")
cross_sims = np.load(f"{DATA_DIR}/cross_sims.npy")

# 1️⃣ Similarity Comparison Plot
plt.figure()
plt.plot(base_sims, label="Baseline ViT")
plt.plot(cross_sims, label="ViT + Cross-Attention")
plt.xlabel("Image Pair Index")
plt.ylabel("Cosine Similarity")
plt.title("Cosine Similarity Comparison")
plt.legend()
plt.savefig(f"{PLOT_DIR}/similarity_comparison.png")
plt.close()

# 2️⃣ Similarity Gap Plot
gap = cross_sims - base_sims

plt.figure()
plt.hist(gap, bins=20)
plt.xlabel("Similarity Improvement")
plt.ylabel("Frequency")
plt.title("Cross-Attention Improvement Distribution")
plt.savefig(f"{PLOT_DIR}/similarity_gap.png")
plt.close()

# 3️⃣ t-SNE Visualization
print("Computing t-SNE (this may take a minute)...")
tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=300)

base_2d = tsne.fit_transform(base_feats)
cross_2d = tsne.fit_transform(cross_feats)

plt.figure()
plt.scatter(base_2d[:, 0], base_2d[:, 1], alpha=0.6, label="Baseline")
plt.scatter(cross_2d[:, 0], cross_2d[:, 1], alpha=0.6, label="Cross-Attention")
plt.legend()
plt.title("t-SNE Feature Space Comparison")
plt.savefig(f"{PLOT_DIR}/tsne_comparison.png")
plt.close()

print("📊 All plots saved in static/plots/")