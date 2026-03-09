import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity

from feature_extractor import FeatureExtractor as FE_M1
from feature_extractor_m2 import FeatureExtractor as FE_M2
from feature_extractor_m3 import FeatureExtractor as FE_M3
from feature_extractor_m4 import FeatureExtractor as FE_M4
from feature_extractor_cross_attention import FeatureExtractor as FE_Cross

DATASET_PATH = r"d:\sim\NEU Metal Surface Defects Data\test"
PLOT_DIR = r"d:\sim\similarity-search\plots"

os.makedirs(PLOT_DIR, exist_ok=True)

def load_dataset(path):
    image_paths, labels = [], []
    for root, dirs, files in os.walk(path):
        for file in files:
            if file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                image_paths.append(os.path.join(root, file))
                labels.append(os.path.basename(root))
    return image_paths, labels

def extract_features(image_paths, extractor):
    features, valid_labels = [], []
    for i, img in enumerate(image_paths):
        print(f"Processing {i+1}/{len(image_paths)}")
        feat = extractor.extract_features(img)
        if feat is not None:
            features.append(feat)
            valid_labels.append(labels[i])
    return np.array(features), valid_labels

def compute_accuracy(features, labels):
    sim = cosine_similarity(features)
    correct = 0
    for i in range(len(labels)):
        sim[i, i] = -1
        if labels[np.argmax(sim[i])] == labels[i]:
            correct += 1
    return correct / len(labels)

def compute_recall_at_k(features, labels, k=5):
    sim = cosine_similarity(features)
    correct = 0
    for i in range(len(labels)):
        sim[i, i] = -1
        topk = np.argsort(sim[i])[-k:]
        if labels[i] in [labels[j] for j in topk]:
            correct += 1
    return correct / len(labels)

def compute_map(features, labels):
    sim = cosine_similarity(features)
    APs = []
    for i in range(len(labels)):
        sim[i, i] = -1
        ranked = np.argsort(sim[i])[::-1]
        correct, precision_sum = 0, 0
        for rank, j in enumerate(ranked):
            if labels[j] == labels[i]:
                correct += 1
                precision_sum += correct / (rank + 1)
        if correct > 0:
            APs.append(precision_sum / correct)
    return np.mean(APs)

def get_cosine_similarities(features, labels):
    sim = cosine_similarity(features)
    same, diff = [], []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            if labels[i] == labels[j]:
                same.append(sim[i, j])
            else:
                diff.append(sim[i, j])
    return same, diff

print("Loading dataset...")
image_paths, labels = load_dataset(DATASET_PATH)
print(f"Images: {len(image_paths)}, Classes: {len(set(labels))}")

models = {
    "M1 (CLS)": FE_M1(),
    "M2 (CLS+Mean)": FE_M2(),
    "M3 (CLS+CosSim)": FE_M3(),
    "M4 (PatchMean)": FE_M4(),
    "Cross-Attention": FE_Cross()
}

results = {}
for name, extractor in models.items():
    print(f"\n{'='*50}\nEvaluating {name}\n{'='*50}")
    features, valid_labels = extract_features(image_paths, extractor)
    
    if len(features) == 0:
        print(f"Skipping {name} - no valid features extracted")
        continue
    
    acc = compute_accuracy(features, valid_labels)
    recall5 = compute_recall_at_k(features, valid_labels, 5)
    mAP = compute_map(features, valid_labels)
    same, diff = get_cosine_similarities(features, valid_labels)
    
    results[name] = {
        "accuracy": acc,
        "recall@5": recall5,
        "mAP": mAP,
        "same_class_sim": same,
        "diff_class_sim": diff
    }
    print(f"Accuracy: {acc:.4f}, Recall@5: {recall5:.4f}, mAP: {mAP:.4f}")

# Plot 1: Cosine Similarity Distributions
n_models = len(results)
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()
for idx, (name, data) in enumerate(results.items()):
    axes[idx].hist(data["same_class_sim"], bins=30, alpha=0.6, label="Same Class", color="green")
    axes[idx].hist(data["diff_class_sim"], bins=30, alpha=0.6, label="Different Class", color="red")
    axes[idx].set_xlabel("Cosine Similarity")
    axes[idx].set_ylabel("Frequency")
    axes[idx].set_title(name)
    axes[idx].legend()
for idx in range(n_models, 6):
    axes[idx].axis('off')
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/cosine_similarity_distributions.png", dpi=300)
print(f"\nSaved: {PLOT_DIR}/cosine_similarity_distributions.png")

# Plot 2: Accuracy Comparison
names = list(results.keys())
accuracies = [results[n]["accuracy"] for n in names]
plt.figure(figsize=(10, 6))
plt.bar(names, accuracies, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])
plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")
plt.xticks(rotation=15, ha='right')
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/accuracy_comparison.png", dpi=300)
print(f"Saved: {PLOT_DIR}/accuracy_comparison.png")

# Plot 3: Recall@5 Comparison
recall5_vals = [results[n]["recall@5"] for n in names]
plt.figure(figsize=(10, 6))
plt.bar(names, recall5_vals, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])
plt.ylabel("Recall@5")
plt.title("Model Recall@5 Comparison")
plt.xticks(rotation=15, ha='right')
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/recall5_comparison.png", dpi=300)
print(f"Saved: {PLOT_DIR}/recall5_comparison.png")

# Plot 4: mAP Comparison
map_vals = [results[n]["mAP"] for n in names]
plt.figure(figsize=(10, 6))
plt.bar(names, map_vals, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])
plt.ylabel("mAP")
plt.title("Model mAP Comparison")
plt.xticks(rotation=15, ha='right')
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/map_comparison.png", dpi=300)
print(f"Saved: {PLOT_DIR}/map_comparison.png")

print("\n" + "="*50)
print("All plots generated successfully!")
print("="*50)
