import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from feature_extractor import FeatureExtractor as FeatureExtractor1
from feature_extractor_m2 import FeatureExtractor as FeatureExtractor2


DATASET_PATH = r"C:\Users\eerla\Desktop\simdata\NEU-DET\validation\images"


# -----------------------------
# Load dataset from subfolders
# -----------------------------
def load_dataset(path):

    image_paths = []
    labels = []

    for root, dirs, files in os.walk(path):

        for file in files:

            if file.lower().endswith((".jpg",".jpeg",".png",".bmp",".webp")):

                full_path = os.path.join(root,file)
                label = os.path.basename(root)

                image_paths.append(full_path)
                labels.append(label)

    return image_paths, labels


# -----------------------------
# Feature extraction
# -----------------------------
def extract_features(image_paths, extractor):

    features = []

    for i,img in enumerate(image_paths):

        print(f"Processing {i+1}/{len(image_paths)}")

        feat = extractor.extract_features(img)

        if feat is not None:
            features.append(feat)

    return np.array(features)


# -----------------------------
# Accuracy + predictions
# -----------------------------
def compute_accuracy(features,labels):

    sim = cosine_similarity(features)

    correct = 0
    preds = []

    for i in range(len(labels)):

        sim[i,i] = -1

        idx = np.argmax(sim[i])
        preds.append(labels[idx])

        if labels[idx] == labels[i]:
            correct += 1

    return correct / len(labels), preds


# -----------------------------
# Recall@K
# -----------------------------
def compute_recall_at_k(features,labels,k=5):

    sim = cosine_similarity(features)

    correct = 0

    for i in range(len(labels)):

        sim[i,i] = -1

        topk = np.argsort(sim[i])[-k:]
        retrieved_labels = [labels[j] for j in topk]

        if labels[i] in retrieved_labels:
            correct += 1

    return correct / len(labels)


# -----------------------------
# Mean Average Precision
# -----------------------------
def compute_map(features,labels):

    sim = cosine_similarity(features)
    APs = []

    for i in range(len(labels)):

        sim[i,i] = -1
        ranked = np.argsort(sim[i])[::-1]

        correct = 0
        precision_sum = 0

        for rank,j in enumerate(ranked):

            if labels[j] == labels[i]:

                correct += 1
                precision = correct / (rank+1)
                precision_sum += precision

        if correct > 0:
            APs.append(precision_sum / correct)

    return np.mean(APs)


# -----------------------------
# Evaluate one extractor
# -----------------------------
def evaluate_model(name,extractor,image_paths,labels):

    print("\n===================================")
    print(f"Evaluating {name}")
    print("===================================")

    features = extract_features(image_paths,extractor)

    acc, preds = compute_accuracy(features,labels)
    recall5 = compute_recall_at_k(features,labels,5)
    mAP = compute_map(features,labels)

    return {
        "accuracy":acc,
        "recall5":recall5,
        "mAP":mAP
    }, preds, features


# -----------------------------
# Improvement calculation
# -----------------------------
def compute_improvement(m1,m2):

    improvement = {}

    for key in m1:

        improvement[key] = ((m2[key] - m1[key]) / m1[key]) * 100

    return improvement


# -----------------------------
# Metric comparison bar chart
# -----------------------------
def plot_metrics(m1,m2):

    metrics = ["accuracy","recall5","mAP"]

    m1_vals = [m1[m] for m in metrics]
    m2_vals = [m2[m] for m in metrics]

    x = np.arange(len(metrics))
    width = 0.35

    plt.figure()

    plt.bar(x-width/2, m1_vals, width, label="FeatureExtractor")
    plt.bar(x+width/2, m2_vals, width, label="FeatureExtractor_m2")

    plt.xticks(x, metrics)
    plt.ylabel("Score")
    plt.title("Model Performance Comparison")
    plt.legend()

    plt.tight_layout()
    plt.show()


# -----------------------------
# Confusion matrix plot
# -----------------------------
def plot_confusion(true,pred,title):

    classes = sorted(list(set(true)))

    cm = confusion_matrix(true,pred,labels=classes)

    disp = ConfusionMatrixDisplay(cm,display_labels=classes)

    disp.plot(cmap="Blues")
    plt.title(title)

    plt.show()


# -----------------------------
# Cosine similarity distribution
# -----------------------------
def plot_similarity_distribution(features, labels, title):

    sim = cosine_similarity(features)

    same = []
    diff = []

    for i in range(len(labels)):
        for j in range(i+1,len(labels)):

            if labels[i] == labels[j]:
                same.append(sim[i,j])
            else:
                diff.append(sim[i,j])

    plt.figure()

    plt.hist(same, bins=50, alpha=0.6, label="Same Class")
    plt.hist(diff, bins=50, alpha=0.6, label="Different Class")

    plt.xlabel("Cosine Similarity")
    plt.ylabel("Frequency")
    plt.title(title)
    plt.legend()

    plt.show()


# -----------------------------
# MAIN
# -----------------------------
def main():

    print("Loading dataset...")

    image_paths,labels = load_dataset(DATASET_PATH)

    print("Images:",len(image_paths))
    print("Classes:",set(labels))


    model1_results, preds1, features1 = evaluate_model(
        "FeatureExtractor (CLS)",
        FeatureExtractor1(),
        image_paths,
        labels
    )


    model2_results, preds2, features2 = evaluate_model(
        "FeatureExtractor_M2 (CLS+PatchMean)",
        FeatureExtractor2(),
        image_paths,
        labels
    )


    improvement = compute_improvement(model1_results,model2_results)


    print("\n================ RESULTS ================")

    print("\nModel 1 (CLS only)")
    for k,v in model1_results.items():
        print(k,":",round(v,4))


    print("\nModel 2 (CLS + Patch Mean)")
    for k,v in model2_results.items():
        print(k,":",round(v,4))


    print("\nImprovement of Model2 over Model1 (%)")
    for k,v in improvement.items():
        print(k,":",round(v,2),"%")

    print("=========================================")


    # Metric comparison chart
    plot_metrics(model1_results,model2_results)

    # Confusion matrices
    plot_confusion(labels,preds1,"Confusion Matrix - FeatureExtractor")
    plot_confusion(labels,preds2,"Confusion Matrix - FeatureExtractor_M2")

    # Cosine similarity distributions
    plot_similarity_distribution(
        features1,
        labels,
        "Cosine Similarity Distribution - FeatureExtractor"
    )

    plot_similarity_distribution(
        features2,
        labels,
        "Cosine Similarity Distribution - FeatureExtractor_M2"
    )


if __name__ == "__main__":
    main()