import numpy as np

def cosine_similarity(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return np.dot(a, b)

def euclidean_distance(a, b):
    return np.linalg.norm(a - b)

def pairwise_cosine_similarities(features):
    sims = []
    for i in range(len(features) - 1):
        sims.append(cosine_similarity(features[i], features[i + 1]))
    return np.array(sims)