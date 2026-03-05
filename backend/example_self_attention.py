"""
Example: Using Self-Attention for ViT Feature Extraction

This script demonstrates how to use self-attention to enhance ViT embeddings.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from feature_extractor import FeatureExtractor as BaselineFeatureExtractor
from feature_extractor_cross_attention import FeatureExtractor as CrossAttentionFeatureExtractor
from feature_extractor_self_attention import FeatureExtractorSelfAttention
import numpy as np
import time


def compare_feature_extractors(image_path: str):
    """
    Compare baseline ViT, Cross-Attention ViT, and Self-Attention ViT
    """
    
    print(f"\n{'='*70}")
    print(f"Comparing Feature Extractors on: {image_path}")
    print(f"{'='*70}\n")
    
    # Baseline ViT
    print("[1/3] Loading Baseline ViT-B/16...")
    baseline = BaselineFeatureExtractor()
    start = time.time()
    baseline_features = baseline.extract_features(image_path)
    baseline_time = time.time() - start
    print(f"  - Shape: {baseline_features.shape}")
    print(f"  - Time: {baseline_time:.4f}s")
    print(f"  - L2 Norm: {np.linalg.norm(baseline_features):.4f}\n")
    
    # Cross-Attention ViT
    print("[2/3] Loading Cross-Attention ViT-B/16...")
    cross_attn = CrossAttentionFeatureExtractor()
    start = time.time()
    cross_attn_features = cross_attn.extract_features(image_path)
    cross_attn_time = time.time() - start
    print(f"  - Shape: {cross_attn_features.shape}")
    print(f"  - Time: {cross_attn_time:.4f}s")
    print(f"  - L2 Norm: {np.linalg.norm(cross_attn_features):.4f}\n")
    
    # Self-Attention ViT (1 layer)
    print("[3/3] Loading Self-Attention ViT-B/16 (1 layer)...")
    self_attn = FeatureExtractorSelfAttention(num_attention_layers=1)
    start = time.time()
    self_attn_features = self_attn.extract_features(image_path)
    self_attn_time = time.time() - start
    print(f"  - Shape: {self_attn_features.shape}")
    print(f"  - Time: {self_attn_time:.4f}s")
    print(f"  - L2 Norm: {np.linalg.norm(self_attn_features):.4f}\n")
    
    # Compute similarities
    print(f"{'='*70}")
    print("Similarity Analysis (Cosine Similarity)")
    print(f"{'='*70}\n")
    
    def cosine_sim(a, b):
        """Compute cosine similarity between two vectors"""
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)
    
    baseline_cross_sim = cosine_sim(baseline_features, cross_attn_features)
    baseline_self_sim = cosine_sim(baseline_features, self_attn_features)
    cross_self_sim = cosine_sim(cross_attn_features, self_attn_features)
    
    print(f"  Baseline <-> Cross-Attention: {baseline_cross_sim:.4f}")
    print(f"  Baseline <-> Self-Attention:  {baseline_self_sim:.4f}")
    print(f"  Cross-Attention <-> Self-Attention: {cross_self_sim:.4f}\n")
    
    # Feature statistics
    print(f"{'='*70}")
    print("Feature Statistics")
    print(f"{'='*70}\n")
    print(f"  Baseline:          mean={np.mean(baseline_features):.6f}, std={np.std(baseline_features):.6f}")
    print(f"  Cross-Attention:   mean={np.mean(cross_attn_features):.6f}, std={np.std(cross_attn_features):.6f}")
    print(f"  Self-Attention:    mean={np.mean(self_attn_features):.6f}, std={np.std(self_attn_features):.6f}\n")


def extract_features_with_self_attention(image_dir: str, num_layers: int = 1):
    """
    Extract features from a directory using Self-Attention ViT
    """
    print(f"\n{'='*70}")
    print(f"Extracting features from: {image_dir}")
    print(f"Using Self-Attention layers: {num_layers}")
    print(f"{'='*70}\n")
    
    extractor = FeatureExtractorSelfAttention(num_attention_layers=num_layers)
    
    def progress_callback(current, total, filename):
        percent = (current / total) * 100
        print(f"  [{current:3d}/{total:3d}] {percent:5.1f}% - {os.path.basename(filename)}")
    
    start = time.time()
    features, paths, metadata = extractor.extract_from_directory(
        image_dir,
        progress_callback=progress_callback
    )
    elapsed = time.time() - start
    
    print(f"\nResults:")
    print(f"  - Images processed: {len(paths)}")
    print(f"  - Feature shape: {features.shape}")
    print(f"  - Time elapsed: {elapsed:.2f}s")
    print(f"  - Images/sec: {len(paths)/elapsed:.2f}\n")
    
    return features, paths, metadata


# Usage Examples
if __name__ == "__main__":
    
    # Example 1: Compare different attention mechanisms
    # Uncomment and modify the image path
    # compare_feature_extractors("path/to/your/image.jpg")
    
    # Example 2: Extract features from a directory with self-attention
    # Uncomment and modify the directory path
    # extract_features_with_self_attention("path/to/images", num_layers=2)
    
    print("""
    Self-Attention Implementation for Vision Transformer
    =====================================================
    
    Key Components:
    
    1. SelfAttention (self_attention.py)
       - Multi-head self-attention mechanism
       - All tokens attend to all other tokens
       - Includes residual connections and normalization
    
    2. MultiHeadSelfAttention (self_attention.py)
       - Self-attention with feed-forward network
       - Transformer block component
       - Configurable attention heads and MLP ratio
    
    3. FeatureExtractorSelfAttention (feature_extractor_self_attention.py)
       - ViT-B/16 with stacked self-attention layers
       - Configurable number of attention layers
       - Returns L2-normalized 768-dim embeddings
    
    Usage:
    
    from feature_extractor_self_attention import FeatureExtractorSelfAttention
    
    # Initialize with 1 self-attention layer
    extractor = FeatureExtractorSelfAttention(num_attention_layers=1)
    
    # Extract single image
    features = extractor.extract_features("image.jpg")  # (768,)
    
    # Extract from directory
    features, paths, metadata = extractor.extract_from_directory("images/")
    
    Parameters:
    -----------
    - embed_dim: 768 (ViT-B/16 embedding dimension)
    - num_heads: 8 (multi-head attention heads)
    - num_attention_layers: 1+ (stacked self-attention blocks)
    - mlp_ratio: 4.0 (feed-forward hidden dimension ratio)
    - dropout: 0.1 (attention and MLP dropout)
    """)
