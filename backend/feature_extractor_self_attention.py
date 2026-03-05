"""
Feature extraction using TorchVision ViT-B/16 + Self-Attention
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import torch.nn as nn
from torchvision.models import vit_b_16, ViT_B_16_Weights
from torchvision import transforms
from PIL import Image
import numpy as np
import logging
from typing import Optional, Callable

from self_attention import SelfAttention, MultiHeadSelfAttention

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureExtractorSelfAttention:
    """
    Extract 768-dim ViT-B/16 embeddings using Self-Attention.
    
    Self-attention allows all tokens (CLS + patch tokens) to attend to each other,
    creating richer contextual representations.
    """

    def __init__(self, device: Optional[str] = None, num_attention_layers: int = 1):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")

        # Load ViT
        logger.info("Loading ViT-B/16 model...")
        weights = ViT_B_16_Weights.IMAGENET1K_V1
        self.model = vit_b_16(weights=weights)

        # Self-Attention Module(s)
        self.num_attention_layers = num_attention_layers
        self.self_attention_layers = nn.ModuleList([
            MultiHeadSelfAttention(
                embed_dim=768,
                num_heads=8,
                dropout=0.1,
                mlp_ratio=4.0
            )
            for _ in range(num_attention_layers)
        ])

        self.model.to(self.device).eval()
        for layer in self.self_attention_layers:
            layer.to(self.device).eval()

        self.feature_dim = 768

        # Image transforms
        self.transform = transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            )
        ])

    def _forward_features(self, x):
        """
        ViT forward + Self-Attention layers
        """
        x = self.model._process_input(x)

        B = x.shape[0]
        cls_token = self.model.class_token.expand(B, -1, -1)
        x = torch.cat([cls_token, x], dim=1)  # (B, N+1, 768)

        x = self.model.encoder(x)  # (B, N+1, 768)

        # Apply self-attention layers to all tokens
        for self_attn in self.self_attention_layers:
            x = self_attn(x)

        # Extract CLS token as final embedding
        cls_token = x[:, 0, :]  # (B, 768)

        return cls_token

    @torch.no_grad()
    def extract_features(self, image_path: str) -> np.ndarray:
        """Extract self-attention enhanced ViT features from image."""
        try:
            img = Image.open(image_path).convert("RGB")
            img = self.transform(img).unsqueeze(0).to(self.device)

            feat = self._forward_features(img)
            feat = feat.cpu().numpy().squeeze()

            # L2 normalization
            norm = np.linalg.norm(feat)
            if norm > 0:
                feat = feat / norm

            return feat

        except Exception as e:
            logger.error(f"Error extracting features from {image_path}: {e}")
            return None

    def extract_from_directory(
        self,
        directory_path: str,
        progress_callback: Optional[Callable[[int, int, str], None]] = None
    ):
        """Extract features from all images in directory."""
        import glob

        extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.webp']
        image_paths = []

        for ext in extensions:
            image_paths.extend(glob.glob(os.path.join(directory_path, '**', ext), recursive=True))

        image_paths = sorted(set(image_paths))

        if not image_paths:
            logger.warning("No images found.")
            return np.array([]), [], {}

        features, valid_paths = [], []

        for i, img_path in enumerate(image_paths):
            feat = self.extract_features(img_path)
            if feat is not None:
                features.append(feat)
                valid_paths.append(img_path)

            if progress_callback:
                progress_callback(i + 1, len(image_paths), img_path)

        features = np.array(features, dtype='float32')

        metadata = {
            "num_images": len(valid_paths),
            "feature_dim": self.feature_dim,
            "device": self.device,
            "num_attention_layers": self.num_attention_layers,
            "model_type": "ViT-B/16 + Self-Attention"
        }

        return features, valid_paths, metadata
