"""
Feature extraction using TorchVision ViT-B/16 + Cross Attention
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
from torchvision.models import vit_b_16, ViT_B_16_Weights
from torchvision import transforms
from PIL import Image
import numpy as np
import logging
from typing import Optional, Callable

from cross_attention import CrossAttention

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureExtractor:
    """Extract 768-dim ViT-B/16 embeddings using Cross-Attention"""

    def __init__(self, device: Optional[str] = None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")

        # Load ViT
        logger.info("Loading ViT-B/16 model...")
        weights = ViT_B_16_Weights.IMAGENET1K_V1
        self.model = vit_b_16(weights=weights)

        # Cross Attention Module
        self.cross_attention = CrossAttention(
            embed_dim=768,
            num_heads=8
        )

        self.model.to(self.device).eval()
        self.cross_attention.to(self.device).eval()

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
        ViT forward + Cross Attention
        """
        x = self.model._process_input(x)

        B = x.shape[0]
        cls_token = self.model.class_token.expand(B, -1, -1)
        x = torch.cat([cls_token, x], dim=1)

        x = self.model.encoder(x)

        cls_token = x[:, :1, :]        # (B, 1, 768)
        patch_tokens = x[:, 1:, :]    # (B, N, 768)

        # Apply Cross Attention
        cls_token = self.cross_attention(
            query=cls_token,
            key=patch_tokens,
            value=patch_tokens
        )

        return cls_token.squeeze(1)

    @torch.no_grad()
    def extract_features(self, image_path: str) -> np.ndarray:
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
            "device": self.device
        }

        return features, valid_paths, metadata