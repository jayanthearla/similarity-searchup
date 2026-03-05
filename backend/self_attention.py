import torch
import torch.nn as nn
import math


class SelfAttention(nn.Module):
    """
    Self-Attention Module for Vision Transformer

    All tokens attend to every other token in the sequence.
    This includes:
    - CLS token attends to all patch tokens
    - Patch tokens attend to all patch tokens and CLS token
    """

    def __init__(self, embed_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        assert embed_dim % num_heads == 0, f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"

        self.scale = self.head_dim ** -0.5

        # Linear projections
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.fc_out = nn.Linear(embed_dim, embed_dim)

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x, mask=None):
        """
        Args:
            x: (B, N+1, D) where N+1 includes CLS token + patch tokens
            mask: Optional attention mask

        Returns:
            (B, N+1, D) self-attended tokens
        """
        batch_size = x.shape[0]
        
        # Project to Q, K, V
        Q = self.query(x)  # (B, N+1, D)
        K = self.key(x)    # (B, N+1, D)
        V = self.value(x)  # (B, N+1, D)

        # Reshape for multi-head attention: (B, N+1, D) → (B, N+1, num_heads, head_dim)
        Q = Q.view(batch_size, -1, self.num_heads, self.head_dim)
        K = K.view(batch_size, -1, self.num_heads, self.head_dim)
        V = V.view(batch_size, -1, self.num_heads, self.head_dim)

        # Transpose to (B, num_heads, N+1, head_dim)
        Q = Q.permute(0, 2, 1, 3)
        K = K.permute(0, 2, 1, 3)
        V = V.permute(0, 2, 1, 3)

        # Compute attention scores
        # (B, num_heads, N+1, head_dim) @ (B, num_heads, head_dim, N+1) → (B, num_heads, N+1, N+1)
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        # Apply softmax
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention to values
        # (B, num_heads, N+1, N+1) @ (B, num_heads, N+1, head_dim) → (B, num_heads, N+1, head_dim)
        context = torch.matmul(attn_weights, V)

        # Transpose back: (B, num_heads, N+1, head_dim) → (B, N+1, num_heads, head_dim)
        context = context.permute(0, 2, 1, 3).contiguous()

        # Reshape to (B, N+1, D)
        context = context.view(batch_size, -1, self.embed_dim)

        # Final linear projection + residual connection
        output = self.fc_out(context)
        output = output + x  # Residual connection
        output = self.norm(output)

        return output


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-Head Self-Attention with optional Feed-Forward Network.
    This is a transformer block component.
    """

    def __init__(self, embed_dim: int, num_heads: int = 8, dropout: float = 0.1, mlp_ratio: float = 4.0):
        super().__init__()

        self.attention = SelfAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout)
        
        # Feed-Forward Network
        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, embed_dim),
            nn.Dropout(dropout)
        )

        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x, mask=None):
        """
        Args:
            x: (B, N+1, D)
            mask: Optional attention mask

        Returns:
            (B, N+1, D)
        """
        # Self-attention with residual
        x = self.attention(x, mask=mask)
        
        # MLP with residual
        mlp_out = self.mlp(x)
        x = x + mlp_out
        x = self.norm(x)

        return x
