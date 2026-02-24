import torch
import torch.nn as nn


class CrossAttention(nn.Module):
    """
    Cross-Attention Module

    Query attends to Key-Value
    Example:
        - Query: CLS token
        - Key, Value: Patch tokens
    """

    def __init__(self, embed_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads

        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value):
        """
        Args:
            query: (B, 1, D)   → CLS token
            key:   (B, N, D)   → Patch tokens
            value: (B, N, D)

        Returns:
            (B, 1, D) enhanced CLS token
        """
        attn_output, _ = self.attention(query, key, value)
        query = query + self.dropout(attn_output)
        query = self.norm(query)
        return query