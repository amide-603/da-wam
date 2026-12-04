import torch
from torch import nn


class BatchFirstAttention(nn.MultiheadAttention):
    """Route batch-first inputs through autocast-aware sequence-first attention."""

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, **kwargs):
        # Older PyTorch versions can enter the fused evaluation path under
        # CPU autocast, which expects all inputs and weights to share a dtype.
        q = query.transpose(0, 1)
        k = q if key is query else key.transpose(0, 1)
        v = k if value is key else value.transpose(0, 1)
        output, weights = super().forward(q, k, v, **kwargs)
        return output.transpose(0, 1), weights
