"""Equivalent shared-content attention with a load-time merged context query."""

import torch
from torch import nn


class SharedAttention(nn.Module):
    """One frozen query for mean-logit attention over projected history.

    Input projections have shape [B, H, R]. The query is built from the
    selected checkpoint once; rebuilding is required after changing it.
    """

    def __init__(self, context_codes):
        super().__init__()
        codes = context_codes.detach().to(device="cpu", dtype=torch.float32)
        self.register_buffer("shared_code", codes.mean(0).to(context_codes.device))

    def forward(self, projected_history):
        """Return [B, H] logits without constructing [B, K, H]."""
        return projected_history @ self.shared_code


def reference_shared_logits(context_codes, projected_history):
    """Original mean of all K independently computed history logits."""
    return (context_codes @ projected_history.transpose(-1, -2)).mean(-2)
