"""Multi-output peak picker: unmodified anchor + modified offset prediction.

Key insight: modifications create deterministic m/z and RT shifts.
  - m/z shift is predictable from chemical mass change
  - RT shift is more variable but follows patterns within a peptide

Architecture:
  Shared CNN encoder (2D CNN on heatmap)
  + Context encoder (modification type, offset features)
  -> Stage 1: Binary peak classifier
  -> Stage 2: RT offset regression (for modified peaks)

Training data:
  Each sample includes:
    - 2D heatmap (RT x m/z, 100x200) around the annotation
    - Context: mz_offset from unmodified baseline, rt_offset from baseline,
      mod_type indicator, is_baseline flag
"""

import torch
import torch.nn as nn


class PeakMultiOutput(nn.Module):
    """Multi-output peak picker using heatmap + modification context.

    Combines a shared 2D CNN encoder over the peak heatmap with a context
    encoder for modification features, then produces two outputs: a binary
    peak-existence logit and an RT offset regression for modified peaks.

    Args:
        num_mz_bins: Number of m/z bins in the input heatmap (default: 200).
        num_rt_bins: Number of RT bins in the input heatmap (default: 100).
        hidden_dim: Base channel width for the encoder layers; actual width
            used is ``max(16, hidden_dim)`` (default: 16).
        dropout: Dropout probability applied throughout the encoder,
            context encoder, fusion, and output heads (default: 0.3).

    Inputs (forward):
        x: Heatmap tensor of shape ``(batch, 1, rt_bins, mz_bins)``.
        ctx: Context tensor of shape ``(batch, 4)`` with columns
            ``[mz_offset_norm, rt_offset_norm, mod_type, is_baseline]``.

    Outputs (forward):
        A tuple ``(binary_logit, rt_offset)`` where ``binary_logit`` has
        shape ``(batch,)`` and ``rt_offset`` has shape ``(batch,)`` (RT
        offset in bins for modified peaks).
    """

    def __init__(
        self,
        num_mz_bins: int = 200,
        num_rt_bins: int = 100,
        hidden_dim: int = 16,
        dropout: float = 0.3,
    ):
        super().__init__()
        
        c = max(16, hidden_dim)
        
        # Shared 2D CNN encoder
        self.enc1 = nn.Sequential(
            nn.Conv2d(1, c, 3, padding=1),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
        )
        
        self.enc2 = nn.Sequential(
            nn.Conv2d(c, 2*c, 3, padding=1),
            nn.BatchNorm2d(2*c),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout),
        )
        
        self.enc3 = nn.Sequential(
            nn.Conv2d(2*c, 2*c, 3, padding=1),
            nn.BatchNorm2d(2*c),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout),
        )
        
        self.bottleneck = nn.Sequential(
            nn.Conv2d(2*c, 2*c, 3, padding=1),
            nn.BatchNorm2d(2*c),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout),
        )
        
        self.gap = nn.AdaptiveAvgPool2d(1)
        
        # Context encoder (4 features -> hidden_dim)
        self.ctx_encoder = nn.Sequential(
            nn.Linear(4, c),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(c, c),
            nn.ReLU(inplace=True),
        )
        
        # Fusion: CNN features (2c) + context (c) = 3c
        fusion_in = 3 * c
        self.fusion = nn.Sequential(
            nn.Flatten(),
            nn.Linear(fusion_in, max(32, c * 2)),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        
        # Stage 1: Binary classification head
        self.binary_head = nn.Sequential(
            nn.Linear(max(32, c * 2), max(16, c)),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(max(16, c), 1),
        )
        
        # Stage 2: RT offset regression head
        self.rt_head = nn.Sequential(
            nn.Linear(max(32, c * 2), max(16, c)),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(max(16, c), 1),
        )

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> tuple:
        """Run a forward pass through the model.

        Args:
            x: Heatmap tensor of shape ``(batch, 1, rt_bins, mz_bins)``.
            ctx: Context tensor of shape ``(batch, 4)`` containing
                ``[mz_offset_norm, rt_offset_norm, mod_type, is_baseline]``.

        Returns:
            A tuple ``(binary_logit, rt_offset)``:

            - **binary_logit** (*torch.Tensor*): Shape ``(batch,)``; raw
              logit for peak existence at the queried location.
            - **rt_offset** (*torch.Tensor*): Shape ``(batch,)``; predicted
              RT offset in bins (relevant for modified peaks).
        """
        # CNN encoder
        h = self.enc1(x)
        h = self.enc2(h)
        h = self.enc3(h)
        h = self.bottleneck(h)
        h = self.gap(h)  # (batch, 2c, 1, 1)
        cnn_features = h.squeeze(-1).squeeze(-1)  # (batch, 2c)
        
        # Context encoder
        ctx_features = self.ctx_encoder(ctx)
        
        # Concatenate
        combined = torch.cat([cnn_features, ctx_features], dim=-1)
        fused = self.fusion(combined)
        
        # Outputs
        binary_logit = self.binary_head(fused).squeeze(-1)
        rt_offset = self.rt_head(fused).squeeze(-1)
        
        return binary_logit, rt_offset


class IntensityClassifier(nn.Module):
    """Simplified binary peak classifier operating only on the heatmap.

    Shares the same CNN encoder family as :class:`PeakMultiOutput` but
    omits the context encoder and the RT-offset head, classifying whether
    a peak exists at the queried location from the heatmap alone.

    Args:
        num_mz_bins: Number of m/z bins in the input heatmap (default: 200).
        num_rt_bins: Number of RT bins in the input heatmap (default: 100).
        hidden_dim: Base channel width for the encoder layers; actual width
            used is ``max(8, hidden_dim)`` (default: 8).
        dropout: Dropout probability applied throughout the encoder and
            classifier (default: 0.3).

    Input (forward):
        x: Heatmap tensor of shape ``(batch, 1, rt_bins, mz_bins)``.

    Output (forward):
        A tensor of shape ``(batch,)`` with the raw binary classification
        logit for peak existence.
    """

    def __init__(
        self,
        num_mz_bins: int = 200,
        num_rt_bins: int = 100,
        hidden_dim: int = 8,
        dropout: float = 0.3,
    ):
        super().__init__()
        
        c = max(8, hidden_dim)
        
        self.enc1 = nn.Sequential(
            nn.Conv2d(1, c, 3, padding=1),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
        )
        
        self.enc2 = nn.Sequential(
            nn.Conv2d(c, 2*c, 3, padding=1),
            nn.BatchNorm2d(2*c),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout),
        )
        
        self.bottleneck = nn.Sequential(
            nn.Conv2d(2*c, 2*c, 3, padding=1),
            nn.BatchNorm2d(2*c),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout),
        )
        
        self.gap = nn.AdaptiveAvgPool2d(1)
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2*c, max(16, c)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(max(16, c), 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a forward pass through the classifier.

        Args:
            x: Heatmap tensor of shape ``(batch, 1, rt_bins, mz_bins)``.

        Returns:
            A tensor of shape ``(batch,)`` containing the raw binary
            classification logit for peak existence.
        """
        h = self.enc1(x)
        h = self.enc2(h)
        h = self.bottleneck(h)
        h = self.gap(h)
        return self.classifier(h).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    """Count the number of trainable parameters in a model.

    Args:
        model: A PyTorch module whose trainable parameters are counted.

    Returns:
        The total number of trainable (``requires_grad=True``) parameters
        in ``model``.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
