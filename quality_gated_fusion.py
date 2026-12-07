"""
quality_gated_fusion.py
=======================
Brain–Heart Coupling as a Self-Supervisory Signal:
Quality-Gated Test-Time Adaptation for Low-False-Alarm Wearable Seizure Detection

This module implements the multi-modal feature extraction and quality-gated
fusion pipeline described in the paper.  Three building blocks are provided:

  EEGEncoder        – 1-D CNN + LSTM backbone for 2-channel behind-the-ear EEG
  ECGEncoder        – 1-D CNN backbone for single-lead ECG
  QualityGatedFusion – Signal-quality-conditioned attention fusion of the two
                       modality embeddings
  SeizureClassifier – Full model: encoders + fusion + MLP classification head
                      with Monte Carlo Dropout for uncertainty estimation

Requirements
------------
Python  >= 3.10
PyTorch >= 2.0
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _count_parameters(module: nn.Module, label: str = "") -> int:
    """Return total trainable parameter count and print a summary line."""
    n = sum(p.numel() for p in module.parameters() if p.requires_grad)
    tag = f"[{label}] " if label else ""
    print(f"{tag}Trainable parameters: {n:,}")
    return n


# ---------------------------------------------------------------------------
# EEGEncoder
# ---------------------------------------------------------------------------

class EEGEncoder(nn.Module):
    """
    1-D CNN + LSTM encoder for raw EEG windows.

    Architecture
    ------------
    Three convolutional blocks, each consisting of:
        Conv1d → BatchNorm1d → ReLU → MaxPool1d
    Followed by a single bidirectional LSTM layer whose final hidden state
    is projected to `eeg_embedding_dim`.

    Parameters
    ----------
    in_channels : int
        Number of EEG channels (default 2 for behind-the-ear montage).
    eeg_embedding_dim : int
        Dimensionality of the output embedding (default 128).
    lstm_hidden : int
        Hidden units per direction in the LSTM (default 128).
    dropout : float
        Dropout probability applied after each conv block and in the LSTM.

    Input
    -----
    x : Tensor of shape (batch, in_channels, time_samples)

    Output
    ------
    Tensor of shape (batch, eeg_embedding_dim)
    """

    def __init__(
        self,
        in_channels: int = 2,
        eeg_embedding_dim: int = 128,
        lstm_hidden: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        # --- Conv block 1: (B, 2, T) → (B, 32, T/2)
        self.conv_block1 = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(p=dropout),
        )

        # --- Conv block 2: (B, 32, T/2) → (B, 64, T/4)
        self.conv_block2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(p=dropout),
        )

        # --- Conv block 3: (B, 64, T/4) → (B, 128, T/8)
        self.conv_block3 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(p=dropout),
        )

        # --- Bidirectional LSTM
        # Input feature size equals the number of output channels from conv_block3.
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
            dropout=0.0,  # single-layer LSTM; dropout unused
        )

        # Project concatenated forward + backward final hidden states to embedding dim
        self.proj = nn.Linear(lstm_hidden * 2, eeg_embedding_dim)
        self.eeg_embedding_dim = eeg_embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor  (batch, in_channels, time_samples)

        Returns
        -------
        Tensor  (batch, eeg_embedding_dim)
        """
        # Convolutional feature extraction
        x = self.conv_block1(x)   # (B, 32,  T/2)
        x = self.conv_block2(x)   # (B, 64,  T/4)
        x = self.conv_block3(x)   # (B, 128, T/8)

        # Reshape for LSTM: (batch, seq_len, features)
        x = x.permute(0, 2, 1)    # (B, T/8, 128)

        # LSTM: use the final hidden state from both directions
        _, (h_n, _) = self.lstm(x)
        # h_n: (num_layers * num_directions, batch, hidden_size)
        # Concatenate the last forward and backward hidden states
        h_fwd = h_n[0]            # (B, lstm_hidden)
        h_bwd = h_n[1]            # (B, lstm_hidden)
        h_cat = torch.cat([h_fwd, h_bwd], dim=-1)  # (B, lstm_hidden * 2)

        embedding = self.proj(h_cat)  # (B, eeg_embedding_dim)
        return embedding


# ---------------------------------------------------------------------------
# ECGEncoder
# ---------------------------------------------------------------------------

class ECGEncoder(nn.Module):
    """
    1-D CNN encoder for raw ECG windows.

    Architecture
    ------------
    Three convolutional blocks, each consisting of:
        Conv1d → BatchNorm1d → ReLU → MaxPool1d
    Followed by adaptive average pooling to collapse the time dimension, then
    a linear projection to `ecg_embedding_dim`.

    Parameters
    ----------
    in_channels : int
        Number of ECG leads (default 1).
    ecg_embedding_dim : int
        Dimensionality of the output embedding (default 64).
    dropout : float
        Dropout probability applied after each conv block.

    Input
    -----
    x : Tensor of shape (batch, in_channels, time_samples)

    Output
    ------
    Tensor of shape (batch, ecg_embedding_dim)
    """

    def __init__(
        self,
        in_channels: int = 1,
        ecg_embedding_dim: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        # --- Conv block 1: (B, 1, T) → (B, 16, T/2)
        self.conv_block1 = nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(p=dropout),
        )

        # --- Conv block 2: (B, 16, T/2) → (B, 32, T/4)
        self.conv_block2 = nn.Sequential(
            nn.Conv1d(16, 32, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(p=dropout),
        )

        # --- Conv block 3: (B, 32, T/4) → (B, 64, T/8)
        self.conv_block3 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(p=dropout),
        )

        # Collapse variable-length time axis to a fixed-size vector
        self.adaptive_pool = nn.AdaptiveAvgPool1d(output_size=1)

        # Project pooled features to embedding dim
        self.proj = nn.Linear(64, ecg_embedding_dim)
        self.ecg_embedding_dim = ecg_embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor  (batch, in_channels, time_samples)

        Returns
        -------
        Tensor  (batch, ecg_embedding_dim)
        """
        x = self.conv_block1(x)        # (B, 16, T/2)
        x = self.conv_block2(x)        # (B, 32, T/4)
        x = self.conv_block3(x)        # (B, 64, T/8)
        x = self.adaptive_pool(x)      # (B, 64, 1)
        x = x.squeeze(-1)              # (B, 64)
        embedding = self.proj(x)       # (B, ecg_embedding_dim)
        return embedding


# ---------------------------------------------------------------------------
# FusionOutput – named return type for QualityGatedFusion
# ---------------------------------------------------------------------------

class FusionOutput(NamedTuple):
    """Container for the outputs of QualityGatedFusion."""

    fused: torch.Tensor
    """Shape (batch, fused_dim) – quality-weighted fused representation."""

    attention_weights: torch.Tensor
    """Shape (batch, 2) – weights on [EEG, ECG].  They sum to 1 - null_weight."""

    gate_masks: torch.Tensor
    """Shape (batch, 2) – 1 if the modality was used, 0 if gated out (SQI below
    threshold, or randomly dropped during training)."""

    null_weight: torch.Tensor
    """Shape (batch, 1) – weight on the learned 'no reliable modality' embedding.
    Close to 1 when both modalities are gated out."""


# ---------------------------------------------------------------------------
# QualityGatedFusion
# ---------------------------------------------------------------------------

class QualityGatedFusion(nn.Module):
    """
    Quality-conditioned gating for EEG/ECG fusion.

    Mechanism
    ---------
    1. Each modality embedding is projected to a shared `proj_dim` space.
    2. A per-modality attention logit is computed from [projection, SQI] and
       shifted by gamma * log(SQI + eps), so the logit falls as quality falls
       (soft, differentiable quality prior; gamma is learned, initialised to 1).
    3. Hard gate: when SQI < `sqi_threshold` the modality's logit is set to a
       large negative value, so its attention weight is exactly 0 and the
       remaining modality takes its weight.  (The previous version zeroed the
       features but left the weight unchanged, which shrank the fused vector.)
    4. A learned "null" embedding with a learned logit takes part in the softmax.
       If both modalities are gated out, all weight moves to the null embedding,
       so the output stays well defined and the classifier sees an explicit
       "no usable signal" state.
    5. Modality dropout (training only, probability `modality_dropout`): one
       modality is randomly gated out per sample, never both, so the network
       learns to work from either modality alone.

    Inputs
    ------
    eeg_feat : (B, eeg_dim)   ecg_feat : (B, ecg_dim)
    eeg_sqi, ecg_sqi : (B,) or (B, 1), values in [0, 1] (NaN is treated as 0)

    Output
    ------
    FusionOutput(fused, attention_weights, gate_masks, null_weight)
    """

    _NEG = -1e4  # logit for gated-out modalities (softmax weight underflows to 0)

    def __init__(
        self,
        eeg_dim: int = 128,
        ecg_dim: int = 64,
        proj_dim: int = 128,
        use_hard_gate: bool = True,
        sqi_threshold: float = 0.5,
        modality_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.proj_dim = proj_dim
        self.use_hard_gate = use_hard_gate
        self.sqi_threshold = sqi_threshold
        self.modality_dropout = modality_dropout

        self.eeg_proj = nn.Linear(eeg_dim, proj_dim)
        self.ecg_proj = nn.Linear(ecg_dim, proj_dim)

        # Attention networks: [projection, SQI] -> logit
        self.eeg_attn = nn.Sequential(nn.Linear(proj_dim + 1, 32), nn.ReLU(inplace=True), nn.Linear(32, 1))
        self.ecg_attn = nn.Sequential(nn.Linear(proj_dim + 1, 32), nn.ReLU(inplace=True), nn.Linear(32, 1))

        # Learned strength of the log-SQI prior and the null (no-signal) token
        self.log_sqi_gain = nn.Parameter(torch.ones(1))
        self.null_embed = nn.Parameter(torch.zeros(proj_dim))
        self.null_logit = nn.Parameter(torch.zeros(1))

        self.fused_dim = proj_dim

    def forward(
        self,
        eeg_feat: torch.Tensor,
        ecg_feat: torch.Tensor,
        eeg_sqi: torch.Tensor,
        ecg_sqi: torch.Tensor,
    ) -> FusionOutput:
        b = eeg_feat.size(0)
        eeg_sqi = torch.nan_to_num(eeg_sqi.reshape(b, 1).to(eeg_feat.dtype), nan=0.0).clamp(0.0, 1.0)
        ecg_sqi = torch.nan_to_num(ecg_sqi.reshape(b, 1).to(eeg_feat.dtype), nan=0.0).clamp(0.0, 1.0)

        eeg_p = self.eeg_proj(eeg_feat)   # (B, proj_dim)
        ecg_p = self.ecg_proj(ecg_feat)

        # Quality-conditioned logits: learned score + log-SQI prior
        eps = 1e-3
        eeg_logit = self.eeg_attn(torch.cat([eeg_p, eeg_sqi], -1)) + self.log_sqi_gain * torch.log(eeg_sqi + eps)
        ecg_logit = self.ecg_attn(torch.cat([ecg_p, ecg_sqi], -1)) + self.log_sqi_gain * torch.log(ecg_sqi + eps)

        # Gate masks: hard threshold on SQI, plus modality dropout while training
        eeg_gate = torch.ones_like(eeg_sqi)
        ecg_gate = torch.ones_like(ecg_sqi)
        if self.use_hard_gate:
            eeg_gate = (eeg_sqi >= self.sqi_threshold).to(eeg_feat.dtype)
            ecg_gate = (ecg_sqi >= self.sqi_threshold).to(eeg_feat.dtype)
        if self.training and self.modality_dropout > 0:
            drop = torch.rand(b, 1, device=eeg_feat.device) < self.modality_dropout
            which = torch.rand(b, 1, device=eeg_feat.device) < 0.5   # which modality to drop
            # Only drop when both are open, so a single open modality is never closed
            drop = drop & (eeg_gate > 0) & (ecg_gate > 0)
            eeg_gate = eeg_gate * (~(drop & which)).to(eeg_feat.dtype)
            ecg_gate = ecg_gate * (~(drop & ~which)).to(eeg_feat.dtype)

        eeg_logit = torch.where(eeg_gate > 0, eeg_logit, torch.full_like(eeg_logit, self._NEG))
        ecg_logit = torch.where(ecg_gate > 0, ecg_logit, torch.full_like(ecg_logit, self._NEG))

        # Softmax over [EEG, ECG, null]
        null_logit = self.null_logit.expand(b, 1)
        w = F.softmax(torch.cat([eeg_logit, ecg_logit, null_logit], dim=-1), dim=-1)  # (B, 3)
        w_eeg, w_ecg, w_null = w[:, 0:1], w[:, 1:2], w[:, 2:3]

        fused = w_eeg * eeg_p + w_ecg * ecg_p + w_null * self.null_embed

        return FusionOutput(
            fused=fused,
            attention_weights=torch.cat([w_eeg, w_ecg], dim=-1),
            gate_masks=torch.cat([eeg_gate, ecg_gate], dim=-1),
            null_weight=w_null,
        )


# ---------------------------------------------------------------------------
# SeizureClassifier
# ---------------------------------------------------------------------------

class SeizureClassifier(nn.Module):
    """
    End-to-end seizure detection model combining EEG/ECG encoders, quality-
    gated fusion, and an MLP classification head.

    Architecture
    ------------
    EEGEncoder  ──┐
                  ├─→ QualityGatedFusion ──→ MLP head ──→ logits (2)
    ECGEncoder  ──┘

    MLP head layers
    ~~~~~~~~~~~~~~~
    fused_dim (128) → Linear → 128 → Dropout(0.3) → ReLU
                             → Linear → 64  → Dropout(0.3) → ReLU
                             → Linear → 2

    Monte Carlo Dropout
    -------------------
    Two separate MC Dropout modules (`mc_drop1`, `mc_drop2`) are placed in the
    head.  `enable_mc_dropout()` forces them into training mode regardless of
    the model's overall mode, allowing stochastic forward passes for Bayesian
    uncertainty estimation during inference.

    Parameters
    ----------
    eeg_in_channels : int
        EEG input channels (default 2).
    ecg_in_channels : int
        ECG input channels (default 1).
    eeg_embedding_dim : int
        EEG encoder output dimensionality (default 128).
    ecg_embedding_dim : int
        ECG encoder output dimensionality (default 64).
    fusion_proj_dim : int
        Shared projection dimension inside QualityGatedFusion (default 128).
    sqi_threshold : float
        Hard-gate SQI threshold passed to QualityGatedFusion (default 0.5).
    use_hard_gate : bool
        Whether to enable the hard SQI gate (default True).
    mc_dropout_p : float
        Dropout probability for the MC Dropout layers in the head (default 0.3).
    encoder_dropout : float
        Dropout probability inside the encoders (default 0.2).
    lstm_hidden : int
        LSTM hidden size in EEGEncoder (default 128).

    forward() inputs
    ----------------
    eeg_signal : Tensor (batch, eeg_in_channels, time_samples)
    ecg_signal : Tensor (batch, ecg_in_channels, time_samples)
    eeg_sqi    : Tensor (batch,) or (batch, 1)
    ecg_sqi    : Tensor (batch,) or (batch, 1)

    forward() outputs
    -----------------
    logits           : Tensor (batch, 2)
    fused_features   : Tensor (batch, fusion_proj_dim)
    attention_weights: Tensor (batch, 2)
    """

    def __init__(
        self,
        eeg_in_channels: int = 2,
        ecg_in_channels: int = 1,
        eeg_embedding_dim: int = 128,
        ecg_embedding_dim: int = 64,
        fusion_proj_dim: int = 128,
        sqi_threshold: float = 0.5,
        use_hard_gate: bool = True,
        mc_dropout_p: float = 0.3,
        encoder_dropout: float = 0.2,
        lstm_hidden: int = 128,
    ) -> None:
        super().__init__()

        # --- Modality encoders
        self.eeg_encoder = EEGEncoder(
            in_channels=eeg_in_channels,
            eeg_embedding_dim=eeg_embedding_dim,
            lstm_hidden=lstm_hidden,
            dropout=encoder_dropout,
        )
        self.ecg_encoder = ECGEncoder(
            in_channels=ecg_in_channels,
            ecg_embedding_dim=ecg_embedding_dim,
            dropout=encoder_dropout,
        )

        # --- Quality-gated fusion
        self.fusion = QualityGatedFusion(
            eeg_dim=eeg_embedding_dim,
            ecg_dim=ecg_embedding_dim,
            proj_dim=fusion_proj_dim,
            use_hard_gate=use_hard_gate,
            sqi_threshold=sqi_threshold,
        )

        fused_dim = self.fusion.fused_dim  # == fusion_proj_dim

        # --- MLP classification head with MC Dropout
        self.head_fc1 = nn.Linear(fused_dim, 128)
        self.mc_drop1 = nn.Dropout(p=mc_dropout_p)
        self.head_relu1 = nn.ReLU(inplace=True)

        self.head_fc2 = nn.Linear(128, 64)
        self.mc_drop2 = nn.Dropout(p=mc_dropout_p)
        self.head_relu2 = nn.ReLU(inplace=True)

        self.head_fc3 = nn.Linear(64, 2)  # seizure / non-seizure

        # Track whether MC dropout is enabled during inference
        self._mc_dropout_enabled: bool = False

        # Print parameter counts
        print("=" * 55)
        print("SeizureClassifier – parameter summary")
        print("-" * 55)
        _count_parameters(self.eeg_encoder, "EEGEncoder")
        _count_parameters(self.ecg_encoder, "ECGEncoder")
        _count_parameters(self.fusion, "QualityGatedFusion")
        total = _count_parameters(self, "Total (SeizureClassifier)")
        print("=" * 55)

    # ------------------------------------------------------------------
    # MC Dropout controls
    # ------------------------------------------------------------------

    def enable_mc_dropout(self) -> None:
        """Force dropout layers in the head into training mode.

        Call this before running multiple stochastic forward passes to obtain
        a Monte Carlo estimate of predictive uncertainty.  The rest of the
        model (batch norm layers, encoders) keeps whatever mode is set by
        ``model.eval()`` or ``model.train()``.
        """
        self._mc_dropout_enabled = True
        self.mc_drop1.train()
        self.mc_drop2.train()

    def disable_mc_dropout(self) -> None:
        """Return dropout layers in the head to deterministic (eval) mode."""
        self._mc_dropout_enabled = False
        self.mc_drop1.eval()
        self.mc_drop2.eval()

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(
        self,
        eeg_signal: torch.Tensor,
        ecg_signal: torch.Tensor,
        eeg_sqi: torch.Tensor,
        ecg_sqi: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        eeg_signal : Tensor  (B, eeg_in_channels, T_eeg)
        ecg_signal : Tensor  (B, ecg_in_channels, T_ecg)
        eeg_sqi    : Tensor  (B,) or (B, 1)  –  EEG signal quality index ∈ [0, 1]
        ecg_sqi    : Tensor  (B,) or (B, 1)  –  ECG signal quality index ∈ [0, 1]

        Returns
        -------
        logits            : Tensor (B, 2)   – raw class logits
        fused_features    : Tensor (B, fusion_proj_dim) – fused embedding
        attention_weights : Tensor (B, 2)   – per-modality attention weights
        """
        # --- Encode each modality
        eeg_feat = self.eeg_encoder(eeg_signal)   # (B, eeg_embedding_dim)
        ecg_feat = self.ecg_encoder(ecg_signal)   # (B, ecg_embedding_dim)

        # --- Quality-gated fusion
        fusion_out: FusionOutput = self.fusion(eeg_feat, ecg_feat, eeg_sqi, ecg_sqi)
        fused = fusion_out.fused               # (B, fused_dim)
        attn_weights = fusion_out.attention_weights  # (B, 2)

        # --- MLP head
        x = self.head_fc1(fused)
        x = self.mc_drop1(x)
        x = self.head_relu1(x)

        x = self.head_fc2(x)
        x = self.mc_drop2(x)
        x = self.head_relu2(x)

        logits = self.head_fc3(x)   # (B, 2)

        return logits, fused, attn_weights


# ---------------------------------------------------------------------------
# Demo / smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import torch

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}\n")

    # Hyper-parameters matching the SeizeIT2 scenario:
    #   EEG: 2-channel, 256 Hz, 4 s window  → 1024 samples
    #   ECG: 1-channel, 256 Hz, 4 s window  → 1024 samples
    BATCH = 4
    EEG_CHANNELS = 2
    ECG_CHANNELS = 1
    T = 1024  # time samples (4 s at 256 Hz)

    # --- Instantiate the full model
    model = SeizureClassifier(
        eeg_in_channels=EEG_CHANNELS,
        ecg_in_channels=ECG_CHANNELS,
        eeg_embedding_dim=128,
        ecg_embedding_dim=64,
        fusion_proj_dim=128,
        sqi_threshold=0.5,
        use_hard_gate=True,
        mc_dropout_p=0.3,
        encoder_dropout=0.2,
        lstm_hidden=128,
    ).to(device)

    # --- Random input tensors
    eeg_data = torch.randn(BATCH, EEG_CHANNELS, T, device=device)
    ecg_data = torch.randn(BATCH, ECG_CHANNELS, T, device=device)
    # SQI scores: batch of scalars in [0, 1]
    # Simulate one low-quality EEG window (sqi < 0.5) to verify hard gate
    eeg_sqi = torch.tensor([0.9, 0.3, 0.8, 0.7], device=device)  # index 1 gated
    ecg_sqi = torch.tensor([0.85, 0.75, 0.2, 0.9], device=device)  # index 2 gated

    # --- Deterministic forward pass (eval mode)
    model.eval()
    with torch.no_grad():
        logits, fused_feats, attn_weights = model(eeg_data, ecg_data, eeg_sqi, ecg_sqi)

    print("\n--- Deterministic (eval) forward pass ---")
    print(f"logits.shape          : {logits.shape}")          # (4, 2)
    print(f"fused_feats.shape     : {fused_feats.shape}")     # (4, 128)
    print(f"attn_weights.shape    : {attn_weights.shape}")    # (4, 2)
    print(f"logits (sample)       :\n{logits}")
    print(f"attention weights     :\n{attn_weights}")

    # Verify hard-gate effect: batch index 1 has low EEG SQI, index 2 low ECG SQI
    # The gate_masks are accessible directly via the fusion module
    fusion_out = model.fusion(
        model.eeg_encoder(eeg_data),
        model.ecg_encoder(ecg_data),
        eeg_sqi,
        ecg_sqi,
    )
    print(f"\ngate_masks (1=open, 0=zeroed):\n{fusion_out.gate_masks}")
    # Expected: row 1 EEG gate = 0, row 2 ECG gate = 0

    # --- Monte Carlo Dropout for uncertainty estimation
    model.eval()
    model.enable_mc_dropout()

    N_MC = 20
    mc_logits = torch.stack(
        [
            model(eeg_data, ecg_data, eeg_sqi, ecg_sqi)[0]
            for _ in range(N_MC)
        ]
    )  # (N_MC, B, 2)

    mc_probs = F.softmax(mc_logits, dim=-1)                     # (N_MC, B, 2)
    mean_probs = mc_probs.mean(dim=0)                            # (B, 2)
    uncertainty = mc_probs.var(dim=0).sum(dim=-1)                # (B,) total variance

    print(f"\n--- Monte Carlo Dropout ({N_MC} samples) ---")
    print(f"Mean seizure probability : {mean_probs[:, 1].tolist()}")
    print(f"Predictive uncertainty   : {uncertainty.tolist()}")

    model.disable_mc_dropout()
    print("\nSmoke-test passed.")
