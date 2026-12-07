"""
baselines.py
============
Comparison models. Both expose the same call as SeizureClassifier,
``model(eeg, ecg, eeg_sqi, ecg_sqi) -> (logits(B,2), features, weights(B,2))``, and the same
``enable_mc_dropout()`` / ``disable_mc_dropout()``, so the training, calibration and alarm code
runs on them unchanged. Neither uses SQI, coupling, or test-time adaptation.

1. ``FixedLateFusion``: an EEG-only branch and an ECG-only branch, each with its own classifier
   head, combined by averaging logits with FIXED weights (default 0.5/0.5). No quality gating.
2. ``FoundationStyleModel``: a patch-tokenised Transformer over all channels (EEG1, EEG2, ECG)
   in the style of biosignal foundation models (BIOT/LaBraM-like). It supports masked-patch
   self-supervised pre-training on unlabelled windows (``masked_patch_loss``) and linear-probe
   or full fine-tuning. No public pre-trained weights are loaded: pre-train it on the training
   split (or load your own weights via ``load_state_dict``) and say so in the paper.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from quality_gated_fusion import ECGEncoder, EEGEncoder


class _MCDropoutMixin:
    """Same MC-dropout switch as SeizureClassifier: dropout modules named *drop* in the head."""

    def _drops(self):
        return [m for n, m in self.named_modules() if isinstance(m, nn.Dropout) and n.startswith("head")]

    def enable_mc_dropout(self) -> None:
        for m in self._drops():
            m.train()

    def disable_mc_dropout(self) -> None:
        for m in self._drops():
            m.eval()


# ---------------------------------------------------------------------------
# 1. Fixed late fusion
# ---------------------------------------------------------------------------

class FixedLateFusion(_MCDropoutMixin, nn.Module):
    """Two unimodal classifiers; logits are combined with fixed weights (not learned, not SQI-based)."""

    def __init__(self, eeg_in_channels: int = 2, ecg_in_channels: int = 1,
                 eeg_embedding_dim: int = 128, ecg_embedding_dim: int = 64,
                 w_eeg: float = 0.5, mc_dropout_p: float = 0.3, encoder_dropout: float = 0.2,
                 lstm_hidden: int = 128):
        super().__init__()
        self.eeg_encoder = EEGEncoder(in_channels=eeg_in_channels, eeg_embedding_dim=eeg_embedding_dim,
                                      lstm_hidden=lstm_hidden, dropout=encoder_dropout)
        self.ecg_encoder = ECGEncoder(in_channels=ecg_in_channels, ecg_embedding_dim=ecg_embedding_dim,
                                      dropout=encoder_dropout)
        self.head_eeg = nn.Sequential(nn.Linear(eeg_embedding_dim, 64), nn.ReLU(), nn.Dropout(mc_dropout_p),
                                      nn.Linear(64, 2))
        self.head_ecg = nn.Sequential(nn.Linear(ecg_embedding_dim, 64), nn.ReLU(), nn.Dropout(mc_dropout_p),
                                      nn.Linear(64, 2))
        self.register_buffer("w", torch.tensor([w_eeg, 1.0 - w_eeg]))  # fixed, not a parameter

    def forward(self, eeg_signal, ecg_signal, eeg_sqi=None, ecg_sqi=None):
        fe, fc = self.eeg_encoder(eeg_signal), self.ecg_encoder(ecg_signal)
        logits = self.w[0] * self.head_eeg(fe) + self.w[1] * self.head_ecg(fc)
        weights = self.w.unsqueeze(0).expand(logits.shape[0], 2)
        return logits, torch.cat([fe, fc], -1), weights  # SQI arguments are accepted and ignored


# ---------------------------------------------------------------------------
# 2. Foundation-model-style Transformer
# ---------------------------------------------------------------------------

def _sinusoid(n: int, d: int) -> torch.Tensor:
    pos = torch.arange(n).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
    pe = torch.zeros(n, d)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class FoundationStyleModel(_MCDropoutMixin, nn.Module):
    """
    Channel-agnostic patch Transformer. Input channels = cat(EEG, ECG) -> (B, C, L). Each channel is
    cut into non-overlapping patches of `patch_len` samples, linearly embedded, given a learned
    channel embedding plus a sinusoidal time embedding, and encoded by a Transformer. Pooled output
    feeds a small classifier head.
    """

    def __init__(self, n_channels: int = 3, patch_len: int = 64, d_model: int = 128, depth: int = 4,
                 n_heads: int = 4, ff_mult: int = 4, dropout: float = 0.1, mc_dropout_p: float = 0.3,
                 max_patches: int = 64):
        super().__init__()
        self.patch_len, self.d_model, self.n_channels = patch_len, d_model, n_channels
        self.embed = nn.Linear(patch_len, d_model)
        self.chan_emb = nn.Embedding(n_channels, d_model)
        self.register_buffer("time_emb", _sinusoid(max_patches, d_model), persistent=False)
        self.mask_token = nn.Parameter(torch.zeros(d_model))
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_model * ff_mult, dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(d_model)
        self.recon = nn.Linear(d_model, patch_len)  # pre-training decoder
        self.head_fc1 = nn.Linear(d_model, 64)
        self.head_drop = nn.Dropout(mc_dropout_p)
        self.head_fc2 = nn.Linear(64, 2)

    def _patches(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, L) -> (B, C, P, patch_len); per-channel z-scoring makes amplitudes comparable."""
        B, C, L = x.shape
        P = L // self.patch_len
        x = x[..., : P * self.patch_len]
        x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-6)
        return x.reshape(B, C, P, self.patch_len)

    def _tokens(self, patches: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        B, C, P, _ = patches.shape
        tok = self.embed(patches)                                   # (B,C,P,D)
        if mask is not None:                                        # mask (B,C,P) True = hidden
            tok = torch.where(mask.unsqueeze(-1), self.mask_token.expand_as(tok), tok)
        tok = tok + self.chan_emb(torch.arange(C, device=tok.device)).view(1, C, 1, -1) \
                  + self.time_emb[:P].view(1, 1, P, -1)
        return tok.reshape(B, C * P, self.d_model)

    def encode(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Token features (B, C*P, D)."""
        return self.norm(self.encoder(self._tokens(self._patches(x), mask)))

    def forward(self, eeg_signal, ecg_signal, eeg_sqi=None, ecg_sqi=None):
        feats = self.encode(torch.cat([eeg_signal, ecg_signal], dim=1)).mean(1)
        h = self.head_drop(F.relu(self.head_fc1(feats)))
        logits = self.head_fc2(h)
        weights = torch.full((logits.shape[0], 2), 0.5, device=logits.device)  # no modality weighting
        return logits, feats, weights

    def masked_patch_loss(self, eeg_signal, ecg_signal, mask_ratio: float = 0.5) -> torch.Tensor:
        """Self-supervised loss: reconstruct randomly masked patches (MSE on z-scored patches). No labels."""
        x = torch.cat([eeg_signal, ecg_signal], dim=1)
        patches = self._patches(x)
        mask = torch.rand(patches.shape[:3], device=x.device) < mask_ratio
        if not mask.any():
            mask[..., 0] = True
        tok = self.norm(self.encoder(self._tokens(patches, mask)))
        B, C, P, _ = patches.shape
        pred = self.recon(tok).reshape(B, C, P, self.patch_len)
        return F.mse_loss(pred[mask], patches[mask])

    def freeze_encoder(self, freeze: bool = True) -> None:
        """Linear-probe mode: only the classifier head is trained."""
        for m in (self.embed, self.chan_emb, self.encoder, self.norm):
            for p in m.parameters():
                p.requires_grad_(not freeze)
        self.mask_token.requires_grad_(not freeze)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(0)
    eeg, ecg = torch.randn(4, 2, 1280), torch.randn(4, 1, 1280)
    q = torch.ones(4)
    for m in (FixedLateFusion(), FoundationStyleModel()):
        m.eval()
        lg, f, w = m(eeg, ecg, q, q)
        print(type(m).__name__, tuple(lg.shape), tuple(f.shape), tuple(w.shape))
    fm = FoundationStyleModel()
    print("masked loss", float(fm.masked_patch_loss(eeg, ecg)))
