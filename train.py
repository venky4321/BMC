"""
train.py - supervised source-domain training for SeizureClassifier and the baselines.

Seizure windows are rare (<1 %), so each epoch uses every ictal window plus a random subset of
interictal windows (`neg_ratio` per positive) and a class-weighted cross-entropy. Model selection
uses validation window-level AUPRC. Per-window z-scoring (`normalise_windows`) is applied to the
raw signals before they enter any network; signal-quality indices are computed on RAW signals.
"""
from __future__ import annotations

import copy
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from evaluate import auprc
from uncertainty_calibration import predict_logits


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def normalise_windows(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Per-window, per-channel z-score. x: (N, C, L). Returns float32."""
    x = np.asarray(x, np.float32)
    mu = x.mean(-1, keepdims=True)
    sd = x.std(-1, keepdims=True)
    return (x - mu) / (sd + eps)


@dataclass
class TrainConfig:
    epochs: int = 20
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    neg_ratio: float = 5.0        # interictal windows sampled per ictal window each epoch
    pos_weight: float = 2.0       # extra CE weight on the ictal class
    patience: int = 5             # early stopping on validation AUPRC
    modality_dropout: float = 0.1
    pretrain_epochs: int = 5      # only used for the foundation-style baseline
    pretrain_mask_ratio: float = 0.5
    grad_clip: float = 5.0
    neg_pool_ratio: float = 10.0  # main.py: interictal windows held in RAM per ictal training window
    val_neg_cap: int = 20000      # main.py: max validation windows for early stopping


def _batches(idx: np.ndarray, bs: int):
    for i in range(0, len(idx), bs):
        yield idx[i:i + bs]


def pretrain_masked(model, eeg, ecg, cfg: TrainConfig, device="cpu") -> list[float]:
    """Self-supervised masked-patch pre-training (foundation-style baseline). Uses no labels."""
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    hist = []
    for _ in range(cfg.pretrain_epochs):
        perm = np.random.permutation(len(eeg))
        tot, n = 0.0, 0
        for b in _batches(perm, cfg.batch_size):
            e = torch.as_tensor(eeg[b], device=device)
            c = torch.as_tensor(ecg[b], device=device)
            loss = model.masked_patch_loss(e, c, cfg.pretrain_mask_ratio)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
            n += len(b)
        hist.append(tot / max(n, 1))
    return hist


def train_model(model: nn.Module, train: dict, val: dict, cfg: TrainConfig, device="cpu",
                verbose: bool = True, ckpt_path: str | None = None) -> dict:
    """
    train / val: dicts with arrays eeg (N,2,L), ecg (N,1,L), qe (N,), qc (N,), y (N,)
    (already normalised). Trains in place, restores the best-validation weights, returns history.
    If `ckpt_path` is given, the full training state is saved after every epoch (atomic write) and a
    re-launch resumes from the last finished epoch.
    """
    model.to(device)
    if hasattr(model, "fusion") and hasattr(model.fusion, "modality_dropout"):
        model.fusion.modality_dropout = cfg.modality_dropout
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor([1.0, cfg.pos_weight], device=device))
    y = train["y"].astype(int)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    best, best_state, bad, hist = -np.inf, copy.deepcopy(model.state_dict()), 0, []
    start_ep = 0
    if ckpt_path and os.path.exists(ckpt_path):
        try:
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            best, best_state, bad, hist, start_ep = ck["best"], ck["best_state"], ck["bad"], ck["hist"], ck["epoch"] + 1
            print(f"  resumed training from epoch {start_ep} ({ckpt_path})", flush=True)
        except Exception as e:   # corrupt checkpoint: start over
            print(f"  corrupt training checkpoint ({type(e).__name__}); training from scratch", flush=True)
            start_ep = 0
    for ep in range(start_ep, cfg.epochs):
        if bad >= cfg.patience:
            break
        np.random.seed(int(torch.initial_seed() % 2**31) + ep)   # epoch-specific sampling, same after a resume
        t_ep = time.time()
        model.train()
        k = min(len(neg), int(max(cfg.neg_ratio * len(pos), cfg.batch_size)))
        idx = np.concatenate([pos, np.random.choice(neg, k, replace=False)]) if len(neg) else pos
        idx = np.random.permutation(idx)
        tot, n = 0.0, 0
        for b in _batches(idx, cfg.batch_size):
            if len(b) < 2:
                continue  # BatchNorm needs > 1 sample
            t = lambda a: torch.as_tensor(a[b], device=device)
            logits, _, _ = model(t(train["eeg"]), t(train["ecg"]), t(train["qe"]), t(train["qc"]))
            loss = loss_fn(logits, t(y))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            tot += loss.item() * len(b)
            n += len(b)
        # validation (deterministic)
        model.eval()
        lg = predict_logits(model, val["eeg"], val["ecg"], val["qe"], val["qc"], device=device)
        p = torch.softmax(torch.as_tensor(lg), -1)[:, 1].numpy()
        score = auprc(p, val["y"])
        if not np.isfinite(score):
            score = -float(tot / max(n, 1))  # no positives in val: fall back to training loss
        hist.append({"epoch": ep, "train_loss": tot / max(n, 1), "val_auprc": score})
        if verbose:
            print(f"  epoch {ep:02d} loss {tot / max(n, 1):.4f} val-AUPRC {score:.4f} ({time.time() - t_ep:.0f}s)", flush=True)
        if score > best:
            best, best_state, bad = score, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if ckpt_path:
            tmp = ckpt_path + ".tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "best": best, "best_state": best_state,
                        "bad": bad, "hist": hist, "epoch": ep}, tmp)
            os.replace(tmp, ckpt_path)
        if bad >= cfg.patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return {"history": hist, "best_val_auprc": float(best)}
