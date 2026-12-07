"""
train_v4.py - training variants for the v4 base-detector screening (see .agents/tasks/real-run/plan_v4.md).

train_model_v4 is train.train_model plus flags:
  aug      on-GPU augmentation of each training batch (circular time shift, Gaussian noise, one-EEG-channel drop,
           ECG polarity flip)
  neg_ratio / epochs / patience  overrides of the TrainConfig values
  hardneg  from `start_epoch`, rescore the interictal pool every `refresh_every` epochs with the current model and
           draw `hard_share` of each epoch's negatives from the top `top_frac` scored windows
  cosine   cosine learning-rate decay over `epochs`
smooth_causal: causal mean of the last k rows (no look-ahead), applied per record to logits (N,2) or MC std (N,).
build_arrays_f16: main.build_arrays with float16 storage (halves RAM; windows are z-scored, converted to float32 per batch).

Usage: python code/train_v4.py --selftest
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from evaluate import auprc
from train import TrainConfig, _batches
from uncertainty_calibration import predict_logits

FS = 128


def build_arrays_f16(refs, dcfg, stride_s, cache_dir, max_neg: int, seed: int) -> dict:
    """Same selection as main.build_arrays (same rng stream), signals stored as float16."""
    import main as pipeline
    from data_loader import window_record
    from signal_quality import compute_window_sqi
    from train import normalise_windows
    n_pos, n_tot = pipeline._count_windows(refs, dcfg, stride_s)
    q = min(1.0, max_neg / max(n_tot - n_pos, 1))
    rng = np.random.default_rng(seed)
    parts = {k: [] for k in ("eeg", "ecg", "qe", "qc", "y")}
    for r in refs:
        w = window_record(r, dcfg["window_s"], stride_s, dcfg["min_overlap"])
        keep = (w.labels == 1) | (rng.random(len(w.labels)) < q)
        if not keep.any():
            continue
        qe, qc = compute_window_sqi(w.eeg[keep], w.ecg[keep], w.fs)
        parts["eeg"].append(normalise_windows(w.eeg[keep]).astype(np.float16))
        parts["ecg"].append(normalise_windows(w.ecg[keep]).astype(np.float16))
        parts["qe"].append(qe.astype(np.float32))
        parts["qc"].append(qc.astype(np.float32))
        parts["y"].append(w.labels[keep].astype(int))
    out = {k: np.concatenate(v) for k, v in parts.items()}
    out["_counts"] = {"n_pos_all": n_pos, "n_windows_all": n_tot, "neg_keep_prob": q,
                      "n_stacked": int(len(out["y"])), "n_pos_stacked": int(out["y"].sum()), "dtype": "float16"}
    return out


def smooth_causal(arr: np.ndarray, k: int) -> np.ndarray:
    """Mean of the last k rows (fewer at the start). arr (N,...) -> same shape, float64 -> input dtype."""
    a = np.asarray(arr)
    if k <= 1 or len(a) == 0:
        return a
    c = np.cumsum(a.astype(np.float64), axis=0)
    out = np.empty(a.shape, np.float64)
    n = len(a)
    for t in range(n):
        lo = t - k
        out[t] = (c[t] - (c[lo] if lo >= 0 else 0.0)) / (t - max(lo, -1))
    return out.astype(a.dtype if np.issubdtype(a.dtype, np.floating) else np.float64)


def smooth_causal_fast(arr: np.ndarray, k: int) -> np.ndarray:
    """Vectorised smooth_causal."""
    a = np.asarray(arr)
    if k <= 1 or len(a) == 0:
        return a
    c = np.cumsum(a.astype(np.float64), axis=0)
    n = len(a)
    prev = np.zeros_like(c)
    if n > k:
        prev[k:] = c[:-k]
    cnt = np.minimum(np.arange(1, n + 1), k).astype(np.float64).reshape((-1,) + (1,) * (a.ndim - 1))
    return ((c - prev) / cnt).astype(a.dtype if np.issubdtype(a.dtype, np.floating) else np.float64)


def _augment(eeg, ecg, a: dict, g: torch.Generator):
    B, _, L = eeg.shape
    dev = eeg.device
    shift = int(round(a["shift_s"] * FS))
    if shift > 0:
        s = torch.randint(-shift, shift + 1, (B,), device=dev, generator=g)
        idx = (torch.arange(L, device=dev)[None, :] - s[:, None]) % L
        eeg = torch.gather(eeg, 2, idx[:, None, :].expand(-1, eeg.shape[1], -1))
        ecg = torch.gather(ecg, 2, idx[:, None, :].expand(-1, ecg.shape[1], -1))
    if a["noise_sd"] > 0:
        eeg = eeg + a["noise_sd"] * torch.randn(eeg.shape, device=dev, generator=g)
        ecg = ecg + a["noise_sd"] * torch.randn(ecg.shape, device=dev, generator=g)
    if a["eeg_drop_p"] > 0:
        drop = torch.rand(B, device=dev, generator=g) < a["eeg_drop_p"]
        ch = torch.randint(0, eeg.shape[1], (B,), device=dev, generator=g)
        m = torch.ones(B, eeg.shape[1], 1, device=dev)
        m[drop, ch[drop]] = 0.0
        eeg = eeg * m
    if a["ecg_flip_p"] > 0:
        sign = torch.where(torch.rand(B, device=dev, generator=g) < a["ecg_flip_p"], -1.0, 1.0)
        ecg = ecg * sign[:, None, None]
    return eeg, ecg


def _score_pool(model, train: dict, idx: np.ndarray, device, bs: int = 512) -> np.ndarray:
    """Logit margin (ictal minus interictal) of train windows `idx`; eval mode, no MC dropout."""
    model.eval()
    if hasattr(model, "disable_mc_dropout"):
        model.disable_mc_dropout()
    out = np.empty(len(idx), np.float32)
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            t = lambda a: torch.as_tensor(a[b]).to(device).float()
            lg, _, _ = model(t(train["eeg"]), t(train["ecg"]), t(train["qe"]), t(train["qc"]))
            out[i:i + bs] = (lg[:, 1] - lg[:, 0]).cpu().numpy()
    return out


def train_model_v4(model: nn.Module, train: dict, val: dict, cfg: TrainConfig, v4cfg: dict, flags: dict,
                   device="cpu", ckpt_path: str | None = None, verbose: bool = True) -> dict:
    """
    flags: aug (bool), hardneg (bool), cosine (bool), neg_ratio (float|None), epochs (int|None), patience (int|None).
    Everything else as train.train_model (AdamW, class-weighted CE, grad clip, per-epoch atomic checkpoint and
    resume, best-validation-AUPRC weights restored).
    """
    epochs = int(flags.get("epochs") or cfg.epochs)
    patience = int(flags.get("patience") or cfg.patience)
    neg_ratio = float(flags.get("neg_ratio") or cfg.neg_ratio)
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
        except Exception as e:
            print(f"  corrupt training checkpoint ({type(e).__name__}); training from scratch", flush=True)
            start_ep = 0
    g = torch.Generator(device=device if str(device).startswith("cuda") else "cpu")
    hard = flags.get("hardneg") and len(neg) > 0
    hn = v4cfg["hardneg"]
    hard_scores, hard_epoch = None, -1
    for ep in range(start_ep, epochs):
        if bad >= patience:
            break
        seed_ep = int(torch.initial_seed() % 2**31) + ep
        np.random.seed(seed_ep)
        g.manual_seed(seed_ep)
        if flags.get("cosine"):
            for pg in opt.param_groups:
                pg["lr"] = 0.5 * cfg.lr * (1.0 + math.cos(math.pi * ep / epochs))
        t_ep = time.time()
        k = min(len(neg), int(max(neg_ratio * len(pos), cfg.batch_size)))
        use_hard = hard and ep >= hn["start_epoch"]
        if use_hard:
            if hard_scores is None or ep - hard_epoch >= hn["refresh_every"]:
                hard_scores = _score_pool(model, train, neg, device)
                hard_epoch = ep
                model.train()
            n_top = max(1, int(hn["top_frac"] * len(neg)))
            top = neg[np.argpartition(-hard_scores, n_top - 1)[:n_top]]
            k_hard = min(len(top), int(round(hn["hard_share"] * k)))
            h = np.random.choice(top, k_hard, replace=False)
            rest = np.setdiff1d(neg, h, assume_unique=True)
            r = np.random.choice(rest, k - k_hard, replace=False)
            negs = np.concatenate([h, r])
        else:
            negs = np.random.choice(neg, k, replace=False) if len(neg) else neg
        idx = np.random.permutation(np.concatenate([pos, negs]) if len(neg) else pos)
        model.train()
        tot, n = 0.0, 0
        for b in _batches(idx, cfg.batch_size):
            if len(b) < 2:
                continue
            t = lambda a: torch.as_tensor(a[b]).to(device).float()
            eeg, ecg = t(train["eeg"]), t(train["ecg"])
            if flags.get("aug"):
                eeg, ecg = _augment(eeg, ecg, v4cfg["aug"], g)
            logits, _, _ = model(eeg, ecg, t(train["qe"]), t(train["qc"]))
            loss = loss_fn(logits, torch.as_tensor(y[b], device=device).long())
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            tot += loss.item() * len(b)
            n += len(b)
        model.eval()
        lg = predict_logits(model, val["eeg"], val["ecg"], val["qe"], val["qc"], device=device)
        p = torch.softmax(torch.as_tensor(lg), -1)[:, 1].numpy()
        score = auprc(p, val["y"])
        if not np.isfinite(score):
            score = -float(tot / max(n, 1))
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
        if bad >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return {"history": hist, "best_val_auprc": float(best)}


def _selftest() -> int:
    import itertools
    import tempfile
    import main as pipeline
    rng = np.random.default_rng(0)
    L, N = 1280, 48

    def arrays(n, dtype):
        y = np.zeros(n, int)
        y[: n // 6] = 1
        eeg = rng.standard_normal((n, 2, L)).astype(dtype)
        ecg = rng.standard_normal((n, 1, L)).astype(dtype)
        eeg[y == 1] *= 2
        return {"eeg": eeg, "ecg": ecg, "qe": np.ones(n, np.float32), "qc": np.ones(n, np.float32), "y": y}

    v4cfg = {"aug": {"shift_s": 2.0, "noise_sd": 0.05, "eeg_drop_p": 0.1, "ecg_flip_p": 0.5},
             "hardneg": {"start_epoch": 1, "refresh_every": 1, "top_frac": 0.2, "hard_share": 0.5}}
    cfg = TrainConfig(epochs=2, batch_size=8, neg_ratio=2.0, patience=5)
    for aug, hardneg, cosine in itertools.product([False, True], repeat=3):
        torch.manual_seed(0)
        m = pipeline.build_model("ours")
        with tempfile.TemporaryDirectory() as td:
            ck = os.path.join(td, "c.pt")
            res = train_model_v4(m, arrays(N, np.float16), arrays(24, np.float32), cfg, v4cfg,
                                 {"aug": aug, "hardneg": hardneg, "cosine": cosine, "neg_ratio": 4.0}, "cpu", ck, verbose=False)
            assert len(res["history"]) == 2 and os.path.exists(ck), (aug, hardneg, cosine)
            res2 = train_model_v4(m, arrays(N, np.float16), arrays(24, np.float32), cfg, v4cfg,
                                  {"aug": aug, "hardneg": hardneg, "cosine": cosine, "neg_ratio": 4.0}, "cpu", ck, verbose=False)
            assert len(res2["history"]) == 2
    x = rng.standard_normal((50, 2))
    s = rng.standard_normal(50)
    assert np.array_equal(smooth_causal(x, 1), x) and np.array_equal(smooth_causal_fast(s, 1), s)
    for k in (3, 6):
        assert np.allclose(smooth_causal(x, k), smooth_causal_fast(x, k))
        a = smooth_causal_fast(s, k)
        s2 = s.copy()
        s2[30:] += 100
        b = smooth_causal_fast(s2, k)
        assert np.allclose(a[:30], b[:30]), "look-ahead"
        assert np.isclose(a[10], s[10 - k + 1:11].mean()) and np.isclose(a[0], s[0])
    print("train_v4 selftest OK")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    raise SystemExit(_selftest() if a.selftest else ap.error("use --selftest"))
