"""
coupling_veto.py - coupling-consistency alarm veto (v3).

A seizure that is autonomically expressed shows a heart-rate (HR) rise after the EEG onset, within the patient's
EEG-to-ECG lag. After the detector has raised a candidate alarm at window k, the veto looks at the causal 1 Hz HR
trace for H seconds after the window start and asks whether an HR rise follows inside the lag window.

  z_k(tau)  = (HR(start_k + tau + hr_delay) - baseline_k) / sd_k        baseline = median, sd = MAD of the 120 s
                                                                         before start_k - guard (CouplingScorer.baseline)
  zmax_k    = max of z_k(tau) over tau in the lag window (clipped to [0, H - hr_delay])
  c_k       = 1[zmax_k >= z_thr]            (hard)   or   clip(zmax_k / z_thr, 0, 1)   (soft)
  g_k       = 1 if >= sqi_frac of the ECG-SQI windows in [start_k - back, start_k + H] are >= sqi_thr, and zmax_k is
              finite; else 0. Poor or missing ECG therefore never vetoes (fail-open).
  s'_k      = s_k - B * (1 - c_k) * g_k             (hard: B large)

The lag window is mu +- k*max(sigma, floor) of a per-patient lag prior (LagPrior), or the full [0, H - hr_delay].
The prior starts at the population prior and is updated online (conjugate update) from the patient's own confident,
consistent alarms. An update from alarm j is usable only for windows that start at or after start_j + H (the
look-ahead must have elapsed), so the whole procedure is causal. The alarm time of every windowed score is
shifted by H (window starts + H), so the latency cost is part of the evaluation.

No ground-truth labels are used here. Usage: python code/coupling_veto.py --selftest
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coupling_score import CouplingScorer, LagPrior


def _scorer(v: dict) -> CouplingScorer:
    return CouplingScorer(hr_delay_s=v["hr_delay_s"], min_sd_bpm=v["min_sd_bpm"], baseline_s=v["baseline_s"],
                          guard_s=v["guard_s"])


def hmax_profile(v: dict) -> int:
    """Number of lag samples stored per window: tau = 0 .. max(H) - hr_delay (1 Hz)."""
    return int(max(v["horizon_s"]) - v["hr_delay_s"]) + 1


def window_profile(hr: np.ndarray, starts: np.ndarray, v: dict) -> np.ndarray:
    """z-profile (N, T) float16 of the HR rise at lags tau = 0..T-1 after each window start; NaN if unavailable."""
    sc = _scorer(v)
    T = hmax_profile(v)
    n = len(starts)
    base = np.full(n, np.nan)
    sd = np.full(n, np.nan)
    for i in range(n):
        base[i], sd[i] = sc.baseline(hr, float(starts[i]))
    taus = np.arange(T, dtype=float)
    idx = np.floor(starts[:, None] + taus[None, :] + v["hr_delay_s"] + 1e-9).astype(np.int64) - 1
    ok = (idx >= 0) & (idx < len(hr))
    h = np.where(ok, np.asarray(hr, float)[np.clip(idx, 0, max(len(hr) - 1, 0))] if len(hr) else np.nan, np.nan)
    z = (h - base[:, None]) / sd[:, None]
    return z.astype(np.float16)


def ecg_quality_fraction(starts: np.ndarray, qc: np.ndarray, v: dict, horizon_s: float) -> np.ndarray:
    """Fraction of ECG-SQI windows with SQI >= sqi_thr among windows starting in [start - back, start + H]."""
    good = np.concatenate([[0], np.cumsum((np.nan_to_num(qc) >= v["sqi_thr"]).astype(np.int64))])
    lo = np.searchsorted(starts, starts - v["sqi_back_s"], side="left")
    hi = np.searchsorted(starts, starts + horizon_s, side="right")
    return (good[hi] - good[lo]) / np.maximum(hi - lo, 1)


def build_inputs_one(hr: np.ndarray, starts: np.ndarray, qc: np.ndarray, v: dict) -> dict:
    return {"z": window_profile(hr, starts, v), "starts": np.asarray(starts, float),
            "qc": np.asarray(qc, np.float32)}


def build_veto_inputs(refs, idxs, dcfg, cache_dir, v: dict) -> list[dict]:
    """Per record {pid, z, starts, qc, duration_s}; HR comes from the feature cache (no signal reload)."""
    import time
    import main as pipeline
    out, t0 = [], time.time()
    for i, (ref, ix) in enumerate(zip(refs, idxs)):
        hr = pipeline.segment_hr(ref, cache_dir, dcfg)
        d = build_inputs_one(hr, ix.starts, ix.qc, v)
        d.update(pid=ix.pid, duration_s=float(ix.duration_s))
        out.append(d)
        if (i + 1) % 250 == 0 or i + 1 == len(refs):
            print(f"  veto inputs {i + 1}/{len(refs)} ({time.time() - t0:.0f}s)", flush=True)
    return out


def _patient_groups(inputs: list[dict]) -> list[list[int]]:
    groups, cur = [], None
    for i, d in enumerate(inputs):
        if d["pid"] != cur:
            groups.append([])
            cur = d["pid"]
        groups[-1].append(i)
    return groups


def veto_scores(scores: list[np.ndarray], inputs: list[dict], params: dict, v: dict, prior0: LagPrior,
                sqi_gate: bool = True):
    """
    scores : per-record alarm scores s_k (list of arrays, same order as `inputs`).
    params : {mode: hard|soft, horizon_s, z_thr, lag_window: prior|full, soft_b}
    Returns (adjusted scores, shifted window starts, info) with info per record: c, g (arrays) and totals.
    """
    H = float(params["horizon_s"])
    zthr = float(params["z_thr"])
    hard = params["mode"] == "hard"
    B = float(v["hard_b"]) if hard else float(params["soft_b"])
    use_prior = params["lag_window"] == "prior"
    tmax = int(H - v["hr_delay_s"])            # largest lag index usable inside the horizon
    adj = [None] * len(scores)
    shifted = [None] * len(scores)
    info = [None] * len(scores)
    n_prior_updates = 0
    for grp in _patient_groups(inputs):
        # concatenate the patient's records on one time axis
        offs, off = [], 0.0
        for i in grp:
            offs.append(off)
            off += inputs[i]["duration_s"] + 1.0
        t = np.concatenate([inputs[i]["starts"] + o for i, o in zip(grp, offs)])
        s = np.concatenate([np.asarray(scores[i], float) for i in grp])
        z = np.concatenate([inputs[i]["z"][:, :tmax + 1] for i in grp]).astype(np.float32)
        q = np.concatenate([ecg_quality_fraction(inputs[i]["starts"], inputs[i]["qc"], v, H) for i in grp])
        taus = np.arange(z.shape[1], dtype=float)
        n = len(t)
        if use_prior:
            mu_k = np.full(n, prior0.mu)
            sg_k = np.full(n, prior0.sigma)
            # sequential pass over confident windows only; updates become usable H seconds later
            prior = prior0.copy()
            ev_t, ev_mu, ev_sg, last_upd = [], [], [], -np.inf
            for j in np.flatnonzero(s >= v["conf_score"]):
                # prior as known at time t[j]: only updates already effective (effective time <= t[j])
                k = int(np.searchsorted(ev_t, t[j], side="right"))
                cur_mu, cur_sg = (ev_mu[k - 1], ev_sg[k - 1]) if k else (prior0.mu, prior0.sigma)
                lo = max(cur_mu - v["prior_k"] * max(cur_sg, v["prior_sigma_floor_s"]), 0.0)
                hi = min(cur_mu + v["prior_k"] * max(cur_sg, v["prior_sigma_floor_s"]), float(tmax))
                m = (taus >= lo) & (taus <= hi)
                if not m.any() or t[j] - last_upd < v["update_gap_s"]:
                    continue
                zz = np.where(m, z[j], -np.inf)
                zz = np.where(np.isfinite(zz), zz, -np.inf)
                if zz.max() >= zthr:
                    lag = float(np.argmax(zz >= zthr))
                    prior.update(lag)
                    n_prior_updates += 1
                    last_upd = t[j]
                    ev_t.append(t[j] + H)
                    ev_mu.append(prior.mu)
                    ev_sg.append(prior.sigma)
            if ev_t:
                k = np.searchsorted(np.asarray(ev_t), t, side="right")
                mu_arr = np.concatenate([[prior0.mu], ev_mu])
                sg_arr = np.concatenate([[prior0.sigma], ev_sg])
                mu_k, sg_k = mu_arr[k], sg_arr[k]
            w = np.maximum(sg_k, v["prior_sigma_floor_s"])
            lo = np.maximum(mu_k - v["prior_k"] * w, 0.0)
            hi = np.minimum(mu_k + v["prior_k"] * w, float(tmax))
            mask = (taus[None, :] >= lo[:, None]) & (taus[None, :] <= hi[:, None])
        else:
            mask = np.ones((n, len(taus)), bool)
        zm = np.where(mask & np.isfinite(z), z, -np.inf).max(1)
        finite = np.isfinite(zm) & (zm > -np.inf)
        zm = np.where(finite, zm, np.nan)
        c = (zm >= zthr).astype(float) if hard else np.clip(np.nan_to_num(zm, nan=0.0) / zthr, 0.0, 1.0)
        g = (q >= v["sqi_frac"]) & finite if sqi_gate else finite
        pen = B * (1.0 - c) * g
        a = s - pen
        pos = 0
        for i in grp:
            m_ = len(inputs[i]["starts"])
            adj[i] = a[pos:pos + m_]
            shifted[i] = inputs[i]["starts"] + H
            info[i] = {"c": c[pos:pos + m_], "g": g[pos:pos + m_]}
            pos += m_
    return adj, shifted, {"records": info, "n_prior_updates": n_prior_updates}


# ---------------------------------------------------------------------------
# Self test (synthetic stream)
# ---------------------------------------------------------------------------

def _selftest() -> int:
    rng = np.random.default_rng(0)
    v = dict(hr_delay_s=4.0, min_sd_bpm=3.0, baseline_s=120.0, guard_s=10.0, horizon_s=[30, 60], sqi_thr=0.6,
             sqi_frac=0.8, sqi_back_s=120.0, conf_score=0.5, update_gap_s=60.0, hard_b=1000.0, prior_k=2.0,
             prior_sigma_floor_s=4.0)
    dur = 1500
    hr = 70 + rng.normal(0, 1.0, dur)
    hr[800:] += 0.0
    hr[600:700] += 25.0                              # tachycardia after the first alarm (window start 590)
    starts = np.arange(0, dur - 10, 10.0)
    qc = np.ones(len(starts), np.float32)
    s = np.zeros(len(starts))
    i_cons = int(np.searchsorted(starts, 590.0))     # candidate alarm followed by an HR rise
    i_flat = int(np.searchsorted(starts, 1100.0))    # candidate alarm with flat HR
    i_bad = int(np.searchsorted(starts, 1300.0))     # flat HR but ECG unusable
    for i in (i_cons, i_flat, i_bad):
        s[i] = 0.9
    qc[i_bad - 12:i_bad + 6] = 0.1
    inp = [{**build_inputs_one(hr, starts, qc, {**v, "horizon_s": [30, 60]}), "pid": "p", "duration_s": float(dur)}]
    prior = LagPrior(mu=8.0, sigma=8.0)
    base = dict(mode="hard", horizon_s=30, z_thr=2.5, lag_window="full", soft_b=0.3)
    adj, sh, _ = veto_scores([s], inp, base, v, prior)
    assert adj[0][i_cons] > 0.5, "consistent alarm must be kept"
    assert adj[0][i_flat] < 0.0, "flat-HR alarm must be suppressed"
    assert adj[0][i_bad] > 0.5, "low-quality ECG must not veto"
    assert np.allclose(sh[0], starts + 30), "alarm time shift equals H"
    adj2, _, _ = veto_scores([s], inp, {**base, "mode": "soft"}, v, prior)
    assert 0.0 < adj2[0][i_flat] < 0.9, adj2[0][i_flat]
    adjp, _, _ = veto_scores([s], inp, {**base, "lag_window": "prior"}, v, prior)
    assert adjp[0][i_flat] < 0.0 and adjp[0][i_cons] > 0.5
    # causality: HR after start + H must not change a window's score
    hr2 = hr.copy()
    hr2[int(starts[i_flat]) + 30 + 2:] += 60.0
    inp2 = [{**build_inputs_one(hr2, starts, qc, v), "pid": "p", "duration_s": float(dur)}]
    adj3, _, _ = veto_scores([s], inp2, base, v, prior)
    assert adj3[0][i_flat] == adj[0][i_flat], "veto must be causal within the look-ahead"
    # without the SQI gate the low-quality alarm is vetoed (ablation switch works)
    adj4, _, _ = veto_scores([s], inp, base, v, prior, sqi_gate=False)
    assert adj4[0][i_bad] < 0.0
    print("coupling_veto selftest OK")
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        raise SystemExit(_selftest())
    print(__doc__)
