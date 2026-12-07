"""
feature_extraction.py
=====================
Hand-crafted features for the two modalities.

  EEG : relative band powers, inter-channel phase-locking value (PLV),
        time-frequency descriptors (spectrogram rhythmicity, spectral entropy,
        spectral edge), line length.
  ECG : RR / HRV statistics and tachycardia descriptors (HR, HR slope,
        increase over a causal baseline).

Also provides the heart-rate trace and the EEG ictal-onset helpers used by the
coupling-consistency module (EEG onset -> ECG tachycardia lag).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt, spectrogram, welch

from signal_quality import detect_r_peaks

EEG_BANDS: dict[str, tuple[float, float]] = {
    "delta": (0.5, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0), "gamma": (30.0, 45.0),
}


# ---------------------------------------------------------------------------
# EEG features
# ---------------------------------------------------------------------------

def band_powers(window: np.ndarray, fs: float, bands: dict[str, tuple[float, float]] = EEG_BANDS,
                relative: bool = True) -> np.ndarray:
    """
    Welch band power per channel.

    window : (C, L).  Returns (C, n_bands); relative to 0.5-45 Hz total if `relative`.
    """
    x = np.atleast_2d(window)
    f, p = welch(x, fs=fs, nperseg=min(x.shape[-1], int(2 * fs)), axis=-1)
    total = p[:, (f >= 0.5) & (f <= 45.0)].sum(axis=-1, keepdims=True) + 1e-12
    out = np.stack([p[:, (f >= lo) & (f < hi)].sum(axis=-1) for lo, hi in bands.values()], axis=-1)
    return out / total if relative else out


def phase_locking_value(x: np.ndarray, y: np.ndarray, fs: float, band: tuple[float, float]) -> float:
    """
    PLV between two 1-D signals in a frequency band: |mean(exp(i(phi_x - phi_y)))| in [0, 1].
    Rhythmic ictal activity is typically more phase-locked across channels than noise.
    """
    hi = min(band[1], 0.45 * fs)
    sos = butter(3, [band[0], hi], btype="bandpass", fs=fs, output="sos")
    try:
        xf, yf = sosfiltfilt(sos, x), sosfiltfilt(sos, y)
    except ValueError:
        return 0.0
    dphi = np.angle(hilbert(xf)) - np.angle(hilbert(yf))
    return float(np.abs(np.mean(np.exp(1j * dphi))))


def time_frequency_features(window: np.ndarray, fs: float) -> np.ndarray:
    """
    Spectrogram-based descriptors per channel (C, 5):
      [spectral entropy, spectral edge 95% (Hz), theta-alpha rhythmicity
       (mean/std of 4-13 Hz power over time), log line length, peak-frequency stability].
    """
    x = np.atleast_2d(window)
    feats = []
    for ch in x:
        nper = min(len(ch), int(2 * fs))
        f, _, S = spectrogram(ch, fs=fs, nperseg=nper, noverlap=nper // 2)
        sel = (f >= 0.5) & (f <= 45.0)
        f, S = f[sel], S[sel]
        mean_ps = S.mean(axis=1) + 1e-12
        pn = mean_ps / mean_ps.sum()
        entropy = float(-(pn * np.log(pn)).sum() / np.log(len(pn)))
        edge = float(f[np.searchsorted(np.cumsum(pn), 0.95).clip(max=len(f) - 1)])
        ta = S[(f >= 4) & (f <= 13)].sum(axis=0)
        rhythm = float(ta.mean() / (ta.std() + 1e-9))
        ll = float(np.log1p(np.abs(np.diff(ch)).sum()))
        pk = f[np.argmax(S, axis=0)]
        stab = float(1.0 / (1.0 + pk.std()))
        feats.append([entropy, edge, rhythm, ll, stab])
    return np.array(feats)


def eeg_feature_names(n_channels: int = 2) -> list[str]:
    names = [f"ch{c}_{b}" for c in range(n_channels) for b in EEG_BANDS]
    names += [f"ch{c}_{n}" for c in range(n_channels)
              for n in ("spec_entropy", "spec_edge", "ta_rhythmicity", "line_length", "peak_freq_stability")]
    names += [f"plv_{b}" for b in ("delta", "theta", "alpha", "beta")]
    return names


def eeg_features(window: np.ndarray, fs: float) -> np.ndarray:
    """Feature vector for one (C, L) EEG window; order given by `eeg_feature_names`."""
    bp = band_powers(window, fs).ravel()
    tf = time_frequency_features(window, fs).ravel()
    if window.shape[0] >= 2:
        plv = [phase_locking_value(window[0], window[1], fs, EEG_BANDS[b])
               for b in ("delta", "theta", "alpha", "beta")]
    else:
        plv = [0.0] * 4
    return np.concatenate([bp, tf, plv]).astype(np.float32)


def extract_eeg_features(batch: np.ndarray, fs: float) -> np.ndarray:
    """(N, C, L) -> (N, n_features) float32."""
    return np.stack([eeg_features(w, fs) for w in batch]) if len(batch) else np.zeros((0, 0), np.float32)


# ---------------------------------------------------------------------------
# ECG / HRV / tachycardia features
# ---------------------------------------------------------------------------

ECG_FEATURE_NAMES = ["mean_hr", "sdnn", "rmssd", "pnn50", "hr_slope", "hr_range", "n_beats", "hr_delta"]


def rr_intervals(ecg: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (beat_times_s, rr_s) for one window, with physiologically implausible RRs removed."""
    peaks = detect_r_peaks(ecg, fs)
    if len(peaks) < 2:
        return peaks / fs, np.array([])
    t = peaks / fs
    rr = np.diff(t)
    keep = (rr >= 0.3) & (rr <= 2.0)
    return t[1:][keep], rr[keep]


def ecg_features(window: np.ndarray, fs: float, baseline_hr: float | None = None) -> np.ndarray:
    """
    HRV and tachycardia features of one ECG window (1-D or (1, L)); see ECG_FEATURE_NAMES.

    baseline_hr : causal per-patient resting HR (bpm); hr_delta = mean_hr - baseline_hr
                  (0 if baseline is None).  Use `causal_hr_baseline` to obtain it.
    Windows with fewer than 3 valid RR intervals return zeros.
    """
    w = np.asarray(window, dtype=float).ravel()
    t, rr = rr_intervals(w, fs)
    if len(rr) < 3:
        return np.zeros(len(ECG_FEATURE_NAMES), dtype=np.float32)
    hr = 60.0 / rr
    drr = np.diff(rr)
    slope = float(np.polyfit(t, hr, 1)[0])  # bpm per second
    mean_hr = float(hr.mean())
    delta = 0.0 if baseline_hr is None else mean_hr - baseline_hr
    return np.array([mean_hr, rr.std() * 1000, np.sqrt(np.mean(drr ** 2)) * 1000,
                     float(np.mean(np.abs(drr) > 0.05)), slope, float(hr.max() - hr.min()),
                     float(len(rr)), delta], dtype=np.float32)


def extract_ecg_features(batch: np.ndarray, fs: float, baseline_hr: np.ndarray | float | None = None) -> np.ndarray:
    """(N, L) or (N, 1, L) -> (N, len(ECG_FEATURE_NAMES)).  `baseline_hr` may be per-window (N,)."""
    b = np.asarray(batch)
    if b.ndim == 3:
        b = b[:, 0, :]
    base = np.broadcast_to(np.nan if baseline_hr is None else baseline_hr, (len(b),))
    return np.stack([ecg_features(w, fs, None if np.isnan(bl) else float(bl)) for w, bl in zip(b, base)]) \
        if len(b) else np.zeros((0, len(ECG_FEATURE_NAMES)), np.float32)


def causal_hr_baseline(mean_hr: np.ndarray, quality: np.ndarray | None = None,
                       span: int = 120, min_quality: float = 0.5) -> np.ndarray:
    """
    Causal running resting-HR baseline over a sequence of per-window mean HRs.

    Uses only past windows (no look-ahead): the lower-quartile HR of the last `span`
    valid windows (HR > 0 and quality >= min_quality).  Before any valid window
    exists, the baseline is NaN.
    """
    n = len(mean_hr)
    out = np.full(n, np.nan)
    ok = (mean_hr > 0) if quality is None else ((mean_hr > 0) & (quality >= min_quality))
    for i in range(n):
        past = mean_hr[max(0, i - span):i][ok[max(0, i - span):i]]
        if len(past):
            out[i] = np.percentile(past, 25)
    return out


def hr_trace(ecg: np.ndarray, fs: float, step_s: float = 1.0, smooth_s: float = 8.0) -> np.ndarray:
    """
    Causal heart-rate trace on a regular grid from a long 1-D ECG segment.

    Detects R peaks over the whole segment, then for each grid time T returns the
    mean HR of beats in (T - smooth_s, T].  NaN where fewer than 3 beats are available.
    """
    x = np.asarray(ecg, dtype=np.float32).ravel()   # float32: 1.76 MiB @ 128 Hz x 30 min, halves peak RAM
    t_peaks = detect_r_peaks(x, fs) / fs
    grid = np.arange(0, len(x) / fs, step_s, dtype=np.float32) + step_s
    out = np.full(len(grid), np.nan, dtype=np.float32)
    for i, g in enumerate(grid):
        tp = t_peaks[(t_peaks > g - smooth_s) & (t_peaks <= g)]
        if len(tp) >= 3:
            rr = np.diff(tp)
            rr = rr[(rr >= 0.3) & (rr <= 2.0)]
            if len(rr):
                out[i] = 60.0 / rr.mean()
    return out


def ictal_eeg_score(feats: np.ndarray, names: list[str] | None = None) -> np.ndarray:
    """
    Unsupervised EEG "ictal-likeness" score per window from features (N, F), used to time
    the EEG onset before any labels exist: mean of theta+alpha relative power, theta-alpha
    rhythmicity, and inter-channel theta PLV, each z-scored by median/MAD over the sequence.
    """
    names = names or eeg_feature_names(2)
    cols = [i for i, n in enumerate(names)
            if n.endswith(("_theta", "_alpha", "ta_rhythmicity")) or n == "plv_theta"]
    z = []
    for i in cols:
        v = feats[:, i]
        mad = np.median(np.abs(v - np.median(v))) * 1.4826 + 1e-9
        z.append((v - np.median(v)) / mad)
    return np.mean(z, axis=0) if z else np.zeros(len(feats))
