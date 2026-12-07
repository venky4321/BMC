"""
signal_quality.py
=================
Per-window signal quality indices (SQI) in [0, 1].

  * EEG: Hjorth parameters (activity, mobility, complexity) plus amplitude and
    flat-line checks, per channel, averaged over channels.
  * ECG: R-peak detection and RR-interval regularity.

An SQI near 1 means "trust this modality"; the fusion module and the
test-time adaptation gate consume these values.  All functions are stateless
and use only the current window (causal).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _trapezoid(x: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    """Membership: 0 below a, ramps to 1 on [b, c], ramps to 0 at d."""
    x = np.asarray(x, dtype=float)
    up = np.clip((x - a) / max(b - a, 1e-9), 0, 1)
    down = np.clip((d - x) / max(d - c, 1e-9), 0, 1)
    return np.minimum(up, down)


# ---------------------------------------------------------------------------
# EEG SQI
# ---------------------------------------------------------------------------

def hjorth_parameters(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Hjorth activity, mobility, complexity along the last axis.

    activity   = var(x)
    mobility   = sqrt(var(x') / var(x))
    complexity = mobility(x') / mobility(x)
    Mobility is in units of radians/sample (mean frequency = mobility*fs/2pi).
    """
    dx = np.diff(x, axis=-1)
    ddx = np.diff(dx, axis=-1)
    var0 = np.var(x, axis=-1)
    var1 = np.var(dx, axis=-1)
    var2 = np.var(ddx, axis=-1)
    mob = np.sqrt(var1 / (var0 + 1e-12))
    mob_d = np.sqrt(var2 / (var1 + 1e-12))
    comp = mob_d / (mob + 1e-12)
    return var0, mob, comp


def eeg_sqi_components(window: np.ndarray, fs: float) -> dict[str, np.ndarray]:
    """
    Per-channel SQI components for one EEG window.

    Parameters
    ----------
    window : (C, L) array in microvolts.
    fs     : sampling rate in Hz.

    Returns dict of (C,) arrays: amp, freq, comp, flat, sqi (geometric mean).
    """
    x = np.asarray(window, dtype=float)
    act, mob, comp = hjorth_parameters(x)
    rms = np.sqrt(act + np.mean(x, axis=-1) ** 2)
    # amplitude plausibility on a log scale: flat (<0.5 uV) and saturated (>500 uV) are bad
    s_amp = _trapezoid(np.log10(rms + 1e-9), np.log10(0.5), np.log10(2.0), np.log10(150.0), np.log10(500.0))
    # Hjorth mobility -> mean frequency; scalp EEG sits roughly in 1-30 Hz, EMG/noise is higher
    mean_f = mob * fs / (2 * np.pi)
    s_freq = _trapezoid(mean_f, 0.5, 2.0, 20.0, 40.0)
    # Hjorth complexity: ~1 for a pure rhythm, rising with broadband noise
    s_comp = _trapezoid(comp, 0.5, 1.0, 5.0, 12.0)
    # flat-line fraction: share of identical consecutive samples
    flat_frac = np.mean(np.diff(x, axis=-1) == 0, axis=-1)
    s_flat = 1.0 - np.clip(flat_frac / 0.3, 0, 1)
    sqi = (s_amp * s_freq * s_comp * s_flat + 1e-12) ** 0.25
    sqi = np.where(s_amp * s_freq * s_comp * s_flat <= 0, 0.0, sqi)
    return {"amp": s_amp, "freq": s_freq, "comp": s_comp, "flat": s_flat, "sqi": sqi}


def eeg_sqi(window: np.ndarray, fs: float) -> float:
    """EEG SQI of one (C, L) window: mean of per-channel SQIs, in [0, 1]."""
    return float(np.mean(eeg_sqi_components(window, fs)["sqi"]))


def compute_eeg_sqi(batch: np.ndarray, fs: float) -> np.ndarray:
    """EEG SQI for a batch (N, C, L) -> (N,) float32.  Vectorised over N."""
    b = np.asarray(batch, dtype=float)
    n, c, l = b.shape
    comp = eeg_sqi_components(b.reshape(n * c, l), fs)["sqi"].reshape(n, c)
    return comp.mean(axis=1).astype(np.float32)


# ---------------------------------------------------------------------------
# ECG SQI
# ---------------------------------------------------------------------------

def detect_r_peaks(ecg: np.ndarray, fs: float) -> np.ndarray:
    """
    Simple R-peak detector for one 1-D ECG window.

    Band-pass 5-20 Hz, rectify, adaptive amplitude threshold, 0.25 s refractory
    distance.  Returns sample indices of R peaks (possibly empty).
    """
    x = np.asarray(ecg, dtype=float).ravel()
    if x.size < int(1.0 * fs) or not np.isfinite(x).all() or np.ptp(x) == 0:
        return np.array([], dtype=int)
    hi = min(20.0, 0.45 * fs)
    sos = butter(2, [5.0, hi], btype="bandpass", fs=fs, output="sos")
    try:
        y = np.abs(sosfiltfilt(sos, x))
    except ValueError:  # window too short for filtfilt padding
        return np.array([], dtype=int)
    thr = 0.4 * np.percentile(y, 99)
    if thr <= 0:
        return np.array([], dtype=int)
    peaks, _ = find_peaks(y, height=thr, distance=max(1, int(0.25 * fs)))
    return peaks


def ecg_sqi_components(window: np.ndarray, fs: float) -> dict[str, float]:
    """
    ECG SQI components for one 1-D window.

    valid : fraction of RR intervals in the physiological range 0.3-2.0 s
    reg   : RR regularity from successive-difference ratio (RMSSD / mean RR)
    amp   : R-peak amplitude consistency (1 - coefficient of variation)
    sqi   : geometric mean of the three (0 if fewer than 3 peaks)
    """
    x = np.asarray(window, dtype=float).ravel()
    peaks = detect_r_peaks(x, fs)
    if len(peaks) < 3:
        return {"valid": 0.0, "reg": 0.0, "amp": 0.0, "sqi": 0.0, "n_peaks": float(len(peaks))}
    rr = np.diff(peaks) / fs
    valid = float(np.mean((rr >= 0.3) & (rr <= 2.0)))
    ratio = float(np.sqrt(np.mean(np.diff(rr) ** 2)) / (np.mean(rr) + 1e-9)) if len(rr) > 1 else 0.0
    # Tachycardia keeps the ratio small; erratic false peaks push it above ~0.3
    reg = float(_trapezoid(ratio, -1.0, -0.5, 0.2, 0.6))
    amps = np.abs(x[peaks])
    cv = float(np.std(amps) / (np.mean(amps) + 1e-9))
    amp = float(np.clip(1.0 - cv / 0.8, 0, 1))
    prod = valid * reg * amp
    sqi = float(prod ** (1 / 3)) if prod > 0 else 0.0
    return {"valid": valid, "reg": reg, "amp": amp, "sqi": sqi, "n_peaks": float(len(peaks))}


def ecg_sqi(window: np.ndarray, fs: float) -> float:
    """ECG SQI of one window (1-D or (1, L)), in [0, 1]."""
    return float(ecg_sqi_components(window, fs)["sqi"])


def compute_ecg_sqi(batch: np.ndarray, fs: float) -> np.ndarray:
    """ECG SQI for a batch (N, L) or (N, 1, L) -> (N,) float32."""
    b = np.asarray(batch)
    if b.ndim == 3:
        b = b[:, 0, :]
    return np.array([ecg_sqi(w, fs) for w in b], dtype=np.float32)


def compute_window_sqi(eeg_batch: np.ndarray, ecg_batch: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Convenience: (eeg_sqi (N,), ecg_sqi (N,)) for aligned batches."""
    return compute_eeg_sqi(eeg_batch, fs), compute_ecg_sqi(ecg_batch, fs)
