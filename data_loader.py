"""
data_loader.py
==============
SeizeIT2 loading, windowing, splitting, and a synthetic generator.

SeizeIT2 is public on OpenNeuro as ds005873 (https://openneuro.org/datasets/ds005873,
S3 `s3://openneuro.org/ds005873`).  BIDS layout, one session, many runs per subject:

    sub-XXX/ses-01/eeg/sub-XXX_ses-01_task-szMonitoring_run-NN_eeg.edf     (2 behind-the-ear EEG channels)
    sub-XXX/ses-01/eeg/sub-XXX_ses-01_task-szMonitoring_run-NN_events.tsv  (onset, duration, eventType, ...)
    sub-XXX/ses-01/ecg/sub-XXX_ses-01_task-szMonitoring_run-NN_ecg.edf     (single-lead ECG)
    (emg/mov are not used)   participants.tsv has only participant_id and sex.

The raw data are ~72 GB (EEG+ECG), so `data/download_stream.py` streams them: download one
run, preprocess (128 Hz, causal band-pass), write a compact float16 cache under
`data/processed/`, delete the raw EDFs.  Experiments read the cache via `load_cached_records`.

Official split: train sub-001..096, test sub-097..125 (`official_split_ids`).  No public
subject-to-centre table exists, so "centres" are proxy groups group1..group5 of
contiguous subject ids; the `loco` protocol is therefore leave-one-patient-group-out.

The synthetic generator produces records with ground-truth brain->heart
coupling (ictal EEG, then tachycardia after a patient-specific lag) plus
hard negatives (EEG artifacts with or without a simultaneous HR rise, ECG
dropouts), so the whole pipeline can be smoke-tested without the dataset.
It is for smoke tests only, never for reported results.
"""

from __future__ import annotations

import csv
import functools
import glob
import json
import os
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Iterator, Optional, Sequence

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

# Default processing parameters
TARGET_FS = 128          # Hz, common rate for EEG and ECG after resampling
WINDOW_S = 10.0          # window length in seconds
STRIDE_S = 5.0           # window hop in seconds


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class Record:
    """One continuous recording of one patient."""
    patient_id: str
    centre: str
    eeg: np.ndarray                      # (2, N) behind-the-ear EEG, microvolts
    ecg: np.ndarray                      # (N,) single-lead ECG
    fs: int
    seizures: list[tuple[float, float]]  # (onset_s, offset_s) in this record
    meta: dict = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return self.eeg.shape[1] / self.fs


@dataclass
class WindowedRecord:
    """Windowed view of a Record (all arrays share the first axis)."""
    patient_id: str
    centre: str
    eeg: np.ndarray        # (n, 2, L)
    ecg: np.ndarray        # (n, 1, L)
    labels: np.ndarray     # (n,) 1 if window is ictal
    starts: np.ndarray     # (n,) window start time in seconds
    seizure_id: np.ndarray  # (n,) index of overlapping seizure, -1 if none
    seizures: list[tuple[float, float]]
    fs: int
    window_s: float
    stride_s: float


# ---------------------------------------------------------------------------
# Preprocessing helpers
# ---------------------------------------------------------------------------

def _causal_bandpass(x: np.ndarray, fs: float, lo: float = 0.5, hi: float = 40.0) -> np.ndarray:
    """Causal 4th-order Butterworth band-pass (no look-ahead, as required for online use)."""
    hi = min(hi, 0.45 * fs)
    sos = butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sosfilt(sos, x, axis=-1)


def _resample(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    """Polyphase resampling along the last axis."""
    if int(round(fs_in)) == int(round(fs_out)):
        return x
    frac = Fraction(fs_out / fs_in).limit_denominator(1000)
    return resample_poly(x, frac.numerator, frac.denominator, axis=-1)


# ---------------------------------------------------------------------------
# SeizeIT2 (OpenNeuro ds005873) reading
# ---------------------------------------------------------------------------

OPENNEURO_ID = "ds005873"
OPENNEURO_URL = "https://openneuro.org/datasets/ds005873"
S3_BASE = "https://s3.amazonaws.com/openneuro.org/ds005873/"

# Events whose eventType is one of these are not seizures (reference repo rule).
NON_SEIZURE_EVENTS = {"bckg", "impd"}

# Chunk retention policy for the processed cache
CHUNK_S = 1800.0         # 30-minute chunks
SZ_PAD_S = 600.0         # keep 10 min before/after every seizure
MIN_SEGMENT_S = 60.0     # shorter trailing chunks are dropped
CACHE_VERSION = 1


def official_split_ids() -> dict:
    """
    Official SeizeIT2 split by subject id.

    Source: biomedepi/seizeit2 `net/datasets/SZ2_training.tsv` and `SZ2_test.tsv`
    (copies in data/meta/ref_SZ2_*.tsv): training = sub-001..sub-096 (96 subjects),
    test = sub-097..sub-125 (29 subjects).  The repository's "validation" file lists
    the same subjects as the test file, so it is NOT used for model selection;
    validation must be carved out of the training subjects by patient.
    """
    return {
        "train": [f"sub-{i:03d}" for i in range(1, 97)],
        "test": [f"sub-{i:03d}" for i in range(97, 126)],
        "source": "biomedepi/seizeit2 net/datasets/SZ2_*.tsv (train 001-096, test 097-125; "
                  "its validation file equals the test file)",
    }


def subject_number(pid: str) -> int:
    digits = "".join(ch for ch in pid if ch.isdigit())
    return int(digits) if digits else 0


def patient_group(pid: str, n_groups: int = 5, n_subjects: int = 125) -> str:
    """
    Proxy group `group1..group5` from contiguous subject-id blocks (001-025, ...).
    SeizeIT2 does not publish a subject-to-centre table, so these are NOT centres
    and the resulting protocol is leave-one-patient-group-out, not leave-one-centre-out.
    """
    size = n_subjects // n_groups
    return f"group{min((subject_number(pid) - 1) // size, n_groups - 1) + 1}"


def _float_or(x, default=0.0) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def read_events_tsv(path: str) -> dict:
    """
    Parse a SeizeIT2 BIDS events.tsv.

    Columns: onset duration eventType lateralization localization vigilance
    confidence channels dateTime recordingDuration.  Following the reference
    repository, every event whose eventType is not `bckg` and not `impd` is a seizure.
    Returns {"seizures": [{onset, offset, eventType, lateralization, localization,
    vigilance}], "impd": [(onset, offset)], "event_types": {type: count},
    "recording_duration": float or None}.
    """
    out = {"seizures": [], "impd": [], "event_types": {}, "recording_duration": None}
    if not os.path.exists(path):
        return out
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            etype = str(row.get("eventType", "")).strip().lower()
            out["event_types"][etype] = out["event_types"].get(etype, 0) + 1
            rd = _float_or(row.get("recordingDuration"), None)
            if rd:
                out["recording_duration"] = rd
            onset = _float_or(row.get("onset"))
            dur = _float_or(row.get("duration"))
            if etype == "impd":
                out["impd"].append((onset, onset + dur))
            elif etype and etype not in NON_SEIZURE_EVENTS:
                out["seizures"].append({
                    "onset": onset, "offset": onset + dur, "eventType": etype,
                    "lateralization": str(row.get("lateralization", "n/a")),
                    "localization": str(row.get("localization", "n/a")),
                    "vigilance": str(row.get("vigilance", "n/a")),
                })
    return out


def _edf_header_flavour(path: str) -> str:
    """'EDF+C', 'EDF+D' or '' from the reserved header field."""
    with open(path, "rb") as fh:
        head = fh.read(256)
    return head[192:236].decode("ascii", "ignore").strip()


def load_edf_run(eeg_path: str, ecg_path: str, fs: int = TARGET_FS) -> dict:
    """
    Read one EEG+ECG run, resample both to `fs` and apply the causal band-pass.

    EEG: both channels in file order (SeizeIT2: 'BTEleft SD', 'CROSStop SD').
    ECG: the single channel.  Returns dict(eeg (2,N) float32, ecg (N,) float32,
    info {...}).  EDF+D (discontinuous) files are refused instead of silently
    concatenating over gaps.
    """
    import pyedflib  # type: ignore

    flavour = {p: _edf_header_flavour(p) for p in (eeg_path, ecg_path)}
    if any(v.startswith("EDF+D") for v in flavour.values()):
        raise ValueError(f"discontinuous EDF+D not supported: {flavour}")
    sigs, fss, labels = [], [], []
    for p in (eeg_path, ecg_path):
        f = pyedflib.EdfReader(p)
        try:
            for i in range(f.signals_in_file):
                labels.append(f.getLabel(i))
                fss.append(float(f.getSampleFrequency(i)))
                sigs.append(f.readSignal(i))
        finally:
            f.close()
    n_eeg_ch = len(labels) - 1
    if n_eeg_ch != 2:
        raise ValueError(f"expected 2 EEG channels and 1 ECG channel, got {labels}")
    raw_n = [len(s) / f for s, f in zip(sigs, fss)]
    for s in sigs:
        if not np.all(np.isfinite(s)):
            s[~np.isfinite(s)] = 0.0
    eeg = np.stack([_resample(sigs[i], fss[i], fs) for i in range(2)])
    ecg = _resample(sigs[2], fss[2], fs)
    n = min(eeg.shape[1], ecg.shape[0])
    info = {"labels": labels, "fs_orig": fss, "duration_eeg_s": raw_n[0], "duration_ecg_s": raw_n[2],
            "length_mismatch_s": abs(raw_n[0] - raw_n[2]), "edf_flavour": list(flavour.values())}
    eeg = _causal_bandpass(eeg[:, :n], fs)
    ecg = _causal_bandpass(ecg[:n], fs, 0.5, 40.0)
    return {"eeg": eeg.astype(np.float32), "ecg": ecg.astype(np.float32), "info": info}


def _chunk_u(run_id: str, idx: int) -> float:
    """Deterministic U(0,1) draw per (run, chunk), seed 0."""
    import zlib
    return (zlib.crc32(f"0|{run_id}|{idx}".encode()) & 0xFFFFFFFF) / 2 ** 32


def plan_segments(duration_s: float, seizures: Sequence[tuple[float, float]], run_id: str,
                  bg_keep: float) -> list[dict]:
    """
    Chunk retention policy.  The run is cut into 30-min chunks.  Chunks that overlap
    any seizure padded by 10 min are kept; contiguous runs of them are merged into one
    segment (kind 'sz') so a seizure is never split.  Other chunks are kept when their
    deterministic draw u < bg_keep (kind 'bg', one segment per chunk, with u stored so
    a smaller `bg_keep` can be applied later).  Trailing pieces < 60 s are dropped.
    """
    n_chunks = int(np.ceil(duration_s / CHUNK_S))
    keep_sz = []
    for k in range(n_chunks):
        a, b = k * CHUNK_S, min((k + 1) * CHUNK_S, duration_s)
        keep_sz.append(any(a < off + SZ_PAD_S and b > on - SZ_PAD_S for on, off in seizures))
    segs: list[dict] = []
    k = 0
    while k < n_chunks:
        a = k * CHUNK_S
        if keep_sz[k]:
            j = k
            while j + 1 < n_chunks and keep_sz[j + 1]:
                j += 1
            segs.append({"start_s": a, "end_s": min((j + 1) * CHUNK_S, duration_s), "kind": "sz", "u": 0.0})
            k = j + 1
            continue
        u = _chunk_u(run_id, k)
        if u < bg_keep:
            segs.append({"start_s": a, "end_s": min((k + 1) * CHUNK_S, duration_s), "kind": "bg", "u": u})
        k += 1
    return [s for s in segs if s["end_s"] - s["start_s"] >= MIN_SEGMENT_S]


def n_windows(n_samples: int, fs: int = TARGET_FS, window_s: float = WINDOW_S, stride_s: float = STRIDE_S) -> int:
    L, hop = int(window_s * fs), int(stride_s * fs)
    return max(0, (n_samples - L) // hop + 1)


def write_cache_run(out_dir: str, run_id: str, run: dict, events: dict, bg_keep: float,
                    fs: int = TARGET_FS, extra: Optional[dict] = None) -> dict:
    """
    Write `<out_dir>/<run_id>.npz` (float16 eeg (2,M), ecg (M,), concatenated kept
    segments) and the JSON sidecar `<run_id>.json`.  The npz is written to a temp name
    and renamed; the sidecar is written last, so its presence marks a complete run.
    Returns the sidecar dict.
    """
    eeg, ecg = run["eeg"], run["ecg"]
    dur = eeg.shape[1] / fs
    szs = [(s["onset"], s["offset"]) for s in events["seizures"]]
    segs = plan_segments(dur, szs, run_id, bg_keep)
    eeg_parts, ecg_parts, off = [], [], 0
    for s in segs:
        a, b = int(round(s["start_s"] * fs)), int(round(s["end_s"] * fs))
        eeg_parts.append(eeg[:, a:b].astype(np.float16))
        ecg_parts.append(ecg[a:b].astype(np.float16))
        s["offset"], s["n"] = off, b - a
        off += b - a
        s["ictal_s"] = float(sum(max(0.0, min(s["end_s"], o) - max(s["start_s"], n_)) for n_, o in szs))
        s["n_windows"] = n_windows(b - a, fs)
    os.makedirs(out_dir, exist_ok=True)
    npz_path = os.path.join(out_dir, run_id + ".npz")
    tmp = npz_path + ".tmp.npz"
    np.savez(tmp, eeg=np.concatenate(eeg_parts, axis=1) if segs else np.zeros((2, 0), np.float16),
             ecg=np.concatenate(ecg_parts) if segs else np.zeros(0, np.float16))
    os.replace(tmp, npz_path)
    side = {
        "version": CACHE_VERSION, "run_id": run_id, "subject": run_id.split("_")[0], "fs": fs,
        "duration_s": dur, "bg_keep": bg_keep, "segments": segs,
        "seizures": events["seizures"], "impd": events["impd"], "event_types": events["event_types"],
        "recording_duration_events": events["recording_duration"],
        "retained_s": float(sum(s["end_s"] - s["start_s"] for s in segs)),
        "retained_ictal_s": float(sum(s["ictal_s"] for s in segs)),
        "n_windows": int(sum(s["n_windows"] for s in segs)),
        "info": run["info"], "npz_bytes": os.path.getsize(npz_path),
    }
    if extra:
        side.update(extra)
    jtmp = os.path.join(out_dir, run_id + ".json.tmp")
    with open(jtmp, "w", encoding="utf-8") as fh:
        json.dump(side, fh)
    os.replace(jtmp, os.path.join(out_dir, run_id + ".json"))
    return side


def load_cached_records(
    processed_root: str,
    subjects: Optional[Sequence[str]] = None,
    fs: int = TARGET_FS,
    bg_keep_override: Optional[float] = None,
    max_patients: Optional[int] = None,
) -> list[Record]:
    """
    Records from the processed cache, one Record per kept segment.  Seizure times are
    local to the segment (seizures are never split across segments).  `meta` holds
    subject, run, kind, retained hours, segment start (s, in the original run), and the
    seizure metadata.  `bg_keep_override` drops background segments with u >= value.
    """
    recs: list[Record] = []
    subs = sorted(d for d in os.listdir(processed_root)
                  if d.startswith("sub-") and os.path.isdir(os.path.join(processed_root, d)))
    if subjects is not None:
        subs = [s for s in subs if s in set(subjects)]
    if max_patients is not None:
        subs = subs[:max_patients]
    for sub in subs:
        d = os.path.join(processed_root, sub)
        for jp in sorted(glob.glob(os.path.join(d, "*.json"))):
            with open(jp, encoding="utf-8") as fh:
                side = json.load(fh)
            if "segments" not in side:
                continue
            with np.load(jp[:-5] + ".npz") as z:
                eeg_all, ecg_all = z["eeg"], z["ecg"]
            for s in side["segments"]:
                if s["kind"] == "bg" and bg_keep_override is not None and s["u"] >= bg_keep_override:
                    continue
                a, b = s["offset"], s["offset"] + s["n"]
                szs, md = [], []
                for e in side["seizures"]:
                    if e["offset"] > s["start_s"] and e["onset"] < s["end_s"]:
                        szs.append((e["onset"] - s["start_s"], e["offset"] - s["start_s"]))
                        md.append(e)
                recs.append(Record(
                    sub, patient_group(sub), eeg_all[:, a:b].astype(np.float32),
                    ecg_all[a:b].astype(np.float32), side["fs"], szs,
                    {"subject": sub, "run": side["run_id"], "kind": s["kind"], "start_s": s["start_s"],
                     "retained_h": (s["end_s"] - s["start_s"]) / 3600.0,
                     "nonictal_h": (s["end_s"] - s["start_s"] - s["ictal_s"]) / 3600.0,
                     "seizure_events": md, "path": jp[:-5] + ".npz"}))
    return recs


@functools.lru_cache(maxsize=3)
def _load_npz(path: str):
    with np.load(path) as z:
        return z["eeg"], z["ecg"]


class LazyRecord:
    """
    Record-like view of one cached segment.  The signals are read from the run's npz on
    access (small LRU cache of whole runs), so a list of LazyRecords holds only metadata and
    the full cohort never has to fit in RAM.  Same attributes as `Record`.
    """

    def __init__(self, patient_id: str, centre: str, fs: int, seizures, meta: dict, path: str, a: int, b: int):
        self.patient_id, self.centre, self.fs = patient_id, centre, fs
        self.seizures, self.meta = seizures, meta
        self._path, self._a, self._b = path, a, b

    @property
    def eeg(self) -> np.ndarray:
        return _load_npz(self._path)[0][:, self._a:self._b]   # float16 from cache; cast on use

    @property
    def ecg(self) -> np.ndarray:
        return _load_npz(self._path)[1][self._a:self._b]      # float16 from cache; cast on use

    @property
    def duration_s(self) -> float:
        return (self._b - self._a) / self.fs


def iter_cached_refs(
    processed_root: str,
    subjects: Optional[Sequence[str]] = None,
    bg_keep_override: Optional[float] = None,
    max_patients: Optional[int] = None,
) -> list[LazyRecord]:
    """
    Lazy version of `load_cached_records`: one `LazyRecord` per kept segment, in
    (subject, run, segment) order, reading only the JSON sidecars.  `bg_keep_override`
    drops background segments with stored draw u >= value (deterministic sub-selection).
    """
    refs: list[LazyRecord] = []
    subs = sorted(d for d in os.listdir(processed_root)
                  if d.startswith("sub-") and os.path.isdir(os.path.join(processed_root, d)))
    if subjects is not None:
        keep = set(subjects)
        subs = [s for s in subs if s in keep]
    if max_patients is not None:
        subs = subs[:max_patients]
    for sub in subs:
        d = os.path.join(processed_root, sub)
        for jp in sorted(glob.glob(os.path.join(d, "*.json"))):
            with open(jp, encoding="utf-8") as fh:
                side = json.load(fh)
            if "segments" not in side:
                continue
            for s in side["segments"]:
                if s["kind"] == "bg" and bg_keep_override is not None and s["u"] >= bg_keep_override:
                    continue
                szs, md = [], []
                for e in side["seizures"]:
                    if e["offset"] > s["start_s"] and e["onset"] < s["end_s"]:
                        szs.append((e["onset"] - s["start_s"], e["offset"] - s["start_s"]))
                        md.append(e)
                refs.append(LazyRecord(
                    sub, patient_group(sub), side["fs"], szs,
                    {"subject": sub, "run": side["run_id"], "kind": s["kind"], "start_s": s["start_s"],
                     "retained_h": (s["end_s"] - s["start_s"]) / 3600.0,
                     "nonictal_h": (s["end_s"] - s["start_s"] - s["ictal_s"]) / 3600.0,
                     "seizure_events": md, "path": jp[:-5] + ".npz"},
                    jp[:-5] + ".npz", s["offset"], s["offset"] + s["n"]))
    return refs


def load_seizeit2_records(
    root: str,
    patient_ids: Optional[Sequence[str]] = None,
    fs: int = TARGET_FS,
    max_patients: Optional[int] = None,
) -> list[Record]:
    """Load real SeizeIT2 data from the processed cache (`data/download_stream.py`)."""
    if not os.path.isdir(root):
        raise FileNotFoundError(
            f"{root} not found. Build the cache with `python data/download_stream.py` "
            f"(OpenNeuro {OPENNEURO_ID}); raw EDFs are not read directly.")
    return load_cached_records(root, patient_ids, fs, None, max_patients)


# ---------------------------------------------------------------------------
# Windowing
# ---------------------------------------------------------------------------

def window_record(
    rec: Record,
    window_s: float = WINDOW_S,
    stride_s: float = STRIDE_S,
    min_overlap: float = 0.5,
) -> WindowedRecord:
    """
    Cut a Record into sliding windows.  A window is ictal (label 1) when at least
    `min_overlap` of it lies inside an annotated seizure.
    """
    L = int(window_s * rec.fs)
    hop = int(stride_s * rec.fs)
    rec_eeg, rec_ecg = rec.eeg, rec.ecg          # read once (LazyRecord loads on access)
    n = max(0, (rec_eeg.shape[1] - L) // hop + 1)
    idx = np.arange(n) * hop
    if n:
        sw = np.lib.stride_tricks.sliding_window_view
        eeg = np.ascontiguousarray(sw(rec_eeg, L, axis=1)[:, ::hop][:, :n].transpose(1, 0, 2))
        ecg_1d = rec_ecg[0] if rec_ecg.ndim == 2 else rec_ecg
        ecg = np.ascontiguousarray(sw(ecg_1d, L)[::hop][:n][:, None, :])
    else:
        eeg, ecg = np.zeros((0, 2, L), np.float32), np.zeros((0, 1, L), np.float32)
    starts = idx / rec.fs
    labels = np.zeros(n, dtype=np.int64)
    sid = -np.ones(n, dtype=np.int64)
    for k, (on, off) in enumerate(rec.seizures):
        overlap = np.clip(np.minimum(starts + window_s, off) - np.maximum(starts, on), 0, None)
        hit = overlap >= min_overlap * window_s
        labels[hit] = 1
        sid[hit] = k
    # Keep float16 to halve peak RAM (normalise_windows / np.asarray handle the cast on use)
    return WindowedRecord(rec.patient_id, rec.centre, np.ascontiguousarray(eeg), np.ascontiguousarray(ecg),
                          labels, starts, sid, list(rec.seizures), rec.fs, window_s, stride_s)


class WindowDataset:
    """
    Minimal torch-compatible dataset over one or more WindowedRecords.
    Optional per-window arrays (e.g. SQI) can be attached via `extras`.
    Items: dict with eeg (2,L), ecg (1,L), label, patient (int), start (float), + extras.
    """

    def __init__(self, windowed: Sequence[WindowedRecord], extras: Optional[dict[str, np.ndarray]] = None):
        self.eeg = np.concatenate([w.eeg for w in windowed])
        self.ecg = np.concatenate([w.ecg for w in windowed])
        self.labels = np.concatenate([w.labels for w in windowed])
        self.starts = np.concatenate([w.starts for w in windowed])
        pids = sorted({w.patient_id for w in windowed})
        self.patient_ids = pids
        self.patient = np.concatenate([np.full(len(w.labels), pids.index(w.patient_id)) for w in windowed])
        self.extras = extras or {}

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> dict:
        import torch
        item = {
            "eeg": torch.from_numpy(self.eeg[i]),
            "ecg": torch.from_numpy(self.ecg[i]),
            "label": int(self.labels[i]),
            "patient": int(self.patient[i]),
            "start": float(self.starts[i]),
        }
        for k, v in self.extras.items():
            item[k] = torch.as_tensor(v[i])
        return item


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

def official_split(
    records: Sequence[Record],
    root: Optional[str] = None,
    test_frac: float = 0.2,
    val_frac: float = 0.1,
    seed: int = 0,
) -> dict[str, list[Record]]:
    """
    Official SeizeIT2 split (train sub-001..096, test sub-097..125, see
    `official_split_ids`).  Validation is returned empty: the dataset's own validation
    list equals the test list, so the caller holds out validation patients from the
    training subjects (`split_val` in main.py).  `root` is ignored (kept for
    compatibility).  If no record has a SeizeIT2 id (synthetic smoke data) a
    deterministic patient-level split is used and `official_split.source` says so.
    """
    ids = official_split_ids()
    split: dict[str, list[Record]] = {"train": [], "val": [], "test": []}
    known = set(ids["train"]) | set(ids["test"])
    if any(r.patient_id in known for r in records):
        for r in records:
            if r.patient_id in ids["train"]:
                split["train"].append(r)
            elif r.patient_id in ids["test"]:
                split["test"].append(r)
        official_split.source = ids["source"]  # type: ignore[attr-defined]
        return split
    pids = sorted({r.patient_id for r in records})
    rng = np.random.default_rng(seed)
    rng.shuffle(pids)
    n_test = max(1, int(round(test_frac * len(pids))))
    n_val = max(1, int(round(val_frac * len(pids)))) if len(pids) > 2 else 0
    assign = {p: "test" for p in pids[:n_test]}
    assign.update({p: "val" for p in pids[n_test:n_test + n_val]})
    for r in records:
        split[assign.get(r.patient_id, "train")].append(r)
    official_split.source = "synthetic-patient-level"  # type: ignore[attr-defined]
    return split


def leave_one_centre_out(records: Sequence[Record]) -> Iterator[tuple[str, list[Record], list[Record]]]:
    """
    Yield (held_out_group, train_records, test_records) for each group in `Record.centre`.
    For real SeizeIT2 data `centre` is the proxy `group1..group5` (contiguous subject-id
    blocks, see `patient_group`) because real centre labels are not public; this is
    leave-one-patient-group-out, not leave-one-centre-out.
    """
    for c in sorted({r.centre for r in records}):
        yield c, [r for r in records if r.centre != c], [r for r in records if r.centre == c]


# ---------------------------------------------------------------------------
# Synthetic generator (smoke tests / unit tests, NOT for reported results)
# ---------------------------------------------------------------------------

def _pink_noise(rng: np.random.Generator, shape: tuple[int, int], fs: int) -> np.ndarray:
    """1/f-shaped noise, unit RMS, via frequency-domain shaping."""
    n = shape[1]
    spec = np.fft.rfft(rng.standard_normal(shape), axis=-1)
    f = np.fft.rfftfreq(n, 1 / fs)
    f[0] = f[1] if len(f) > 1 else 1.0
    spec /= np.sqrt(f)
    x = np.fft.irfft(spec, n=n, axis=-1)
    return x / (x.std(axis=-1, keepdims=True) + 1e-9)


def _hr_profile(t: np.ndarray, base: float, onset: float, offset: float,
                lag: float, delta: float) -> np.ndarray:
    """Heart rate (bpm) over time: ramps up `lag` s after EEG onset, decays after offset."""
    hr = np.full_like(t, base, dtype=float)
    start = onset + lag
    rise = np.clip((t - start) / 10.0, 0, 1)            # 10 s ramp
    fall = np.clip(1 - (t - (offset + 20.0)) / 40.0, 0, 1)  # 40 s recovery
    hr += delta * rise * np.where(t > offset + 20.0, fall, 1.0)
    return hr


def generate_synthetic_record(
    patient_id: str = "syn-000",
    centre: str = "centre0",
    duration_s: float = 1800.0,
    fs: int = TARGET_FS,
    n_seizures: int = 2,
    lag_s: Optional[float] = None,
    n_artifacts: int = 6,
    seed: int = 0,
) -> Record:
    """
    Synthetic two-channel EEG + ECG with a coupled ictal pattern.

    Seizure: rhythmic 4-8 Hz EEG with raised amplitude, and ECG heart rate rising
    `lag_s` seconds after EEG onset (patient-specific, drawn from 2-15 s if None).
    Hard negatives: EEG artifact bursts (broadband EMG or rhythmic motion); half are
    accompanied by an HR rise with ~zero lag (exertion), half are not; plus ECG dropouts.
    """
    rng = np.random.default_rng(seed)
    n = int(duration_s * fs)
    t = np.arange(n) / fs
    lag = float(rng.uniform(2, 15)) if lag_s is None else lag_s
    base_hr = rng.uniform(60, 85)
    delta = rng.uniform(15, 35)

    # --- EEG background (microvolt scale)
    eeg = 20.0 * _pink_noise(rng, (2, n), fs)

    # --- Seizure intervals, well separated
    margin = 120.0
    slots = np.linspace(margin, duration_s - margin - 90, max(n_seizures, 1) + 1)[:-1] if n_seizures else []
    seizures: list[tuple[float, float]] = []
    for s in slots[:n_seizures]:
        on = float(s + rng.uniform(0, 30))
        seizures.append((on, on + float(rng.uniform(25, 60))))

    # --- Ictal EEG: chirped theta/alpha rhythm, correlated across channels
    for on, off in seizures:
        m = (t >= on) & (t < off)
        f0 = rng.uniform(4, 6)
        phase = 2 * np.pi * np.cumsum(f0 + 0.05 * (t[m] - on)) / fs
        env = np.minimum(1, (t[m] - on) / 3.0)  # 3 s build-up
        for c in range(2):
            eeg[c, m] += env * 45.0 * np.sin(phase + 0.2 * c)

    # --- HR profile: seizure-coupled rise + exertion rises tied to artifacts
    hr_t = _hr_profile(t, base_hr, 1e9, 1e9, 0, 0)  # flat baseline
    hr_t += 1.5 * np.sin(2 * np.pi * t / 25.0)       # respiratory-sinus arrhythmia-like drift
    for on, off in seizures:
        hr_t += _hr_profile(t, 0.0, on, off, lag, delta)

    # --- EEG artifacts (and optional simultaneous HR rise)
    eeg_art: list[tuple[float, float]] = []
    for k in range(n_artifacts):
        a = float(rng.uniform(margin / 2, duration_s - 60))
        b = a + float(rng.uniform(3, 20))
        if any(a < off + 10 and b > on - 10 for on, off in seizures):
            continue
        m = (t >= a) & (t < b)
        if k % 2 == 0:   # EMG burst, broadband
            eeg[:, m] += 60.0 * rng.standard_normal((2, int(m.sum())))
        else:            # rhythmic motion artifact in the theta band, no channel coherence
            for c in range(2):
                eeg[c, m] += 70.0 * np.sin(2 * np.pi * rng.uniform(3, 7) * t[m] + rng.uniform(0, 6))
        if k % 4 < 2:    # exertion: HR rises with ~0 lag
            hr_t += _hr_profile(t, 0.0, a, b, 0.0, rng.uniform(15, 30))
        eeg_art.append((a, b))

    # --- ECG from beat times integrated from instantaneous HR
    beats = []
    tb = 0.5
    while tb < duration_s - 0.5:
        beats.append(tb)
        hr = hr_t[min(int(tb * fs), n - 1)]
        tb += 60.0 / max(hr, 30.0) + rng.normal(0, 0.012)
    ecg = np.zeros(n)
    for tb in beats:
        i = int(tb * fs)
        for dt, amp, w in ((0.0, 1.0, 0.012), (-0.04, -0.12, 0.012), (0.04, -0.15, 0.012), (0.25, 0.25, 0.05)):
            lo, hi = max(0, i - int(0.4 * fs)), min(n, i + int(0.5 * fs))
            ecg[lo:hi] += amp * np.exp(-0.5 * ((t[lo:hi] - tb - dt) / w) ** 2)
    ecg += 0.15 * np.sin(2 * np.pi * 0.25 * t) + 0.02 * rng.standard_normal(n)

    # --- ECG dropouts / electrode-noise bursts
    ecg_art: list[tuple[float, float]] = []
    for _ in range(max(1, n_artifacts // 2)):
        a = float(rng.uniform(30, duration_s - 30))
        b = a + float(rng.uniform(3, 10))
        m = (t >= a) & (t < b)
        ecg[m] = 0.6 * rng.standard_normal(int(m.sum()))
        ecg_art.append((a, b))

    eeg = _causal_bandpass(eeg, fs)
    ecg = _causal_bandpass(ecg, fs)
    return Record(patient_id, centre, eeg.astype(np.float32), ecg.astype(np.float32), fs, seizures,
                  {"synthetic": True, "lag_s": lag, "eeg_artifacts": eeg_art, "ecg_artifacts": ecg_art})


def make_synthetic_cohort(
    n_patients: int = 6,
    n_centres: int = 3,
    duration_s: float = 1800.0,
    fs: int = TARGET_FS,
    seed: int = 0,
) -> list[Record]:
    """Cohort with round-robin centre assignment and one coupling lag per patient."""
    return [
        generate_synthetic_record(f"syn-{i:03d}", f"centre{i % n_centres}", duration_s, fs,
                                  n_seizures=2 + (i % 2), seed=seed * 1000 + i)
        for i in range(n_patients)
    ]
