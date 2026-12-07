"""Throughput benchmark on real cached test records (random-init weights: speed only).
Writes results/benchmark.json. Usage: python code/benchmark.py [--minutes 10]"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import main as M
from coupling_score import CouplingScorer
from data_loader import iter_cached_refs
from quality_gated_fusion import SeizureClassifier
from tta_module import TTAConfig, TestTimeAdapter
from uncertainty_calibration import forward_with_mc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def rss_gb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e9
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=10.0)
    a = ap.parse_args()
    t_end = time.time() + a.minutes * 60
    cfg = M.load_config(os.path.join(ROOT, "configs", "experiment_config.yaml"), False)
    dcfg = cfg["data"]
    torch.manual_seed(0)
    refs = iter_cached_refs(os.path.join(ROOT, dcfg["processed_root"]),
                            ["sub-098", "sub-110", "sub-120"], 1.0)
    refs = [r for r in refs if r.duration_s >= 600][:6]
    model = SeizureClassifier().eval()
    res = {"device": "cpu", "torch_threads": torch.get_num_threads(), "n_records": len(refs), "per_stride": {}}
    tta_cfg = TTAConfig(**cfg["tta"])
    for stride in (5.0, 10.0):
        row = {"windows": 0, "t_window_norm": 0.0, "t_feat_idx": 0.0, "t_fwd_mc": {}, "t_tta": 0.0, "n_tta": 0}
        for n_mc in (5, 20):
            row["t_fwd_mc"][n_mc] = 0.0
        for r in refs:
            if time.time() > t_end:
                break
            t = time.time()
            p = M.prepare(r, dcfg, stride, None)   # features computed (no cache dir): cost of SQI/EEG score/HR
            row["t_feat_idx"] += time.time() - t
            sc = CouplingScorer(**cfg["coupling"]["scorer"])
            t = time.time()
            p.coupling = M.compute_coupling(p, sc, cfg["coupling"])
            row["t_feat_idx"] += time.time() - t
            t = time.time()
            eeg, ecg = M.norm_windows(r, dcfg, stride)
            row["t_window_norm"] += time.time() - t
            n = len(eeg)
            row["windows"] += n
            for n_mc in (5, 20):
                t = time.time()
                forward_with_mc(model, eeg, ecg, p.qe, p.qc, n_mc, device="cpu")
                row["t_fwd_mc"][n_mc] += time.time() - t
            ad = TestTimeAdapter(SeizureClassifier().eval(), tta_cfg, "cpu")
            t = time.time()
            ad.adapt_stream(eeg, ecg, p.qe, p.qc, p.coupling, y_diag=p.y)
            row["t_tta"] += time.time() - t
            row["n_tta"] += n
        w = max(row["windows"], 1)
        row["sec_per_1000_windows"] = {
            "window_norm": 1000 * row["t_window_norm"] / w,
            "features_sqi_score_hr_coupling": 1000 * row["t_feat_idx"] / w,
            "forward_mc5": 1000 * row["t_fwd_mc"][5] / w,
            "forward_mc20": 1000 * row["t_fwd_mc"][20] / w,
            "tta": 1000 * row["t_tta"] / max(row["n_tta"], 1)}
        row["t_fwd_mc"] = {str(k): v for k, v in row["t_fwd_mc"].items()}
        res["per_stride"][str(stride)] = row
        res["rss_gb"] = rss_gb()
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "benchmark.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v["sec_per_1000_windows"] for k, v in res["per_stride"].items()}, indent=1))


if __name__ == "__main__":
    main()
