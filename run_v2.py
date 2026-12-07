"""
run_v2.py - resumable driver for the v2 experiment (results/official_v2/).

Seed 0 runs every method in the config; seeds 1 and 2 run only ours, ours_no_tta, fixed_late_fusion.
Seeds 1 and 2 reuse the TTA parameters tuned on the seed-0 validation pass. Afterwards the share of seizures with
usable ictal-tachycardia coupling is computed (coupling_coverage.py). Optional: --loco adds the leave-one-proxy-group-out
validation (3 main methods, seed 0).

<out-root>/run_status.json is {"status": "RUNNING"} until every method metric file of every requested seed exists,
then {"status": "DONE"}. Re-running the same command skips finished seeds and resumes the others
(per-epoch training checkpoints, per-pass logits, per-method json).

Usage
  python code/run_v2.py                        # seeds 0,1,2
  python code/run_v2.py --seeds 0              # seed 0 only (inspect the numbers first)
  python code/run_v2.py --seeds 0,1,2 --loco   # plus proxy-group validation
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import yaml

import main as pipeline

MAIN_METHODS = ["ours", "ours_no_tta", "fixed_late_fusion"]


def _status(path: str, status: str, **extra) -> None:
    pipeline._json_dump(path, {"status": status, "updated": time.strftime("%Y-%m-%d %H:%M:%S"), **extra})


def _read_status(out: str):
    try:
        with open(os.path.join(out, "run_status.json"), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", default=os.path.join(ROOT, "results", "official_v2"))
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "experiment_config.yaml"))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--loco", action="store_true", help="optional proxy-group (leave-one-group-out) validation, seed 0")
    ap.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"])
    ap.add_argument("--processed-root", default=None)
    ap.add_argument("--subjects", default=None, help="smoke runs only")
    ap.add_argument("--epochs-override", type=int, default=None, help="smoke runs only")
    ap.add_argument("--tta-tune-max", type=int, default=None, help="smoke runs only")
    ap.add_argument("--mc-samples", type=int, default=None, help="smoke runs only")
    ap.add_argument("--bg-keep", type=float, default=None, help="smoke runs only: background keep fraction, train and test")
    args = ap.parse_args(argv)

    with open(args.config, encoding="utf-8") as f:
        all_methods = list(yaml.safe_load(f)["methods"])
    seeds = [int(s) for s in args.seeds.split(",") if s != ""]
    root_status = os.path.join(args.out_root, "run_status.json")
    os.makedirs(args.out_root, exist_ok=True)

    plan = {s: (all_methods if s == 0 else
                [m for m in MAIN_METHODS if m in all_methods]) for s in seeds}
    _status(root_status, "RUNNING", seeds=seeds, stage="starting")

    def common(extra):
        a = ["--config", args.config]
        for flag, val in (("--device", args.device), ("--processed-root", args.processed_root),
                          ("--subjects", args.subjects), ("--epochs-override", args.epochs_override),
                          ("--tta-tune-max", args.tta_tune_max), ("--mc-samples", args.mc_samples),
                          ("--bg-keep-train", args.bg_keep), ("--bg-keep-test", args.bg_keep)):
            if val is not None:
                a += [flag, str(val)]
        return a + extra

    tuning0 = os.path.join(args.out_root, "seed0", "partial_official_tta_tuning.json")
    for s in seeds:
        out = os.path.join(args.out_root, f"seed{s}")
        st = _read_status(out)
        if st and st.get("status") == "DONE" and st.get("methods") == plan[s]:
            print(f"seed {s}: already DONE, skipped", flush=True)
            continue
        _status(root_status, "RUNNING", seeds=seeds, stage=f"seed {s}")
        extra = ["--split", "official", "--seed", str(s), "--out", out, "--methods", ",".join(plan[s])]
        if s != 0 and os.path.exists(tuning0):
            extra += ["--tta-from", tuning0]
        rc = pipeline.main(common(extra))
        if rc:
            return rc

    if args.loco:
        out = os.path.join(args.out_root, "loco_seed0")
        st = _read_status(out)
        if not (st and st.get("status") == "DONE"):
            _status(root_status, "RUNNING", seeds=seeds, stage="loco")
            extra = ["--split", "loco", "--seed", "0", "--out", out, "--methods", ",".join(MAIN_METHODS)]
            if os.path.exists(tuning0):
                extra += ["--tta-from", tuning0]
            pipeline.main(common(extra))

    # share of seizures with usable ictal-tachycardia coupling (annotation-based; independent of the seeds)
    cov_out = args.out_root
    if not os.path.exists(os.path.join(cov_out, "coupling_coverage.json")):
        _status(root_status, "RUNNING", seeds=seeds, stage="coupling coverage")
        try:
            import coupling_coverage
            ca = ["--out", cov_out, "--config", args.config]
            if args.processed_root:
                ca += ["--processed-root", args.processed_root]
            if args.subjects:
                ca += ["--subjects", args.subjects]
            coupling_coverage.main(ca)
        except Exception as e:   # report, but the metric files are what define DONE
            print(f"coupling coverage failed: {type(e).__name__}: {e}", flush=True)

    missing = [os.path.join(f"seed{s}", f"partial_official_{m}.json") for s in seeds for m in plan[s]
               if not os.path.exists(os.path.join(args.out_root, f"seed{s}", f"partial_official_{m}.json"))]
    if args.loco:
        st = _read_status(os.path.join(args.out_root, "loco_seed0"))
        if not (st and st.get("status") == "DONE"):
            missing.append("loco_seed0 (not DONE)")
    _status(root_status, "DONE" if not missing else "RUNNING", seeds=seeds, missing=missing,
            coupling_coverage=os.path.exists(os.path.join(cov_out, "coupling_coverage.json")))
    print("run_v2 finished; status", "DONE" if not missing else f"RUNNING (missing {missing})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
