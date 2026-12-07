"""
run_v4.py - resumable driver for the v4 experiment (results/official_v4/): stronger base detector (validation
screening of training variants + causal score smoothing), then the v3 add-ons (coupling-consistency alarm veto and
background-only test-time adaptation) on the chosen detector. See .agents/tasks/real-run/plan_v4.md.

Copy of run_v3.py with new units S0-S3. Every unit writes its output file(s) and then units/<unit>.done.json; a finished
unit is skipped on restart. Long loops checkpoint themselves (training: per epoch, TTA: per patient / grid point).
Nothing under results/official_v2, results/official_v4 or results/summary_measured*.md is written (S0 hashes them,
U9 re-hashes them).

Usage
  python code/run_v4.py --status
  python code/run_v4.py [--units S0,U1,...] [--seeds 0,1,2] [--device cuda]
Units: S0 setup, U1 index counts, S1 validation screening (seed 0), S2 selection (+combo), S3 final detectors and
       base scoring (3 seeds, ours + fixed_late_fusion), U2 veto design, U4 TTA design, U6 TTA test pass, U7 scoring,
       U8 significance, U9 summary.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import numpy as np
import yaml

CONFIG = os.path.join(ROOT, "configs", "experiment_config_v4.yaml")
V2 = os.path.join(ROOT, "results", "official_v2")
OUT = os.path.join(ROOT, "results", "official_v4")
V3 = os.path.join(ROOT, "results", "official_v3")
PROGRESS = os.path.join(ROOT, ".agents", "tasks", "real-run", "progress_v4.md")
SEEDS = [0, 1, 2]
ORDER = ["S0", "U1", "S1", "S2", "S3", "U2", "U4", "U6", "U7", "U8", "U9"]


def P(*a):
    return os.path.join(OUT, *a)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def note(msg: str) -> None:
    """Append one line to the checkpoint log read by reviewers."""
    os.makedirs(os.path.dirname(PROGRESS), exist_ok=True)
    with open(PROGRESS, "a", encoding="utf-8") as f:
        f.write(f"- [{time.strftime('%Y-%m-%d %H:%M')}] {msg}\n")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def v2_guard_files() -> list[str]:
    fs = [os.path.join(V2, f"seed{s}", "results.json") for s in SEEDS]
    fs += [os.path.join(V2, "run_status.json"), os.path.join(ROOT, "results", "summary_measured.md")]
    return fs


def load_cfg() -> dict:
    with open(CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)


def done_path(unit: str) -> str:
    return P("units", f"{unit}.done.json")


def is_done(unit: str, outputs: list[str]) -> bool:
    return os.path.exists(done_path(unit)) and all(os.path.exists(o) for o in outputs)


def mark_done(unit: str, **extra) -> None:
    import main as pipeline
    os.makedirs(P("units"), exist_ok=True)
    pipeline._json_dump(done_path(unit), {"unit": unit, "finished": time.strftime("%Y-%m-%d %H:%M:%S"), **extra})


# ---------------------------------------------------------------------------
# Shared context: refs, population prior and Idx lists exactly as main.main builds them
# ---------------------------------------------------------------------------

_CTX: dict = {}


def get_context(need_idx: bool = True) -> dict:
    """Records, population lag prior and (cached) validation/test Idx lists. Test files are only read on demand."""
    import main as pipeline
    from data_loader import official_split
    if _CTX and (_CTX.get("val_idx") is not None or not need_idx):
        return _CTX
    cfg = load_cfg()
    d, ccfg = cfg["data"], cfg["coupling"]
    proot = d["processed_root"]
    if not os.path.isabs(proot):
        cand = os.path.abspath(os.path.join(ROOT, proot))
        proot = cand if os.path.exists(cand) else os.path.abspath(proot)
    cache_dir = os.path.join(proot, "_feat")
    records = pipeline.load_real_refs(proot, d, None)
    sp = official_split(records, None, seed=cfg["seed"])
    tr, va, te = sp["train"], sp["val"], sp["test"]
    if not va:
        tr, va = pipeline.split_val(tr, d["val_frac"], d.get("split_seed", cfg["seed"]))
    stride = d.get("eval_stride_s", d["stride_s"])
    os.makedirs(P("cache"), exist_ok=True)
    prior_path = P("cache", "prior.json")
    if os.path.exists(prior_path):
        pj = json.load(open(prior_path, encoding="utf-8"))
        from coupling_score import LagPrior
        prior = LagPrior(pj["mu"], pj["sigma"], pj["sigma_obs"], 0)
    else:
        prior, n_lag, _ = pipeline.estimate_population_prior(tr, ccfg["scorer"], cache_dir, d)
        pipeline._json_dump(prior_path, {"mu": prior.mu, "sigma": prior.sigma, "sigma_obs": prior.sigma_obs,
                                         "n_events": n_lag})
    _CTX.update(cfg=cfg, dcfg=d, ccfg=ccfg, proot=proot, cache_dir=cache_dir, train=tr, val=va, test=te,
                prior=prior, stride=stride, val_idx=None, test_idx=None)
    if need_idx:
        for k, refs in (("val", va), ("test", te)):
            pth = P("cache", f"idx_{k}.pkl")
            obj = pipeline._pickle_load(pth)
            if obj is None:
                obj = pipeline.index_split(refs, d, stride, cache_dir, prior, ccfg, f"v4/{k}")
                pipeline._pickle_dump(pth, obj)
            _CTX[f"{k}_idx"] = obj
    return _CTX


# ---------------------------------------------------------------------------
# U1 veto inputs
# ---------------------------------------------------------------------------

def unit_U1(args) -> None:
    import main as pipeline
    import coupling_veto
    c = get_context()
    log(f"U1: records train/val/test = {len(c['train'])}/{len(c['val'])}/{len(c['test'])}; patients "
        f"{len({r.patient_id for r in c['train']})}/{len({r.patient_id for r in c['val']})}/{len({r.patient_id for r in c['test']})}; "
        f"prior mu={c['prior'].mu:.2f} sigma={c['prior'].sigma:.2f}")
    for k in ("val", "test"):
        pth = P("cache", f"veto_inputs_{k}.pkl")
        if not os.path.exists(pth):
            inp = coupling_veto.build_veto_inputs(c[k], c[f"{k}_idx"], c["dcfg"], c["cache_dir"], c["cfg"]["veto"])
            pipeline._pickle_dump(pth, inp)
    n = {k: sum(len(ix.y) for ix in c[f"{k}_idx"]) for k in ("val", "test")}
    mark_done("U1", n_windows=n, n_val_records=len(c["val"]), n_test_records=len(c["test"]))
    note(f"U1 done: Idx and veto inputs cached under official_v4/cache (val {len(c['val'])} records / test {len(c['test'])} records; windows {n}).")

# ---------------------------------------------------------------------------
# Scoring helpers (same steps as main.score_method, split so the veto can sit between score and threshold)
# ---------------------------------------------------------------------------

def akw(cfg: dict) -> dict:
    a = cfg["alarms"]
    return dict(min_consecutive=a["min_consecutive"], refractory_s=a["refractory_s"], pre_s=a["pre_s"], post_s=a["post_s"])


def chosen_k() -> int:
    """Causal smoothing window chosen on validation in S2 (1 before S2 has run)."""
    p = P("screen", "selection.json")
    return int(json.load(open(p, encoding="utf-8"))["chosen_k"]) if os.path.exists(p) else 1


def sm_list(arrs, k: int | None = None):
    from train_v4 import smooth_causal_fast
    k = chosen_k() if k is None else k
    return [smooth_causal_fast(a, k) for a in arrs]


def load_frozen(seed: int, base: str, k: int | None = None) -> dict:
    """Frozen logits and MC std per record, smoothed causally with the chosen k (raw arrays stay on disk)."""
    import main as pipeline
    obj = pipeline._pickle_load(P("base", f"seed{seed}", f"partial_official_frozen_{base}.pkl"))
    if obj is None:
        raise FileNotFoundError(f"frozen logits {base} seed {seed}")
    return {"lg_val": sm_list([t[0] for t in obj["val"]], k), "sd_val": sm_list([t[1] for t in obj["val"]], k),
            "lg_test": sm_list([t[0] for t in obj["test"]], k), "sd_test": sm_list([t[1] for t in obj["test"]], k)}


def calibrated_scores(lg_val, sd_val, lg_test, sd_test, val_idx, cfg: dict, lam=None, use_ts: bool = True) -> dict:
    """Temperature (validation fit) and lam (validation AUPRC, ties -> smaller lam) exactly as main.score_method."""
    from uncertainty_calibration import TemperatureScaling, alarm_score
    from evaluate import window_metrics
    y_val = [ix.y for ix in val_idx]
    ts = TemperatureScaling()
    if use_ts:
        ts.fit(np.concatenate(lg_val), np.concatenate(y_val))
    pv = [ts.prob(l) for l in lg_val]
    lam_table = None
    if lam is None:
        lam_table = {}
        for g in cfg["uncertainty"]["lam_grid"]:
            wm = window_metrics([alarm_score(p, s, g) for p, s in zip(pv, sd_val)], y_val)
            lam_table[float(g)] = {"auprc": wm["auprc"], "auroc": wm["auroc"]}
        lam = max(lam_table, key=lambda g: (lam_table[g]["auprc"], -g))
    out = {"val": [alarm_score(p, s, lam) for p, s in zip(pv, sd_val)], "lam": float(lam),
           "lam_table": lam_table, "T": ts.temperature, "ts": ts}
    if lg_test is not None:
        out["test"] = [alarm_score(ts.prob(l), s, lam) for l, s in zip(lg_test, sd_test)]
        out["prob_test"] = [ts.prob(l) for l in lg_test]
    return out


def with_starts(idxs, starts_list):
    return [dataclasses.replace(ix, starts=np.asarray(s, float)) for ix, s in zip(idxs, starts_list)]


def val_operating(val_idx, val_scores, cfg: dict) -> dict:
    """Validation-only: threshold for each FA budget and the resulting validation sensitivity / FA."""
    import main as pipeline
    from uncertainty_calibration import threshold_for_budget, evaluate_streams
    streams = pipeline.make_streams(val_idx, val_scores)
    out = {}
    for b in cfg["alarms"]["budgets_fa_per_24h"]:
        thr = threshold_for_budget(streams, b, **akw(cfg))
        m = evaluate_streams(streams, thr, **akw(cfg))
        out[b] = {"threshold": thr, "sensitivity": m["sensitivity"], "fa_per_24h": m["fa_per_24h"],
                  "n_detected": m["n_detected"], "n_false_alarms": m["n_false_alarms"],
                  "median_latency_s": m["median_latency_s"]}
    return out


def veto_grid(v: dict) -> list[dict]:
    import itertools
    g = [dict(mode="off")]
    for mode in v["modes"]:
        for H, z, lw in itertools.product(v["horizon_s"], v["z_thr"], v["lag_window"]):
            if mode == "hard":
                g.append(dict(mode="hard", horizon_s=H, z_thr=z, lag_window=lw, soft_b=None))
            else:
                for B in v["soft_b"]:
                    g.append(dict(mode="soft", horizon_s=H, z_thr=z, lag_window=lw, soft_b=B))
    return g


def veto_key(g: dict) -> str:
    return json.dumps(g, sort_keys=True)


def simplicity(g: dict):
    return (0 if g["mode"] == "off" else (1 if g["mode"] == "hard" else 2), g.get("horizon_s", 0),
            0 if g.get("lag_window") == "full" else 1)


# ---------------------------------------------------------------------------
# U2 veto design on validation only (seed-0 `ours` network); the test files are never opened here
# ---------------------------------------------------------------------------

def unit_U2(args) -> None:
    import main as pipeline
    import coupling_veto
    c = get_context(need_idx=False)
    cfg, v = c["cfg"], c["cfg"]["veto"]
    val_idx = pipeline._pickle_load(P("cache", "idx_val.pkl"))
    vin = pipeline._pickle_load(P("cache", "veto_inputs_val.pkl"))
    os.makedirs(P("design"), exist_ok=True)
    part = P("design", "veto_design_partial.jsonl")
    rows = {}
    if os.path.exists(part):
        for line in open(part, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                rows[veto_key(r["config"])] = r
    fz = load_frozen(0, "ours")
    sc = calibrated_scores(fz["lg_val"], fz["sd_val"], None, None, val_idx, cfg)
    log(f"U2: base validation lam={sc['lam']} T={sc['T']:.3f}")
    for g in veto_grid(v):
        k = veto_key(g)
        if k in rows:
            continue
        t0 = time.time()
        if g["mode"] == "off":
            adj, sh = sc["val"], [ix.starts for ix in val_idx]
            nup = 0
        else:
            adj, sh, inf = coupling_veto.veto_scores(sc["val"], vin, g, v, c["prior"])
            nup = inf["n_prior_updates"]
        ops = val_operating(with_starts(val_idx, sh), adj, cfg)
        row = {"config": g, "val": {str(b): o for b, o in ops.items()},
               "mean_val_sensitivity": float(np.mean([o["sensitivity"] for o in ops.values()])),
               "mean_val_fa_per_24h": float(np.mean([o["fa_per_24h"] for o in ops.values()])),
               "n_prior_updates": nup}
        rows[k] = row
        with open(part, "a", encoding="utf-8") as f:
            f.write(json.dumps(pipeline.clean(row)) + "\n")
        log(f"U2 {g}: mean val sens {row['mean_val_sensitivity']:.4f} FA {row['mean_val_fa_per_24h']:.3f} ({time.time() - t0:.0f}s)")
    table = list(rows.values())
    best = min(table, key=lambda r: (-r["mean_val_sensitivity"], r["mean_val_fa_per_24h"], simplicity(r["config"])))
    out = {"criterion": "highest mean validation sensitivity over FA budgets 1/2/3 per 24 h (thresholds re-picked on validation); "
                        "ties -> lower mean validation FA, then simpler config (off < hard < soft, smaller H, full lag window)",
           "network": "ours, seed 0, validation patients only", "base_lam": sc["lam"], "base_T": sc["T"],
           "n_configs": len(table), "chosen": best["config"], "chosen_row": best, "table": table,
           "veto_off_row": rows[veto_key(dict(mode="off"))]}
    # robustness check of the chosen config on the other seeds' validation scores (not used for selection)
    rob = {}
    for s in (1, 2):
        try:
            fzs = load_frozen(s, "ours")
        except FileNotFoundError:
            continue
        scs = calibrated_scores(fzs["lg_val"], fzs["sd_val"], None, None, val_idx, cfg)
        res = {}
        for name, g in (("off", dict(mode="off")), ("chosen", best["config"])):
            if g["mode"] == "off":
                adj, sh = scs["val"], [ix.starts for ix in val_idx]
            else:
                adj, sh, _ = coupling_veto.veto_scores(scs["val"], vin, g, v, c["prior"])
            ops = val_operating(with_starts(val_idx, sh), adj, cfg)
            res[name] = {"mean_val_sensitivity": float(np.mean([o["sensitivity"] for o in ops.values()])),
                         "mean_val_fa_per_24h": float(np.mean([o["fa_per_24h"] for o in ops.values()]))}
        rob[f"seed{s}"] = res
    out["robustness_other_seeds_validation"] = rob
    pipeline._json_dump(P("design", "veto_design.json"), out)
    mark_done("U2", chosen=best["config"])
    note(f"U2 done: veto design on validation only ({len(table)} configs), chosen {best['config']}; mean val sens "
         f"{best['mean_val_sensitivity']:.4f} vs veto-off {out['veto_off_row']['mean_val_sensitivity']:.4f} (file design/veto_design.json).")

# ---------------------------------------------------------------------------
# TTA helpers: background-only config, per-patient checkpointed pass
# ---------------------------------------------------------------------------

BG_KEYS = ("sqi_thr", "p_neg", "p_alert", "w_cons", "guard_s", "alert_shift_reset", "lr", "steps_per_chunk")


def bg_config(cfg: dict, over: dict | None = None):
    from tta_module import TTAConfig
    bg = {k: cfg["tta_bg"][k] for k in BG_KEYS}
    bg.update(over or {})
    return TTAConfig(**{**cfg["tta"], **bg, "filter": "background_only"})


def load_model(seed: int, base: str, device):
    import torch
    import main as pipeline
    m = pipeline.build_model(base)
    m.load_state_dict(torch.load(P("base", f"seed{seed}", f"partial_official_model_{base}.pt"), map_location="cpu"))
    return m.to(device).eval()


def tta_pass_ckpt(model, refs, idxs, dcfg, stride_s, tta_cfg, device, ckpt_dir: str, max_patients: int | None = None):
    """
    main.tta_pass, one patient at a time, with a checkpoint per patient (ckpt_dir/<patient>.pkl).
    Returns (logits per record in input order, aggregate stats). Finished patients are skipped on restart.
    """
    import main as pipeline
    from tta_module import TestTimeAdapter
    os.makedirs(ckpt_dir, exist_ok=True)
    order, groups = [], {}
    for i, ref in enumerate(refs):
        if ref.patient_id not in groups:
            order.append(ref.patient_id)
        groups.setdefault(ref.patient_id, []).append(i)
    if max_patients:
        order = order[:max_patients]
    logits = [None] * len(refs)
    agg = {k: 0 for k in ("n_chunks", "n_updates", "n_resets", "n_pos", "n_neg", "n_eligible", "n_windows",
                          "n_pos_true", "n_neg_true", "n_alert_resets", "n_alert_windows", "n_patients")}
    agg["max_drift"] = 0.0
    per_patient = {}
    for pid in order:
        path = os.path.join(ckpt_dir, f"{pid}.pkl")
        obj = pipeline._pickle_load(path)
        if obj is None:
            t0 = time.time()
            ad = TestTimeAdapter(model, tta_cfg, device)
            lg = []
            for i in groups[pid]:
                eeg, ecg = pipeline.norm_windows(refs[i], dcfg, stride_s)
                ix = idxs[i]
                lg.append(ad.adapt_stream(eeg, ecg, ix.qe, ix.qc, ix.coupling, y_diag=ix.y, step_s=stride_s))
            st = {k: getattr(ad.stats, k) for k in agg if hasattr(ad.stats, k)}
            st["max_drift"] = max(ad.stats.drift) if ad.stats.drift else 0.0
            obj = {"pid": pid, "logits": lg, "stats": st}
            pipeline._pickle_dump(path, obj)
            log(f"  TTA patient {pid}: {st['n_updates']}/{st['n_chunks']} updates, neg {st['n_neg']} "
                f"(truly interictal {st['n_neg_true']}), resets {st['n_resets']}, drift {st['max_drift']:.3f} ({time.time() - t0:.0f}s)")
        for i, lg in zip(groups[pid], obj["logits"]):
            logits[i] = lg
        for k in agg:
            if k in obj["stats"] and k != "max_drift":
                agg[k] += obj["stats"][k]
        agg["max_drift"] = max(agg["max_drift"], obj["stats"]["max_drift"])
        agg["n_patients"] += 1
        per_patient[pid] = obj["stats"]
    agg["neg_pseudo_precision"] = agg["n_neg_true"] / agg["n_neg"] if agg["n_neg"] else None
    agg["n_neg_ictal"] = agg["n_neg"] - agg["n_neg_true"]
    return logits, agg, per_patient


def margin_auprc(logits_list, idxs):
    from evaluate import auprc, auroc
    m = np.concatenate([l[:, 1] - l[:, 0] for l in logits_list])
    y = np.concatenate([ix.y for ix in idxs])
    return auprc(m, y), auroc(m, y)


# ---------------------------------------------------------------------------
# U4 TTA design on validation only (seed-0 `ours` network)
# ---------------------------------------------------------------------------

def unit_U4(args) -> None:
    import main as pipeline
    import torch
    c = get_context(need_idx=False)
    cfg = c["cfg"]
    val_idx = pipeline._pickle_load(P("cache", "idx_val.pkl"))
    device = torch.device(args.device)
    model = load_model(0, "ours", device)
    os.makedirs(P("design"), exist_ok=True)
    path = P("design", "tta_design_partial.json")
    state = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {"grid": {}}
    fz = load_frozen(0, "ours")
    state["frozen_val_auprc"], state["frozen_val_auroc"] = margin_auprc(fz["lg_val"], val_idx)
    state["val_prevalence"] = float(np.concatenate([ix.y for ix in val_idx]).mean())
    ga, gb = cfg["tta_bg"]["grid_a"], cfg["tta_bg"]["grid_b"]

    def run_point(g: dict, stage: str):
        key = json.dumps(g, sort_keys=True)
        if key in state["grid"]:
            return state["grid"][key]
        t0 = time.time()
        tc = bg_config(cfg, g)
        lg, st, _ = tta_pass_ckpt(model, c["val"], val_idx, c["dcfg"], c["stride"], tc, device,
                                  P("design", "tta_ckpt", hashlib.md5(key.encode()).hexdigest()[:10]))
        a, r = margin_auprc(sm_list(lg), val_idx)
        row = {"params": g, "stage": stage, "val_auprc": a, "val_auroc": r, "beats_frozen": bool(a > state["frozen_val_auprc"]),
               "n_updates": st["n_updates"], "n_chunks": st["n_chunks"], "n_resets": st["n_resets"],
               "n_alert_resets": st["n_alert_resets"], "n_pos": st["n_pos"], "n_neg": st["n_neg"],
               "n_neg_ictal": st["n_neg_ictal"], "neg_pseudo_precision": st["neg_pseudo_precision"],
               "max_drift": st["max_drift"]}
        state["grid"][key] = row
        pipeline._json_dump(path, state)
        log(f"U4 {stage} {g}: val AUPRC {a:.5f} (frozen {state['frozen_val_auprc']:.5f}) updates {st['n_updates']}/{st['n_chunks']} "
            f"neg precision {st['neg_pseudo_precision']} ({time.time() - t0:.0f}s)")
        return row

    import itertools
    for lr, pn in itertools.product(ga["lr"], ga["p_neg"]):
        run_point(dict(lr=lr, p_neg=pn, steps_per_chunk=1, w_cons=1.0), "A")
    rows_a = [r for r in state["grid"].values() if r["stage"] == "A"]
    best_a = max(rows_a, key=lambda r: (r["val_auprc"] if np.isfinite(r["val_auprc"]) else -1))["params"]
    for st_, wc in itertools.product(gb["steps_per_chunk"], gb["w_cons"]):
        run_point({**best_a, "steps_per_chunk": st_, "w_cons": wc}, "B")
    rows = list(state["grid"].values())
    best = max(rows, key=lambda r: (r["val_auprc"] if np.isfinite(r["val_auprc"]) else -1))
    state.update(best=best["params"], best_row=best, beats_frozen=bool(best["val_auprc"] > state["frozen_val_auprc"]),
                 criterion="pooled validation-stream AUPRC of the logit margin after background-only TTA (as v2 tune_tta_params)",
                 n_points=len(rows))
    pipeline._json_dump(P("design", "tta_design.json"), state)
    mark_done("U4", best=best["params"])
    note(f"U4 done: background-only TTA design on validation ({len(rows)} points); best {best['params']} val AUPRC "
         f"{best['val_auprc']:.5f} vs frozen {state['frozen_val_auprc']:.5f}; beats_frozen={state['beats_frozen']} (design/tta_design.json).")


# ---------------------------------------------------------------------------
# U6 background-only TTA, validation and test passes per seed (checkpoint per patient)
# ---------------------------------------------------------------------------

def unit_U6(args) -> None:
    import main as pipeline
    import torch
    c = get_context()
    cfg = c["cfg"]
    best = json.load(open(P("design", "tta_design.json"), encoding="utf-8"))["best"] if os.path.exists(P("design", "tta_design.json")) else {}
    tc = bg_config(cfg, best)
    device = torch.device(args.device)
    root = P("_smoke") if args.smoke else OUT
    mp = 3 if args.smoke else None
    for s in args.seeds:
        sd = os.path.join(root, f"seed{s}")
        final = os.path.join(sd, "tta_bg_logits.pkl")
        if os.path.exists(final) and not args.smoke:
            log(f"U6 seed {s}: skipped (finished)")
            continue
        model = load_model(s, "ours", device)
        res, stats = {}, {}
        for k in ("val", "test"):
            t0 = time.time()
            lg, st, pp = tta_pass_ckpt(model, c[k], c[f"{k}_idx"], c["dcfg"], c["stride"], tc, device,
                                       os.path.join(sd, "tta_bg", k), mp)
            res[k], stats[k] = lg, st
            stats[k]["per_patient"] = pp
            log(f"U6 seed {s} {k}: {st} ({time.time() - t0:.0f}s)")
        if args.smoke:
            log("U6 smoke done (no merge)")
            return
        pipeline._pickle_dump(final, {"val": res["val"], "test": res["test"], "stats": stats, "params": best})
        pipeline._json_dump(os.path.join(sd, "tta_bg_done.json"), {"seed": s, "params": best, "stats": stats})
        note(f"U6 seed {s} done: test stats n_pos={stats['test']['n_pos']}, n_neg={stats['test']['n_neg']}, "
             f"neg precision={stats['test']['neg_pseudo_precision']}, updates {stats['test']['n_updates']}/{stats['test']['n_chunks']}, "
             f"resets {stats['test']['n_resets']}, max drift {stats['test']['max_drift']:.3f}.")
    if not args.smoke:
        mark_done("U6", seeds=args.seeds)

# ---------------------------------------------------------------------------
# U7 final scoring per seed and method
# ---------------------------------------------------------------------------

METHODS_V4 = ["tta_only", "combined", "veto_only", "base", "fixed_late_fusion", "veto_no_sqi_gate",
              "fixed_late_fusion_veto"]


def seizure_table(idxs, streams, thr, cfg):
    """Per seizure detection flag at a frozen threshold plus per-record false alarm counts."""
    from uncertainty_calibration import generate_alarms, _classify_alarms
    a = akw(cfg)
    rows, n_fa = [], 0
    for ix, s in zip(idxs, streams):
        al = generate_alarms(s, thr, a["min_consecutive"], a["refractory_s"])
        f, det, first = _classify_alarms(al, s.seizures, a["pre_s"], a["post_s"])
        n_fa += int(f)
        t0 = float(ix.meta.get("start_s", 0.0))
        for k, (on, off) in enumerate(s.seizures):
            rows.append({"pid": ix.pid, "run": ix.meta.get("run"), "onset_abs_s": t0 + float(on),
                         "detected": bool(det[k]), "latency_s": (float(first[k] - on) if det[k] else None)})
    return rows, n_fa


def coverage_lookup() -> dict:
    import csv
    out = {}
    with open(os.path.join(V2, "coupling_coverage.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[(r["run"], round(float(r["onset_s_in_run"])))] = {
                "usable_flat": r["usable_0.2_flat"] == "True", "usable_fitted": r["usable_0.2_fitted"] == "True"}
    return out


def veto_effect(test_idx, base_scores, veto_scores_, veto_starts, thresholds: dict, cfg, cov: dict) -> dict:
    """
    Effect of the veto at the BASE detector's frozen threshold of each budget (same detector, same threshold):
    false alarms removed and seizures lost, the lost seizures split by annotation-based coupling usability.
    Also repeated without the H-second alarm delay to separate the veto from the latency shift.
    """
    import main as pipeline
    out = {}
    for b, thr in thresholds.items():
        sb = pipeline.make_streams(test_idx, base_scores)
        sv = pipeline.make_streams(with_starts(test_idx, veto_starts), veto_scores_)
        sn = pipeline.make_streams(test_idx, veto_scores_)
        rb, fb = seizure_table(test_idx, sb, thr, cfg)
        rv, fv = seizure_table(with_starts(test_idx, veto_starts), sv, thr, cfg)
        rn, fn = seizure_table(test_idx, sn, thr, cfg)
        res = {"threshold": thr, "fa_base": fb, "fa_veto": fv, "fa_removed": fb - fv, "fa_veto_no_delay": fn,
               "n_seizures": len(rb), "detected_base": sum(r["detected"] for r in rb),
               "detected_veto": sum(r["detected"] for r in rv), "detected_veto_no_delay": sum(r["detected"] for r in rn)}
        for tag, rows in (("with_delay", rv), ("no_delay", rn)):
            lost = [(a, c) for a, c in zip(rb, rows) if a["detected"] and not c["detected"]]
            gained = [(a, c) for a, c in zip(rb, rows) if (not a["detected"]) and c["detected"]]
            use = lambda r: cov.get((r["run"], round(r["onset_abs_s"])), {}).get("usable_flat")
            unk = lambda r: use(r) is None
            res[f"lost_{tag}"] = {
                "n_lost": len(lost), "n_gained": len(gained),
                "lost_without_usable_tachycardia": sum(1 for a, _ in lost if use(a) is False),
                "lost_with_usable_tachycardia": sum(1 for a, _ in lost if use(a) is True),
                "lost_coverage_unknown": sum(1 for a, _ in lost if unk(a)),
                "base_detected_without_usable_tachycardia": sum(1 for a in rb if a["detected"] and use(a) is False),
                "base_detected_with_usable_tachycardia": sum(1 for a in rb if a["detected"] and use(a) is True),
                "lost_seizures": [{"pid": a["pid"], "run": a["run"], "onset_abs_s": a["onset_abs_s"],
                                   "usable_tachycardia": use(a)} for a, _ in lost]}
        out[str(b)] = res
    return out


def score_veto_method(fz: dict, cfg, c, g: dict, sqi_gate: bool, vin_val, vin_test, ref_scores=None,
                      base_ops=None, cov=None) -> dict:
    """Veto'd method: T and lam from the un-vetoed validation scores, veto, shift, thresholds re-picked on validation."""
    import coupling_veto
    from evaluate import window_metrics, per_patient_auprc, operating_points
    import main as pipeline
    v, val_idx, test_idx = cfg["veto"], c["val_idx"], c["test_idx"]
    cal = calibrated_scores(fz["lg_val"], fz["sd_val"], fz["lg_test"], fz["sd_test"], val_idx, cfg)
    if g["mode"] == "off":
        av, sv, at, st = cal["val"], [ix.starts for ix in val_idx], cal["test"], [ix.starts for ix in test_idx]
        nup = 0
    else:
        av, sv, iv = coupling_veto.veto_scores(cal["val"], vin_val, g, v, c["prior"], sqi_gate)
        at, st, it = coupling_veto.veto_scores(cal["test"], vin_test, g, v, c["prior"], sqi_gate)
        nup = iv["n_prior_updates"] + it["n_prior_updates"]
    vidx, tidx = with_starts(val_idx, sv), with_starts(test_idx, st)
    te_pids = [ix.pid for ix in test_idx]
    acfg = cfg["alarms"]
    ops = operating_points(pipeline.make_streams(vidx, av), pipeline.make_streams(tidx, at), acfg["budgets_fa_per_24h"],
                           n_boot=acfg["bootstrap"], test_patient_ids=te_pids, **akw(cfg))
    y_te = [ix.y for ix in test_idx]
    wm = window_metrics(at, y_te)
    wm["lam"], wm["temperature"] = cal["lam"], cal["T"]
    wm["auprc_per_patient"] = per_patient_auprc(at, y_te, te_pids)
    res = {"window": wm, "ops": ops, "val_window": window_metrics(av, [ix.y for ix in val_idx]),
           "selection": {"lam": cal["lam"], "temperature": cal["T"], "veto_config": g, "sqi_gate": sqi_gate,
                         "n_prior_updates": nup,
                         "thresholds": {b: ops[b]["val"]["threshold"] for b in ops},
                         "val_fa_at_threshold": {b: ops[b]["val"]["fa_per_24h"] for b in ops},
                         "val_sens_at_threshold": {b: ops[b]["val"]["sensitivity"] for b in ops},
                         "thresholds_distinct": all(o.get("thresholds_distinct", True) for o in ops.values())}}
    if ref_scores is not None and g["mode"] != "off":
        # same-threshold effect against the un-vetoed scores of the same detector
        thr = {b: base_ops[str(b)]["val"]["threshold"] for b in acfg["budgets_fa_per_24h"]}
        res["veto_effect_at_base_thresholds"] = veto_effect(test_idx, ref_scores, at, st, thr, cfg, cov)
    return res


def unit_U7(args) -> None:
    import main as pipeline
    c = get_context()
    cfg = c["cfg"]
    des = json.load(open(P("design", "veto_design.json"), encoding="utf-8"))
    g = des["chosen"]
    vin_val = pipeline._pickle_load(P("cache", "veto_inputs_val.pkl"))
    vin_test = pipeline._pickle_load(P("cache", "veto_inputs_test.pkl"))
    cov = coverage_lookup()
    for s in args.seeds:
        sd = P(f"seed{s}")
        os.makedirs(sd, exist_ok=True)
        base_json = lambda m: os.path.join(P("base", f"seed{s}"), f"partial_official_{m}.json")
        fz_o, fz_f = load_frozen(s, "ours"), load_frozen(s, "fixed_late_fusion")
        tb = pipeline._pickle_load(os.path.join(sd, "tta_bg_logits.pkl"))
        base_cal = calibrated_scores(fz_o["lg_val"], fz_o["sd_val"], fz_o["lg_test"], fz_o["sd_test"], c["val_idx"], cfg)
        base_res = json.load(open(base_json("ours_no_tta"), encoding="utf-8"))
        fz_t = None
        if tb is not None:
            fz_t = {"lg_val": sm_list(tb["val"]), "sd_val": fz_o["sd_val"], "lg_test": sm_list(tb["test"]), "sd_test": fz_o["sd_test"]}
        tta_cal = calibrated_scores(**fz_t, val_idx=c["val_idx"], cfg=cfg) if fz_t else None
        for m in METHODS_V4:
            out = os.path.join(sd, f"method_{m}.json")
            if os.path.exists(out):
                continue
            t0 = time.time()
            if m in ("base", "fixed_late_fusion"):
                src = base_json({"base": "ours_no_tta"}.get(m, m))
                shutil.copy2(src, out)
            elif m == "tta_only":
                if fz_t is None:
                    continue
                r = pipeline.score_method(fz_t["lg_val"], fz_t["sd_val"], fz_t["lg_test"], fz_t["sd_test"], c["val_idx"],
                                          c["test_idx"], cfg, None, True)
                r["tta"] = tb["stats"]
                pipeline._json_dump(out, r)
            elif m == "veto_only":
                r = score_veto_method(fz_o, cfg, c, g, True, vin_val, vin_test, base_cal["test"], base_res["ops"], cov)
                pipeline._json_dump(out, r)
            elif m == "veto_no_sqi_gate":
                r = score_veto_method(fz_o, cfg, c, g, False, vin_val, vin_test, base_cal["test"], base_res["ops"], cov)
                pipeline._json_dump(out, r)
            elif m == "combined":
                if fz_t is None:
                    continue
                tres = json.load(open(os.path.join(sd, "method_tta_only.json"), encoding="utf-8"))
                r = score_veto_method(fz_t, cfg, c, g, True, vin_val, vin_test, tta_cal["test"], tres["ops"], cov)
                r["tta"] = tb["stats"]
                pipeline._json_dump(out, r)
            elif m == "fixed_late_fusion_veto":
                fres = json.load(open(base_json("fixed_late_fusion"), encoding="utf-8"))
                fcal = calibrated_scores(fz_f["lg_val"], fz_f["sd_val"], fz_f["lg_test"], fz_f["sd_test"], c["val_idx"], cfg)
                r = score_veto_method(fz_f, cfg, c, g, True, vin_val, vin_test, fcal["test"], fres["ops"], cov)
                pipeline._json_dump(out, r)
            log(f"U7 seed {s} {m}: written ({time.time() - t0:.0f}s)")
        note(f"U7 seed {s}: method files written for {[m for m in METHODS_V4 if os.path.exists(os.path.join(sd, f'method_{m}.json'))]}")
    if all(os.path.exists(P(f"seed{s}", f"method_{m}.json")) for s in args.seeds for m in METHODS_V4):
        mark_done("U7", seeds=args.seeds, veto_config=g)

def unit_U8(args) -> None:
    if not os.path.exists(done_path('U7')):
        raise SystemExit('U8 needs U7 done (combined and tta_only files)')
    import significance_v4
    res = significance_v4.run(OUT, args.seeds, 2000)
    import main as pipeline
    pipeline._json_dump(P("significance_v4.json"), res)
    with open(P("significance_v4.md"), "w", encoding="utf-8") as f:
        f.write(significance_v4.to_markdown(res) + "\n")
    mark_done("U8", n_comparisons=len(res["comparisons"]))
    note(f"U8 done: significance_v4.json/.md written ({len(res['comparisons'])} comparisons, methods {sorted(res['methods'])}).")

def unit_U9(args) -> None:
    if not os.path.exists(done_path('U8')):
        raise SystemExit('U9 needs U8 done')
    import main as pipeline
    import make_summary_v4
    if not os.path.exists(P("data_info.json")):
        c = get_context()
        te, va = c["test_idx"], c["val_idx"]
        pipeline._json_dump(P("data_info.json"), {
            "test_patients": len({ix.pid for ix in te}), "test_seizures": int(sum(len(ix.seizures) for ix in te)),
            "test_nonictal_hours": float(sum(ix.duration_s - sum(b - a for a, b in ix.seizures) for ix in te) / 3600),
            "test_windows": int(sum(len(ix.y) for ix in te)), "val_patients": len({ix.pid for ix in va}),
            "val_seizures": int(sum(len(ix.seizures) for ix in va)), "val_windows": int(sum(len(ix.y) for ix in va)),
            "train_patients": len({r.patient_id for r in c["train"]})})
    rc = make_summary_v4.main()
    if rc:
        raise SystemExit("v2/v3 hash mismatch")
    mark_done("U9")
    note("U9 done: results/summary_measured_v4.md and official_v4/{summary_v4.md,results_tables_v4.md} written; v2 files unchanged (hash check).")

# ---------------------------------------------------------------------------
# S0 setup + guards (v2 and v3 files are only read)
# ---------------------------------------------------------------------------

def guard_files_v4() -> list[str]:
    fs = v2_guard_files()
    fs += [os.path.join(ROOT, "results", "summary_measured_v3.md"), os.path.join(V3, "significance_v3.json")]
    for s in SEEDS:
        for b in ("ours", "fixed_late_fusion"):
            fs += [os.path.join(V3, "base", f"seed{s}", f"partial_official_{k}_{b}.{e}")
                   for k, e in (("model", "pt"), ("frozen", "pkl"), ("train", "json"))]
    return fs


def unit_S0(args) -> None:
    import main as pipeline
    for d in ("cache", "base", "screen", "design", "units", "logs"):
        os.makedirs(P(d), exist_ok=True)
    for n in ("idx_val.pkl", "idx_test.pkl", "veto_inputs_val.pkl", "veto_inputs_test.pkl", "prior.json"):
        if not os.path.exists(P("cache", n)):
            shutil.copy2(os.path.join(V3, "cache", n), P("cache", n))
    if not os.path.exists(P("guard_hashes.json")):
        pipeline._json_dump(P("guard_hashes.json"), {os.path.relpath(f, ROOT): sha256(f) for f in guard_files_v4()})
    mark_done("S0")
    note("S0 done: v3 caches copied to results/official_v4/cache (read-only source), guard hashes of v2/v3 files in results/official_v4/guard_hashes.json.")


# ---------------------------------------------------------------------------
# Training helpers (S1-S3)
# ---------------------------------------------------------------------------

_ARR: dict = {}


def get_train_arrays(c: dict, seed: int, pool: float):
    """Training arrays (float16) and validation arrays for early stopping, one (seed, pool) pair kept in RAM."""
    import gc
    import main as pipeline
    from train import TrainConfig
    from train_v4 import build_arrays_f16
    key = (seed, float(pool))
    if _ARR.get("key") != key:
        _ARR.clear()
        gc.collect()
        d = c["dcfg"]
        tcfg = TrainConfig(**c["cfg"]["training"])
        n_pos = pipeline._count_windows(c["train"], d, d["stride_s"])[0]
        trd = build_arrays_f16(c["train"], d, d["stride_s"], c["cache_dir"], int(pool * max(n_pos, 1)), seed)
        vad = pipeline.build_arrays(c["val"], d, d["stride_s"], c["cache_dir"], int(tcfg.val_neg_cap), seed + 1)
        log(f"arrays seed {seed} pool {pool}: train {trd['_counts']}; val {vad['_counts']}")
        _ARR.update(key=key, trd=trd, vad=vad)
    return _ARR["trd"], _ARR["vad"]


def variant_recipe(name: str, cfg: dict, members: list[str] | None = None) -> tuple[dict, float]:
    """(flags for train_v4.train_model_v4, neg_pool_ratio) of a screening variant."""
    v4 = cfg["v4"]
    flags = {"aug": False, "hardneg": False, "cosine": False, "neg_ratio": None, "epochs": None, "patience": None}
    pool = float(cfg["training"]["neg_pool_ratio"])
    names = list(members or []) if name == "combo" else ([name] if name != "baseline_ref" else [])
    if "aug" in names:
        flags["aug"] = True
    if "hardneg" in names:
        flags["hardneg"] = True
    if "negmore" in names:
        flags["neg_ratio"] = v4["negmore"]["neg_ratio"]
        pool = float(v4["negmore"]["neg_pool_ratio"])
    if name == "combo":
        flags.update(cosine=bool(v4["combo"]["cosine"]), epochs=v4["combo"]["epochs"], patience=v4["combo"]["patience"])
    return flags, pool


def train_one(c: dict, base: str, seed: int, flags: dict, pool: float, model_path: str, train_json: str, ckpt: str,
              device) -> None:
    import torch
    import main as pipeline
    from train import TrainConfig, set_seed
    from train_v4 import train_model_v4
    if os.path.exists(model_path):
        return
    cfg = c["cfg"]
    trd, vad = get_train_arrays(c, seed, pool)
    set_seed(seed)
    m = pipeline.build_model(base)
    log(f"training {base} seed {seed} flags {flags} pool {pool} -> {model_path}")
    t0 = time.time()
    h = train_model_v4(m, trd, vad, TrainConfig(**cfg["training"]), cfg["v4"], flags, device, ckpt)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    torch.save(m.state_dict(), model_path + ".tmp")
    os.replace(model_path + ".tmp", model_path)
    ti = {"best_val_auprc": h["best_val_auprc"], "epochs_run": len(h["history"]),
          "best_epoch": int(np.argmax([x["val_auprc"] for x in h["history"]])) if h["history"] else None,
          "history": h["history"], "flags": flags, "neg_pool_ratio": pool, "seed": seed, "seconds_last_run": time.time() - t0}
    pipeline._json_dump(train_json, ti)
    del m
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()


def val_metrics_for(lg_val, sd_val, val_idx, cfg: dict) -> dict:
    """Validation-only metrics for every smoothing k: margin AUPRC/AUROC and operating points at the FA budgets."""
    out = {}
    for k in cfg["v4"]["smooth_k_grid"]:
        lgk, sdk = sm_list(lg_val, k), sm_list(sd_val, k)
        a, r = margin_auprc(lgk, val_idx)
        cal = calibrated_scores(lgk, sdk, None, None, val_idx, cfg)
        ops = val_operating(val_idx, cal["val"], cfg)
        out[str(k)] = {"margin_auprc": float(a), "margin_auroc": float(r), "lam": cal["lam"], "T": float(cal["T"]),
                       "val_operating": {str(b): o for b, o in ops.items()},
                       "mean_val_sensitivity": float(np.mean([o["sensitivity"] for o in ops.values()])),
                       "mean_val_fa_per_24h": float(np.mean([o["fa_per_24h"] for o in ops.values()]))}
    return out


def screen_variant(c: dict, name: str, flags: dict, pool: float, device, val_idx) -> None:
    """Train (seed 0, `ours`), val-only frozen pass (MC 5), val_metrics.json. Skipped when val_metrics.json exists."""
    import torch
    import main as pipeline
    d = P("screen", name)
    os.makedirs(d, exist_ok=True)
    vm_path = os.path.join(d, "val_metrics.json")
    if os.path.exists(vm_path):
        log(f"S1 {name}: skipped (val_metrics.json exists)")
        return
    cfg = c["cfg"]
    if name == "baseline_ref":
        obj = pipeline._pickle_load(os.path.join(V3, "base", "seed0", "partial_official_frozen_ours.pkl"))
        val = obj["val"]
        del obj          # the test part is never used here
        src = "results/official_v3/base/seed0/partial_official_frozen_ours.pkl (val part only, MC 20)"
    else:
        mp = os.path.join(d, "model.pt")
        train_one(c, "ours", 0, flags, pool, mp, os.path.join(d, "train.json"), os.path.join(d, "trainckpt.pt"), device)
        fp = os.path.join(d, "frozen_val.pkl")
        val = pipeline._pickle_load(fp)
        if val is None:
            m = pipeline.build_model("ours")
            m.load_state_dict(torch.load(mp, map_location="cpu"))
            m.to(device).eval()
            t0 = time.time()
            val = pipeline.frozen_pass(m, c["val"], val_idx, c["dcfg"], c["stride"], 5, device)
            pipeline._pickle_dump(fp, val)
            log(f"S1 {name}: val frozen pass {time.time() - t0:.0f}s")
            del m
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
        src = f"results/official_v4/screen/{name}/frozen_val.pkl (MC 5)"
    vm = val_metrics_for([t[0] for t in val], [t[1] for t in val], val_idx, cfg)
    pipeline._json_dump(vm_path, {"variant": name, "flags": flags, "neg_pool_ratio": pool, "source": src,
                                  "n_val_windows": int(sum(len(ix.y) for ix in val_idx)), "by_k": vm})
    best = max(vm, key=lambda k: (vm[k]["margin_auprc"], vm[k]["mean_val_sensitivity"]))
    note(f"S1/S2 screen `{name}` (seed 0, ours) done: validation margin AUPRC by k "
         f"{ {k: round(v['margin_auprc'], 4) for k, v in vm.items()} }, mean val sensitivity at best k={best}: "
         f"{vm[best]['mean_val_sensitivity']:.4f}; flags {flags}, pool {pool}; files results/official_v4/screen/{name}/. "
         f"Command: python code/run_v4.py --units S1,S2")


def unit_S1(args) -> None:
    import main as pipeline
    c = get_context(need_idx=False)
    assert c.get("test_idx") is None, "S1 must not load the test index"
    val_idx = pipeline._pickle_load(P("cache", "idx_val.pkl"))
    for v in ["baseline_ref"] + list(c["cfg"]["v4"]["screen_variants"]):
        flags, pool = variant_recipe(v, c["cfg"])
        screen_variant(c, v, flags, pool, args.device, val_idx)
    mark_done("S1")


def _best_k(vm: dict):
    k = max(vm["by_k"], key=lambda k: (vm["by_k"][k]["margin_auprc"], vm["by_k"][k]["mean_val_sensitivity"]))
    return int(k), vm["by_k"][k]


def unit_S2(args) -> None:
    import main as pipeline
    c = get_context(need_idx=False)
    cfg = c["cfg"]
    v4 = cfg["v4"]
    val_idx = pipeline._pickle_load(P("cache", "idx_val.pkl"))
    load = lambda v: json.load(open(P("screen", v, "val_metrics.json"), encoding="utf-8"))
    names = ["baseline_ref"] + list(v4["screen_variants"])
    vms = {v: load(v) for v in names}
    base_k, base_row = _best_k(vms["baseline_ref"])
    thr = (1.0 + v4["min_rel_gain"]) * base_row["margin_auprc"]
    helpers = [v for v in v4["screen_variants"] if _best_k(vms[v])[1]["margin_auprc"] >= thr]
    log(f"S2: baseline val AUPRC {base_row['margin_auprc']:.5f} (k={base_k}); need >= {thr:.5f}; helpers {helpers}")
    combo = None
    if len(helpers) >= 2:
        flags, pool = variant_recipe("combo", cfg, helpers)
        screen_variant(c, "combo", flags, pool, args.device, val_idx)
        vms["combo"] = load("combo")
        combo = {"members": helpers, "flags": flags, "neg_pool_ratio": pool}
    cands = {}
    for v, vm in vms.items():
        k, row = _best_k(vm)
        cands[v] = {"best_k": k, "margin_auprc": row["margin_auprc"], "mean_val_sensitivity": row["mean_val_sensitivity"],
                    "mean_val_fa_per_24h": row["mean_val_fa_per_24h"],
                    "rel_gain_vs_baseline": row["margin_auprc"] / base_row["margin_auprc"] - 1.0,
                    "beats_baseline_by_min_gain": bool(v != "baseline_ref" and row["margin_auprc"] >= thr),
                    "auprc_by_k": {kk: x["margin_auprc"] for kk, x in vm["by_k"].items()},
                    "metrics_file": f"screen/{v}/val_metrics.json"}
    winners = [v for v in cands if cands[v]["beats_baseline_by_min_gain"]]
    if winners:
        w = max(winners, key=lambda v: (cands[v]["margin_auprc"], cands[v]["mean_val_sensitivity"]))
        flags, pool = (combo["flags"], combo["neg_pool_ratio"]) if w == "combo" else variant_recipe(w, cfg)
        sel = {"improved": True, "winner": w, "chosen_flags": flags, "chosen_pool": pool, "chosen_k": cands[w]["best_k"],
               "recipe_used_for_final": f"{w}: retrain with flags {flags}, neg_pool_ratio {pool}"}
    else:
        sel = {"improved": False, "winner": "baseline_ref", "chosen_flags": None, "chosen_pool": None, "chosen_k": base_k,
               "recipe_used_for_final": "v3 recipe unchanged (v3 models of results/official_v3/base copied), causal smoothing only"}
    sel.update(rule=(f"metric = validation-stream AUPRC of the logit margin at the best k in {v4['smooth_k_grid']} "
                     f"(108,523 windows, 14 validation patients); tie-break mean validation sensitivity at 1/2/3 FA/24h; "
                     f"a variant replaces the baseline only if metric >= {1 + v4['min_rel_gain']:.2f} x baseline"),
               min_rel_gain=v4["min_rel_gain"], baseline_threshold_auprc=thr, helpers=helpers, combo=combo,
               candidates=cands,
               caveat="the same 14 validation patients drive early stopping and variant choice (at most 5 candidates); "
                      "screening used seed 0 and `ours` only; baseline_ref sd comes from MC 20, variants from MC 5 (affects only the tie-break)")
    pipeline._json_dump(P("screen", "selection.json"), sel)
    mark_done("S2", winner=sel["winner"], improved=sel["improved"], chosen_k=sel["chosen_k"])
    cs = ", ".join("%s: %.4f (k=%d)" % (v, x["margin_auprc"], x["best_k"]) for v, x in cands.items())
    note(f"S2 done: chosen detector config = {sel['recipe_used_for_final']}; chosen smoothing k={sel['chosen_k']}; improved={sel['improved']}. "
         f"Why: validation margin AUPRC {{{cs}}}, needed >= {thr:.4f} (baseline x {1 + v4['min_rel_gain']:.2f}). "
         f"File results/official_v4/screen/selection.json.")

def unit_S3(args) -> None:
    import torch
    import main as pipeline
    c = get_context()
    cfg = c["cfg"]
    sel = json.load(open(P("screen", "selection.json"), encoding="utf-8"))
    device = torch.device(args.device)
    n_mc = cfg["uncertainty"]["mc_samples"]
    summ = {}
    for seed in args.seeds:
        sd = P("base", f"seed{seed}")
        os.makedirs(sd, exist_ok=True)
        for base in ("ours", "fixed_late_fusion"):
            nm = lambda k, e: os.path.join(sd, f"partial_official_{k}_{base}.{e}")
            mname = "ours_no_tta" if base == "ours" else base
            outj = os.path.join(sd, f"partial_official_{mname}.json")
            if os.path.exists(outj):
                continue
            if not os.path.exists(nm("model", "pt")):
                if not sel["improved"]:
                    for k, e in (("model", "pt"), ("train", "json"), ("frozen", "pkl")):
                        shutil.copy2(os.path.join(V3, "base", f"seed{seed}", f"partial_official_{k}_{base}.{e}"), nm(k, e))
                    log(f"S3 seed {seed} {base}: copied v3 model and frozen logits (no variant improved)")
                elif seed == 0 and base == "ours":
                    w = sel["winner"]
                    shutil.copy2(P("screen", w, "model.pt"), nm("model", "pt"))
                    shutil.copy2(P("screen", w, "train.json"), nm("train", "json"))
                    log(f"S3 seed 0 ours: reused screening model of {w}")
                else:
                    train_one(c, base, seed, sel["chosen_flags"], sel["chosen_pool"], nm("model", "pt"), nm("train", "json"),
                              os.path.join(sd, f"partial_official_trainckpt_{base}.pt"), device)
            if not os.path.exists(nm("frozen", "pkl")):
                m = load_model(seed, base, device)
                t0 = time.time()
                fr = {"val": pipeline.frozen_pass(m, c["val"], c["val_idx"], c["dcfg"], c["stride"], n_mc, device),
                      "test": pipeline.frozen_pass(m, c["test"], c["test_idx"], c["dcfg"], c["stride"], n_mc, device)}
                pipeline._pickle_dump(nm("frozen", "pkl"), fr)
                log(f"S3 seed {seed} {base}: frozen val+test pass {time.time() - t0:.0f}s")
                del m, fr
                torch.cuda.empty_cache()
            fz = load_frozen(seed, base)
            r = pipeline.score_method(fz["lg_val"], fz["sd_val"], fz["lg_test"], fz["sd_test"], c["val_idx"], c["test_idx"],
                                      cfg, None, True)
            r["smooth_k"] = sel["chosen_k"]
            pipeline._json_dump(outj, r)
            ops, wm = r["ops"], r["window"]
            note(f"S3 seed {seed} {base} done (k={sel['chosen_k']}, recipe {sel['winner']}): test sens@1/2/3 FA/24h = "
                 f"{ops[1.0]['test']['sensitivity']:.3f}/{ops[2.0]['test']['sensitivity']:.3f}/{ops[3.0]['test']['sensitivity']:.3f} at FA/24h "
                 f"{ops[1.0]['test']['fa_per_24h']:.2f}/{ops[2.0]['test']['fa_per_24h']:.2f}/{ops[3.0]['test']['fa_per_24h']:.2f}; "
                 f"AUPRC {wm['auprc']:.4f}, AUROC {wm['auroc']:.4f}; file {os.path.relpath(outj, ROOT)}. Command: python code/run_v4.py --units S3")
    rows = {}
    for base, mname in (("ours", "ours_no_tta"), ("fixed_late_fusion", "fixed_late_fusion")):
        for ver, root in (("v4", OUT), ("v3", V3)):
            rs = [json.load(open(os.path.join(root, "base", f"seed{s}", f"partial_official_{mname}.json"), encoding="utf-8"))
                  for s in args.seeds]
            rows[f"{base}_{ver}"] = {
                "auprc_per_seed": [r["window"]["auprc"] for r in rs], "auroc_per_seed": [r["window"]["auroc"] for r in rs],
                "auprc_mean": float(np.mean([r["window"]["auprc"] for r in rs])),
                "sens_mean_by_budget": {b: float(np.mean([r["ops"][b]["test"]["sensitivity"] for r in rs])) for b in rs[0]["ops"]},
                "fa_mean_by_budget": {b: float(np.mean([r["ops"][b]["test"]["fa_per_24h"] for r in rs])) for b in rs[0]["ops"]}}
    pipeline._json_dump(P("base", "summary_v4_base.json"), {"chosen_k": sel["chosen_k"], "winner": sel["winner"], "rows": rows,
                        "note": "v3 rows read from results/official_v3/base (unsmoothed, v3 recipe); v4 rows use the chosen recipe and k"})
    for key, r in rows.items():
        note(f"S3 summary {key}: sens@1/2/3 = " + "/".join(f"{r['sens_mean_by_budget'][b]:.3f}" for b in r["sens_mean_by_budget"]) +
             " at FA/24h " + "/".join(f"{r['fa_mean_by_budget'][b]:.2f}" for b in r["fa_mean_by_budget"]) + f"; AUPRC {r['auprc_mean']:.4f} (mean of seeds {args.seeds})")
    mark_done("S3", seeds=args.seeds)


UNITS = {"S0": unit_S0, "U1": unit_U1, "S1": unit_S1, "S2": unit_S2, "S3": unit_S3, "U2": unit_U2, "U4": unit_U4,
         "U6": unit_U6, "U7": unit_U7, "U8": unit_U8, "U9": unit_U9}


def status() -> None:
    for u in ORDER:
        print(u, "done" if os.path.exists(done_path(u)) else "pending")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--units", default=None)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="smoke mode for TTA units: few subjects, output in _smoke")
    args = ap.parse_args(argv)
    args.seeds = [int(s) for s in args.seeds.split(",") if s != ""]
    if args.status:
        status()
        return 0
    todo = args.units.split(",") if args.units else ORDER
    for u in todo:
        if u not in UNITS:
            log(f"{u}: not implemented yet")
            continue
        if os.path.exists(done_path(u)) and not args.smoke:
            log(f"{u}: skipped (done)")
            continue
        t0 = time.time()
        log(f"{u}: start")
        UNITS[u](args)
        log(f"{u}: finished in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


