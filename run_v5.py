"""
run_v5.py - resumable driver for results/official_v5/ (revision v5, part 1). Reuses run_v4.py (not edited) by
re-pointing its path helper: design/cache/screen files are read from results/official_v4 (read-only), everything
else is written to results/official_v5. v4 seeds 0-2 artifacts (trained models, frozen logits, background-only TTA
logits, base method JSONs) are hard-linked (no copy, v4 files untouched); seeds 3 and 4 are trained and run here.
Nothing is re-selected on test: veto and TTA designs and the detector recipe/smoothing k are the v4 validation choices.

Units (a finished unit writes units/<unit>.done.json and is skipped on restart; long loops checkpoint per file)
  S0     layout, hard links of v4 seed 0-2 artifacts, hash guard of v2..v4 + summaries
  B3,B4  train ours + fixed_late_fusion (v4 recipe), frozen pass, base scoring for seeds 3, 4
  T3,T4  background-only TTA passes (val+test, per-patient checkpoints) for seeds 3, 4
  U7     method files (7 methods) for seeds 0..4 in results/official_v5/seed*/ (same code path for all seeds)
  REPRO  v5 re-scoring of seeds 0-2 against the v4 method files
  U8     significance over the 5 seeds (significance_v4.run, unchanged statistics)
  E      SzCORE-style event metrics + per-seizure rows per seed (events/seed*.json)
  TY     by seizure type and detection delay (types/, delay/)
  H      look-ahead H sensitivity per seed (sens_H/), HSUM its summary
  GUARD  re-hash v2..v4 and compare with S0
Usage: python code/run_v5.py --status | [--units S0,B3,...] [--device cuda]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np

import run_v4 as r4
import analyses_v5 as an

ROOT = r4.ROOT
V4 = r4.OUT
V5 = os.path.join(ROOT, "results", "official_v5")
PROGRESS = os.path.join(ROOT, ".agents", "tasks", "real-run", "progress_v5.md")
ALL_SEEDS = [0, 1, 2, 3, 4]
NEW_SEEDS = [3, 4]
H_GRID = [10, 20, 30, 60]
ORDER = ["S0", "B3", "B4", "T3", "T4", "U7", "REPRO", "U8", "E", "TY", "H", "HSUM", "GUARD"]
BUDGETS = [1.0, 2.0, 3.0]


def P5(*a):
    """v4 design/cache/screen are read from official_v4; everything else is under official_v5."""
    root = V4 if a and a[0] in ("cache", "design", "screen") else V5
    return os.path.join(root, *a)


r4.P = P5
r4.CONFIG = os.path.join(ROOT, "configs", "experiment_config_v5.yaml")
r4.PROGRESS = PROGRESS
log, note = r4.log, r4.note
P = P5


def jd(path, obj):
    import main as pipeline
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pipeline._json_dump(path, obj)


def jl(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
def hash_tree() -> dict:
    out = {}
    files = []
    for d in ("official_v2", "official_v3", "official_v4"):
        for dp, _, fs in os.walk(os.path.join(ROOT, "results", d)):
            files += [os.path.join(dp, f) for f in fs]
    files += glob.glob(os.path.join(ROOT, "results", "summary_measured*.md"))
    files += [f for f in glob.glob(os.path.join(ROOT, "code", "*.py")) if os.path.basename(f) not in
              ("run_v5.py", "analyses_v5.py", "_probe_v5.py", "significance_v5.py", "make_summary_v5.py")]
    for f in sorted(files):
        st = os.stat(f)
        out[os.path.relpath(f, ROOT)] = {"size": st.st_size, "sha256": r4.sha256(f)}
    return out


def link_or_copy(src: str, dst: str) -> None:
    if os.path.exists(dst):
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def unit_S0(args):
    for d in ("units", "base", "events", "types", "delay", "sens_H", "logs", "plots"):
        os.makedirs(P(d), exist_ok=True)
    n = 0
    for s in (0, 1, 2):
        for f in glob.glob(os.path.join(V4, "base", f"seed{s}", "partial_official_*")):
            if "trainckpt" in f:
                continue
            link_or_copy(f, P("base", f"seed{s}", os.path.basename(f)))
            n += 1
        for fn in ("tta_bg_logits.pkl", "tta_bg_done.json"):
            link_or_copy(os.path.join(V4, f"seed{s}", fn), P(f"seed{s}", fn))
            n += 1
    if not os.path.exists(P("guard_hashes.json")):
        jd(P("guard_hashes.json"), hash_tree())
    r4.mark_done("S0")
    note(f"S0 done: layout under results/official_v5, {n} v4 seed 0-2 artifacts hard-linked (v4 files untouched), "
         f"guard hashes of results/official_v2..v4, summary_measured*.md and code/*.py in guard_hashes.json. Command: python code/run_v5.py --units S0")


def unit_GUARD(args):
    old = jl(P("guard_hashes.json"))
    new = hash_tree()
    bad = [k for k in old if k not in new or new[k]["sha256"] != old[k]["sha256"]]
    jd(P("guard_check.json"), {"checked": len(old), "changed": bad})
    if bad:
        note(f"GUARD FAILED: {len(bad)} v2-v4 files changed: {bad[:5]}")
        raise SystemExit("guard failed")
    r4.mark_done("GUARD")
    note(f"GUARD done: {len(old)} v2-v4 files (results official_v2..v4, summaries, code/*.py) unchanged (sha256).")


# ---------------------------------------------------------------------------
def unit_B(seed: int, args):
    import torch
    import main as pipeline
    c = r4.get_context()
    cfg = c["cfg"]
    sel = jl(P("screen", "selection.json"))
    assert sel["improved"], "v4 selection unexpectedly not improved"
    device = torch.device(args.device)
    n_mc = cfg["uncertainty"]["mc_samples"]
    sd = P("base", f"seed{seed}")
    os.makedirs(sd, exist_ok=True)
    for base in ("ours", "fixed_late_fusion"):
        nm = lambda k, e: os.path.join(sd, f"partial_official_{k}_{base}.{e}")
        mname = "ours_no_tta" if base == "ours" else base
        outj = os.path.join(sd, f"partial_official_{mname}.json")
        if os.path.exists(outj):
            continue
        t0 = time.time()
        if not os.path.exists(nm("model", "pt")):
            r4.train_one(c, base, seed, sel["chosen_flags"], sel["chosen_pool"], nm("model", "pt"), nm("train", "json"),
                         os.path.join(sd, f"partial_official_trainckpt_{base}.pt"), device)
        if not os.path.exists(nm("frozen", "pkl")):
            m = r4.load_model(seed, base, device)
            fr = {"val": pipeline.frozen_pass(m, c["val"], c["val_idx"], c["dcfg"], c["stride"], n_mc, device),
                  "test": pipeline.frozen_pass(m, c["test"], c["test_idx"], c["dcfg"], c["stride"], n_mc, device)}
            pipeline._pickle_dump(nm("frozen", "pkl"), fr)
            log(f"B{seed} {base}: frozen pass done")
            del m, fr
            torch.cuda.empty_cache()
        fz = r4.load_frozen(seed, base)
        r = pipeline.score_method(fz["lg_val"], fz["sd_val"], fz["lg_test"], fz["sd_test"], c["val_idx"], c["test_idx"],
                                  cfg, None, True)
        r["smooth_k"] = sel["chosen_k"]
        pipeline._json_dump(outj, r)
        ops, wm = r["ops"], r["window"]
        note(f"B seed {seed} {base} done (k={sel['chosen_k']}, recipe {sel['winner']}): test sens@1/2/3 FA/24h = "
             f"{ops[1.0]['test']['sensitivity']:.3f}/{ops[2.0]['test']['sensitivity']:.3f}/{ops[3.0]['test']['sensitivity']:.3f} at FA/24h "
             f"{ops[1.0]['test']['fa_per_24h']:.2f}/{ops[2.0]['test']['fa_per_24h']:.2f}/{ops[3.0]['test']['fa_per_24h']:.2f}; "
             f"AUPRC {wm['auprc']:.4f}, AUROC {wm['auroc']:.4f}; file {os.path.relpath(outj, ROOT)} ({time.time() - t0:.0f}s). "
             f"Command: python code/run_v5.py --units B{seed}")
    r4.mark_done(f"B{seed}", seed=seed)


def unit_T(seed: int, args):
    import torch
    import main as pipeline
    c = r4.get_context()
    cfg = c["cfg"]
    best = jl(P("design", "tta_design.json"))["best"]
    tc = r4.bg_config(cfg, best)
    device = torch.device(args.device)
    sd = P(f"seed{seed}")
    final = os.path.join(sd, "tta_bg_logits.pkl")
    if not os.path.exists(final):
        model = r4.load_model(seed, "ours", device)
        res, stats = {}, {}
        for k in ("val", "test"):
            t0 = time.time()
            lg, st, pp = r4.tta_pass_ckpt(model, c[k], c[f"{k}_idx"], c["dcfg"], c["stride"], tc, device,
                                          os.path.join(sd, "tta_bg", k))
            res[k], stats[k] = lg, st
            stats[k]["per_patient"] = pp
            log(f"T{seed} {k}: {({a: b for a, b in st.items() if a != 'per_patient'})} ({time.time() - t0:.0f}s)")
        pipeline._pickle_dump(final, {"val": res["val"], "test": res["test"], "stats": stats, "params": best})
        pipeline._json_dump(os.path.join(sd, "tta_bg_done.json"), {"seed": seed, "params": best, "stats": stats})
        st = stats["test"]
        note(f"T seed {seed} done: test stats n_pos={st['n_pos']}, n_neg={st['n_neg']}, neg precision={st['neg_pseudo_precision']}, "
             f"updates {st['n_updates']}/{st['n_chunks']}, resets {st['n_resets']}, max drift {st['max_drift']:.3f}. "
             f"Command: python code/run_v5.py --units T{seed}")
    r4.mark_done(f"T{seed}", seed=seed)


# ---------------------------------------------------------------------------
def unit_U7(args):
    class A:
        pass
    a = A()
    a.seeds = args.seeds
    a.device = args.device
    r4.unit_U7(a)
    if args.seeds != ALL_SEEDS and os.path.exists(r4.done_path("U7")):
        os.remove(r4.done_path("U7"))     # partial run (testing seeds 0-2 while seeds 3-4 train)


def unit_REPRO(args):
    out = {}
    worst = 0.0
    for s in (0, 1, 2):
        for m in r4.METHODS_V4:
            f4, f5 = os.path.join(V4, f"seed{s}", f"method_{m}.json"), P(f"seed{s}", f"method_{m}.json")
            if not (os.path.exists(f4) and os.path.exists(f5)):
                out[f"seed{s}/{m}"] = "missing"
                continue
            a, b = jl(f4), jl(f5)
            diffs = []
            for bud in a["ops"]:
                for key in ("sensitivity", "fa_per_24h", "n_detected", "n_false_alarms"):
                    diffs.append(abs(a["ops"][bud]["test"][key] - b["ops"][bud]["test"][key]))
                diffs.append(abs(a["ops"][bud]["val"]["threshold"] - b["ops"][bud]["val"]["threshold"]))
            diffs += [abs(a["window"]["auprc"] - b["window"]["auprc"]), abs(a["window"]["auroc"] - b["window"]["auroc"])]
            out[f"seed{s}/{m}"] = {"max_abs_diff": float(max(diffs)),
                                   "same_file": os.path.samefile(f4, f5) if os.path.exists(f5) else False}
            worst = max(worst, max(diffs))
    out["worst_abs_diff"] = worst
    out["reproducible"] = bool(worst < 1e-9)
    out["scope"] = ("v5 re-scoring (calibration, veto, thresholds, operating points, TTA logits scoring) from the v4 frozen "
                    "logits and v4 TTA logits. Network training itself is not re-run for seeds 0-2.")
    jd(P("repro_check.json"), out)
    r4.mark_done("REPRO")
    note(f"REPRO done: v5 re-scoring of seeds 0-2 vs v4 method files, worst abs diff {worst:.3g}, reproducible={out['reproducible']} (repro_check.json).")
    if not out["reproducible"]:
        raise SystemExit("seeds 0-2 not reproducible")


def unit_U8(args):
    if not os.path.exists(r4.done_path("U7")):
        raise SystemExit("U8 needs U7")
    import significance_v4
    import main as pipeline
    res = significance_v4.run(V5, ALL_SEEDS, 2000)
    pipeline._json_dump(P("significance_v5.json"), res)
    with open(P("significance_v5.md"), "w", encoding="utf-8") as f:
        f.write(significance_v4.to_markdown(res).replace("v4", "v5") + "\n")
    r4.mark_done("U8")
    note(f"U8 done: significance_v5.json/.md over seeds {ALL_SEEDS} ({len(res['comparisons'])} comparisons; same tests as v4: patient bootstrap 2000, Wilcoxon, Holm).")


# ---------------------------------------------------------------------------
_CACHE = {}


def common():
    import main as pipeline
    if "c" not in _CACHE:
        c = r4.get_context()
        _CACHE.update(c=c, g=jl(P("design", "veto_design.json"))["chosen"],
                      vv=pipeline._pickle_load(P("cache", "veto_inputs_val.pkl")),
                      vt=pipeline._pickle_load(P("cache", "veto_inputs_test.pkl")))
        _CACHE["events_map"] = an.load_events_map(c["proot"], [ix.meta.get("run") for ix in c["test_idx"]])
    return _CACHE


def unit_E(args):
    k = common()
    c, g, cfg = k["c"], k["g"], k["c"]["cfg"]
    for s in args.seeds:
        path = P("events", f"seed{s}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        packs = an.build_packs(s, c, g, k["vv"], k["vt"])
        out = {}
        for m in an.METHODS:
            pk = packs[m]
            ops = r4.val_operating(r4.with_starts(c["val_idx"], pk["vstarts"]), pk["val"], cfg)
            out[m] = {}
            for b in BUDGETS:
                ev = an.event_counts(c["test_idx"], pk["tstarts"], pk["test"], ops[b]["threshold"], cfg, k["events_map"])
                ev["H_s"] = pk["H"]
                ev["val_operating"] = ops[b]
                out[m][str(b)] = ev
        jd(path, out)
        b1 = out["base"]["1.0"]["pooled"]
        v1 = out["veto_only"]["1.0"]["pooled"]
        note(f"E seed {s} done: SzCORE-style events @1 FA/24h budget: base sens {b1['sensitivity']:.3f} prec {b1['precision']:.3f} "
             f"F1 {b1['f1']:.3f} FP/day {b1['fp_per_day']:.2f}; veto_only sens {v1['sensitivity']:.3f} prec {v1['precision']:.3f} "
             f"F1 {v1['f1']:.3f} FP/day {v1['fp_per_day']:.2f} ({time.time() - t0:.0f}s); file events/seed{s}.json")
    if args.seeds == ALL_SEEDS:
        r4.mark_done("E")


def load_events():
    return {s: jl(P("events", f"seed{s}.json")) for s in ALL_SEEDS}


def unit_TY(args):
    k = common()
    ev = load_events()
    # consistency with the v4-style method files: same detections / false alarms
    chk = []
    for s in ALL_SEEDS:
        for m in an.METHODS:
            mf = jl(P(f"seed{s}", f"method_{m}.json"))
            for b in ("1.0", "2.0", "3.0"):
                t = mf["ops"][b]["test"]
                e = ev[s][m][b]["pooled"]
                chk.append(abs(t["n_detected"] - e["n_det"]) + abs(t["n_false_alarms"] - e["n_fp"]))
    jd(P("types", "consistency_with_method_files.json"), {"max_abs_count_diff": int(max(chk)), "n_checked": len(chk)})
    if max(chk) != 0:
        raise SystemExit(f"event counts differ from method files (max diff {max(chk)})")
    g = k["g"]
    ev_s = an.summarize_events(ev, ALL_SEEDS)
    jd(P("events", "events_summary.json"), {"seeds": ALL_SEEDS, "definition": {
        "alarm": "event; detection if an alarm lies in [onset-30 s, offset+60 s]; 5 min refractory",
        "precision": "alarms inside a tolerance window / all alarms", "f1": "2PR/(P+R) pooled",
        "fp_per_day": "false alarms / total recorded days of the test records",
        "fa_per_24h_nonictal": "v4 definition: false alarms per 24 h of non-ictal time",
        "threshold": "validation-chosen threshold for FA budgets 1/2/3 per 24 h"}, "summary": ev_s})
    ty = an.summarize_types(ev, ALL_SEEDS)
    jd(P("types", "types_summary.json"), ty)
    dl = an.summarize_delay(ev, ALL_SEEDS, float(g["horizon_s"]))
    jd(P("delay", "delay_summary.json"), dl)
    note(f"TY done: seizure types n={ty['n_per_type']} (unique {ty['n_unique']} of {ty['n_records']} rows), delay summary for "
         f"{len(dl) - 2} methods; files types/types_summary.json, delay/delay_summary.json, events/events_summary.json.")
    r4.mark_done("TY")


# ---------------------------------------------------------------------------
def unit_H(args):
    import main as pipeline
    k = common()
    c, g, cfg = k["c"], k["g"], k["c"]["cfg"]
    cov = r4.coverage_lookup()
    for s in args.seeds:
        fz = {d: r4.load_frozen(s, d) for d in ("ours", "fixed_late_fusion")}
        cal = {d: r4.calibrated_scores(fz[d]["lg_val"], fz[d]["sd_val"], fz[d]["lg_test"], fz[d]["sd_test"], c["val_idx"], cfg) for d in fz}
        bres = {"ours": jl(os.path.join(P("base", f"seed{s}"), "partial_official_ours_no_tta.json")),
                "fixed_late_fusion": jl(os.path.join(P("base", f"seed{s}"), "partial_official_fixed_late_fusion.json"))}
        for d in fz:
            for H in H_GRID:
                path = P("sens_H", f"seed{s}_{d}_H{H}.json")
                if os.path.exists(path):
                    continue
                t0 = time.time()
                gh = {**g, "horizon_s": H}
                r = r4.score_veto_method(fz[d], cfg, c, gh, True, k["vv"], k["vt"], cal[d]["test"], bres[d]["ops"], cov)
                r["H"] = H
                jd(path, r)
                o = r["ops"]
                note(f"H seed {s} {d} H={H}s done: test sens@1/2/3 = {o[1.0]['test']['sensitivity']:.3f}/{o[2.0]['test']['sensitivity']:.3f}/"
                     f"{o[3.0]['test']['sensitivity']:.3f} at FA/24h {o[1.0]['test']['fa_per_24h']:.2f}/{o[2.0]['test']['fa_per_24h']:.2f}/"
                     f"{o[3.0]['test']['fa_per_24h']:.2f} ({time.time() - t0:.0f}s); file sens_H/{os.path.basename(path)}")
    if args.seeds == ALL_SEEDS:
        r4.mark_done("H")


def unit_HSUM(args):
    out = {"H_grid": H_GRID, "chosen_H_validation": jl(P("design", "veto_design.json"))["chosen"]["horizon_s"],
           "policy": "reported only; H is not re-selected. Other veto parameters fixed at the validation choice; thresholds re-picked on validation per H.",
           "detectors": {}}
    for d in ("ours", "fixed_late_fusion"):
        out["detectors"][d] = {}
        base = [jl(P(f"seed{s}", f"method_{'base' if d == 'ours' else 'fixed_late_fusion'}.json")) for s in ALL_SEEDS]
        for b in ("1.0", "2.0", "3.0"):
            out["detectors"][d].setdefault("base", {})[b] = {
                "sens": an._ms([r["ops"][b]["test"]["sensitivity"] for r in base]),
                "fa": an._ms([r["ops"][b]["test"]["fa_per_24h"] for r in base]),
                "median_latency_s": an._ms([r["ops"][b]["test"]["median_latency_s"] for r in base])}
        for H in H_GRID:
            rs = [jl(P("sens_H", f"seed{s}_{d}_H{H}.json")) for s in ALL_SEEDS]
            e = {}
            for b in ("1.0", "2.0", "3.0"):
                ve = [r["veto_effect_at_base_thresholds"][b] for r in rs]
                e[b] = {"sens": an._ms([r["ops"][b]["test"]["sensitivity"] for r in rs]),
                        "fa": an._ms([r["ops"][b]["test"]["fa_per_24h"] for r in rs]),
                        "median_latency_s": an._ms([r["ops"][b]["test"]["median_latency_s"] for r in rs]),
                        "at_base_threshold": {"fa_base": an._ms([x["fa_base"] for x in ve]), "fa_veto": an._ms([x["fa_veto"] for x in ve]),
                                              "fa_removed": an._ms([x["fa_removed"] for x in ve]),
                                              "fa_removed_pct": an._ms([100 * x["fa_removed"] / x["fa_base"] if x["fa_base"] else None for x in ve]),
                                              "detected_base": an._ms([x["detected_base"] for x in ve]),
                                              "detected_veto": an._ms([x["detected_veto"] for x in ve]),
                                              "detected_veto_no_delay": an._ms([x["detected_veto_no_delay"] for x in ve])}}
            out["detectors"][d][f"H{H}"] = e
    jd(P("sens_H", "sens_H_summary.json"), out)
    r4.mark_done("HSUM")
    note("HSUM done: sens_H/sens_H_summary.json (H 10/20/30/60 s, both detectors, 5 seeds, reported only).")


UNITS = {"S0": unit_S0, "B3": lambda a: unit_B(3, a), "B4": lambda a: unit_B(4, a), "T3": lambda a: unit_T(3, a),
         "T4": lambda a: unit_T(4, a), "U7": unit_U7, "REPRO": unit_REPRO, "U8": unit_U8, "E": unit_E, "TY": unit_TY,
         "H": unit_H, "HSUM": unit_HSUM, "GUARD": unit_GUARD}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--units", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args(argv)
    args.seeds = [int(x) for x in args.seeds.split(",")]
    if args.status:
        for u in ORDER:
            print(u, "done" if os.path.exists(r4.done_path(u)) else "pending")
        return 0
    for u in (args.units.split(",") if args.units else ORDER):
        if os.path.exists(r4.done_path(u)):
            log(f"{u}: skipped (done)")
            continue
        t0 = time.time()
        log(f"{u}: start")
        UNITS[u](args)
        log(f"{u}: finished in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

