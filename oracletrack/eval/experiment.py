"""One tracking run = track a split from cached detections, evaluate with TrackEval, store everything under
results/<experiment>/<run_id>/ : config.json, run_info.json, raw/<seq>.txt, metrics.json, timing.json."""
from __future__ import annotations

import itertools
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from oracletrack.utils import ROOT, run_info, write_json

RESULTS = ROOT / "results"
GCN_METHODS = {"gcn", "raw", "proj"}
GCN_GRID = dict(birth_thresh=[0.3, 0.4, 0.5], det_rel=["low", "mid", "birth"], mu=[0.25, 0.5, 0.75])


def gcn_grid_params(birth_thresh, det_rel, mu):
    det = {"low": 0.1, "mid": 0.25, "birth": birth_thresh}[det_rel]
    return dict(birth_thresh=birth_thresh, det_thresh=min(det, birth_thresh), mu=mu)


def run_one(spec: dict) -> dict:
    """spec: exp, run_id, method (gcn|raw|proj|sort|bytetrack|...), dataset, split, tag, params, model (path),
    keep_raw (bool), seqs (optional list), force (bool)."""
    import torch
    torch.set_num_threads(int(spec.get("threads", 1)))
    from oracletrack.eval.mot_eval import evaluate
    out = RESULTS / spec["exp"] / spec["run_id"]
    mpath = out / "metrics.json"
    if mpath.exists() and not spec.get("force"):
        return json.loads(mpath.read_text())
    raw = out / "raw"
    if raw.exists():
        shutil.rmtree(raw)
    method, params = spec["method"], dict(spec.get("params") or {})
    if method in GCN_METHODS:
        from oracletrack.graph.model import load_model
        from oracletrack.tracker.gcn_tracker import TrackerCfg
        from oracletrack.tracker.run import run_gcn
        dev = spec.get("device", "cpu")
        model = load_model(spec["model"], dev) if spec.get("model") else None
        base = dict(model.extra.get("train_cfg", {}).get("tracker", {})) if model is not None else {}
        if model is not None:
            base["graph_mode"] = model.extra["train_cfg"].get("graph_mode", "joint")
        base.update(params); base["embed"] = {"gcn": "gcn"}.get(method, method); base["device"] = dev
        cfg = TrackerCfg(**base)
        timing = run_gcn(spec["dataset"], spec["split"], spec["tag"], model, cfg, raw, spec.get("seqs"))
        resolved = cfg.to_dict()
    else:
        from baselines.run import run_baseline
        timing = run_baseline(spec["dataset"], spec["split"], spec["tag"], method, params, raw, spec.get("seqs"))
        resolved = params
    metrics = evaluate(spec["dataset"], spec["split"], raw, root=None, cores=int(spec.get("eval_cores", 4)), seqs=spec.get("seqs"))
    info = run_info(dict(spec, resolved_params=resolved), spec.get("seed"))
    write_json(out / "config.json", dict(spec, resolved_params=resolved))
    write_json(out / "run_info.json", info)
    write_json(out / "timing.json", timing)
    metrics["track_fps"] = timing["track_fps"]; metrics["spec"] = dict(spec, resolved_params=resolved)
    write_json(mpath, metrics)
    if not spec.get("keep_raw", True):
        shutil.rmtree(raw)
    return metrics


def run_many(specs, workers=8, label=""):
    res = {}
    if workers <= 1:
        for s in specs:
            res[s["run_id"]] = run_one(s)
        return res
    with ProcessPoolExecutor(workers) as ex:
        fut = {ex.submit(run_one, s): s for s in specs}
        for i, f in enumerate(as_completed(fut)):
            s = fut[f]; res[s["run_id"]] = f.result()
            o = res[s["run_id"]]["overall"]
            print(f"[{label} {i + 1}/{len(specs)}] {s['run_id']}: HOTA {o['HOTA']:.2f} MOTA {o['MOTA']:.2f} IDF1 {o['IDF1']:.2f}", flush=True)
    return res


def tune(method, dataset, split, tag, model=None, workers=9, name=None, grid=None, fixed=None, device="cpu"):
    """Grid search on the validation split (27 configurations for every method). Selection criterion: HOTA.
    Writes results/tuning/<dataset>/<name>/{grid.json, best.json} and returns the best parameters."""
    name = name or method
    if method in GCN_METHODS:
        grid = grid or GCN_GRID
        combos = [gcn_grid_params(*v) for v in itertools.product(*grid.values())] if grid is GCN_GRID else \
            [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
    else:
        from baselines.run import GRIDS
        grid = grid or GRIDS[method]
        combos = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
    specs = []
    for i, p in enumerate(combos):
        p = dict(fixed or {}, **p)
        specs.append(dict(exp=f"tuning/{dataset}/{name}", run_id=f"g{i:02d}", method=method, dataset=dataset, split=split, tag=tag,
                          params=p, model=model, keep_raw=False, device=device))
    res = run_many(specs, workers, label=f"tune {name}")
    rows = [dict(run_id=s["run_id"], params=s["params"], **{k: res[s["run_id"]]["overall"][k] for k in ["HOTA", "MOTA", "IDF1", "AssA", "DetA", "IDSW"]})
            for s in specs]
    best = max(rows, key=lambda r: r["HOTA"])
    out = RESULTS / "tuning" / dataset / name
    write_json(out / "grid.json", dict(method=method, dataset=dataset, split=split, grid=grid, rows=rows))
    write_json(out / "best.json", dict(method=method, dataset=dataset, tuned_on=split, criterion="HOTA", params=best["params"], val=best))
    return best["params"]


def best_params(dataset, name):
    return json.loads((RESULTS / "tuning" / dataset / name / "best.json").read_text())["params"]
