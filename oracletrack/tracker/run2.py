"""Run the Phase 2 tracker over a split from cached detections, evaluate, and store one run directory:
results/phase2/<exp>/<dataset>/<name>/{config.json, metrics.json[, breakdown.json, switch_types.json], raw/}."""
from __future__ import annotations

import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from oracletrack.utils import ROOT, write_json

P2 = ROOT / "results" / "phase2"
ORACLE_FIELDS = ("assoc", "pos")


def needs_oracle(cfg):
    return cfg.assoc != "base" or cfg.pos != "model" or cfg.cam.startswith("oracle")


def track_split(dataset, split, tag, cfg, out_dir, seqs=None, predictor_factory=None):
    from oracletrack.data.convert import list_seqs
    from oracletrack.tracker.base2 import BaseTracker
    from oracletrack.tracker.oracle import SeqOracle, cmc_path
    from oracletrack.tracker.run import iter_frames, write_result
    t, n = 0.0, 0
    for seq in (seqs or list_seqs(dataset, split)):
        meta, frames = iter_frames(dataset, split, seq, tag, min_conf=cfg.det_low if cfg.second_pass else cfg.det_high)
        orc = SeqOracle(dataset, split, seq, "image" if cfg.cam == "oracle_image" else "none") if needs_oracle(cfg) else None
        warp = np.load(cmc_path(dataset, split, seq, "image")) if cfg.cam == "image" else None
        pred = predictor_factory(dataset, split, seq, meta) if predictor_factory else None
        trk, out = None, []
        for f, box, conf, cls, feat in frames:
            if trk is None:
                trk = BaseTracker(cfg, feat.shape[1], orc, warp, pred)
            t0 = time.perf_counter()
            r = trk.update(f, box, conf, cls, feat)
            t += time.perf_counter() - t0; n += 1
            out.append((f, r))
        write_result(Path(out_dir) / f"{seq}.txt", out)
    return dict(frames=n, track_ms=1e3 * t / max(n, 1), track_fps=n / max(t, 1e-9))


def run_one(job):
    """job: exp, name, dataset, split, tag, cfg (dict of BaseCfg fields), extras (list of "breakdown"/"switch"),
    keep_raw, predictor (optional "module:function" returning a predictor factory, plus predictor_args)."""
    import torch
    torch.set_num_threads(1)
    from oracletrack.eval.mot_eval import evaluate
    from oracletrack.tracker.base2 import BaseCfg
    out = P2 / job["exp"] / job["dataset"] / job["name"]
    extras = job.get("extras", [])
    done = (out / "metrics.json").exists() and all((out / f"{e}.json").exists() for e in extras)
    if done and not job.get("force"):
        return job, json.loads((out / "metrics.json").read_text())
    cfg = BaseCfg(**job["cfg"])
    pf = None
    if job.get("predictor"):
        import importlib
        mod, fn = job["predictor"].split(":")
        pf = getattr(importlib.import_module(mod), fn)(**job.get("predictor_args", {}))
    timing = track_split(job["dataset"], job["split"], job["tag"], cfg, out / "raw", job.get("seqs"), pf)
    m = evaluate(job["dataset"], job["split"], out / "raw", cores=1, seqs=job.get("seqs"))
    m["timing"] = timing
    write_json(out / "config.json", dict({k: v for k, v in job.items() if k != "cfg"}, cfg=cfg.to_dict()))
    if "breakdown" in extras:
        from oracletrack.eval.breakdown import breakdown
        write_json(out / "breakdown.json", breakdown(job["dataset"], job["split"], out / "raw", job.get("seqs")))
    if "switch" in extras:
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        from phase2_switch_types import switch_types
        write_json(out / "switch.json", switch_types(job["dataset"], out / "raw", job["split"]))
    write_json(out / "metrics.json", m)
    if not job.get("keep_raw", True):
        shutil.rmtree(out / "raw")
    return job, m


def run_many(jobs, workers=30, quiet=False):
    res = {}
    with ProcessPoolExecutor(workers) as ex:
        for fu in as_completed([ex.submit(run_one, j) for j in jobs]):
            j, m = fu.result(); o = m["overall"]
            res[(j["exp"], j["dataset"], j["name"])] = m
            if not quiet:
                print(f"{j['exp']:22s} {j['dataset']:9s} {j['name']:28s} HOTA {o['HOTA']:.2f} DetA {o['DetA']:.2f} AssA {o['AssA']:.2f} "
                      f"IDF1 {o['IDF1']:.2f} MOTA {o['MOTA']:.2f} IDSW {o['IDSW']}", flush=True)
    return res
