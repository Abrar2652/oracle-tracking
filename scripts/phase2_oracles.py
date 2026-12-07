"""Phase 2, Step 1: headroom oracles on the tuning splits (CPU, cached detections).

Base = the no-GCN tracker of the first study with its tuned thresholds (results/tuning/<dataset>/raw/best.json)
and buffer 3. Every other row changes only what its name says; thresholds are not retuned.

Rows (b = track buffer in frames; inf = a track is never dropped)
  base           constant velocity, b=3
  E_b            constant velocity, b in {10, 30, inf}                       (longer buffer only)
  Cgt_b          + median ground-truth displacement as camera motion, b in {3, 10, 30, inf}
  Cimg_b         + image-registered camera motion (background pixels), b in {3, 10, 30, inf}
  B_b            ground-truth position for lost tracks, b in {3, 10, 30, inf}  (plan: D = B_10, B_30; B = B_inf)
  Ball_inf       ground-truth position for every track, b=inf
  A              ground-truth association

Output: results/phase2/oracles/<dataset>/<row>/{config.json, metrics.json, breakdown.json, raw/}
Usage: python scripts/phase2_oracles.py --datasets visdrone mot17 mot20 uavdt --workers 36
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

from pipeline import SPLITS  # noqa: E402
from oracletrack.eval.experiment import RESULTS, best_params  # noqa: E402
from oracletrack.tracker.oracle import INF_BUFFER, OracleCfg  # noqa: E402
from oracletrack.utils import write_json  # noqa: E402

BUF = {"3": 3, "10": 10, "30": 30, "inf": INF_BUFFER}


def rows():
    r = {"base": dict()}
    for b in ("10", "30", "inf"):
        r[f"E_{b}"] = dict(buffer=BUF[b])
    for b in BUF:
        r[f"Cgt_{b}"] = dict(buffer=BUF[b], cam="gt_median")
        r[f"Cimg_{b}"] = dict(buffer=BUF[b], cam="image")
        r[f"B_{b}"] = dict(buffer=BUF[b], pos="gt_lost")
    r["Ball_inf"] = dict(buffer=INF_BUFFER, pos="gt_all")
    r["A"] = dict(assoc="gt")
    return r


def track_split(dataset, split, tag, cfg: OracleCfg, out_dir, use_oracle=True):
    from oracletrack.data.convert import list_seqs
    from oracletrack.tracker.oracle import OracleTracker, SeqOracle
    from oracletrack.tracker.run import iter_frames, write_result
    for seq in list_seqs(dataset, split):
        meta, frames = iter_frames(dataset, split, seq, tag, min_conf=min(cfg.det_thresh, cfg.birth_thresh))
        orc = SeqOracle(dataset, split, seq, cfg.cam) if use_oracle else None
        trk, out = None, []
        for f, box, conf, cls, feat in frames:
            if trk is None:
                trk = OracleTracker(cfg, orc, feat.shape[1])
            out.append((f, trk.update(f, box, conf, cls, feat)))
        write_result(Path(out_dir) / f"{seq}.txt", out)


def run_one(job):
    import torch
    torch.set_num_threads(1)
    from oracletrack.eval.breakdown import breakdown
    from oracletrack.eval.mot_eval import evaluate
    dataset, name, over, tag = job
    split = SPLITS[dataset][1]
    out = RESULTS / "phase2" / "oracles" / dataset / name
    if (out / "breakdown.json").exists():
        return dataset, name, json.loads((out / "metrics.json").read_text())["overall"]
    cfg = OracleCfg(**dict(best_params(dataset, "raw"), **over))
    track_split(dataset, split, tag, cfg, out / "raw")
    m = evaluate(dataset, split, out / "raw", cores=1)
    write_json(out / "config.json", dict(dataset=dataset, split=split, tag=tag, row=name, cfg=cfg.to_dict()))
    write_json(out / "metrics.json", m)
    write_json(out / "breakdown.json", breakdown(dataset, split, out / "raw"))
    return dataset, name, m["overall"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["visdrone", "mot17", "mot20", "uavdt"]); ap.add_argument("--tag", default="yolo11s")
    ap.add_argument("--workers", type=int, default=36); ap.add_argument("--rows", nargs="+")
    a = ap.parse_args()
    jobs = [(d, n, o, a.tag) for d in a.datasets for n, o in rows().items() if not a.rows or n in a.rows]
    with ProcessPoolExecutor(a.workers) as ex:
        for fu in as_completed([ex.submit(run_one, j) for j in jobs]):
            d, n, o = fu.result()
            print(f"{d:9s} {n:9s} HOTA {o['HOTA']:.2f} AssA {o['AssA']:.2f} IDF1 {o['IDF1']:.2f} IDSW {o['IDSW']}", flush=True)
