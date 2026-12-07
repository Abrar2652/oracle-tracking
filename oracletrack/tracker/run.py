"""Run a tracker over the cached detections of a split and write internal-format results."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from oracletrack.data.convert import list_seqs
from oracletrack.detector.cache import load_cache
from oracletrack.tracker.gcn_tracker import GCNTracker, TrackerCfg
from oracletrack.train.stage2 import track_class_map


def iter_frames(dataset, split, seq, tag, min_conf=0.0):
    """Yields (frame, box, conf, cls, feat) for every frame, restricted to tracked classes (mapped to tracking ids)."""
    c = load_cache(dataset, split, seq, tag)
    cmap = track_class_map(dataset)
    wh = c["box"][:, 2:] - c["box"][:, :2]
    keep = np.isin(c["cls"], list(cmap)) & (c["conf"] >= min_conf) & (wh[:, 0] >= 1) & (wh[:, 1] >= 1)   # drop degenerate boxes
    fr, box, conf, feat = c["frame"][keep], c["box"][keep], c["conf"][keep], c["feat"][keep].astype(np.float32)
    cls = np.array([cmap[int(k)] for k in c["cls"][keep]], int)
    order = np.argsort(fr, kind="stable"); b = np.searchsorted(fr[order], np.arange(1, int(c["n_frames"]) + 2))
    meta = dict(n_frames=int(c["n_frames"]), wh=(int(c["width"]), int(c["height"])))
    def gen():
        for f in range(meta["n_frames"]):
            i = order[b[f]:b[f + 1]]
            yield f + 1, box[i], conf[i], cls[i], feat[i]
    return meta, gen()


def write_result(path: Path, rows: list):
    """rows: list of (frame, array[x1,y1,x2,y2,id,conf,cls])."""
    out = [np.column_stack([np.full(len(r), f), r[:, 4], r[:, 0], r[:, 1], r[:, 2] - r[:, 0], r[:, 3] - r[:, 1], r[:, 5], r[:, 6]])
           for f, r in rows if len(r)]
    a = np.concatenate(out) if out else np.zeros((0, 8))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, a, fmt=["%d", "%d", "%.2f", "%.2f", "%.2f", "%.2f", "%.4f", "%d"], delimiter=",")


def run_gcn(dataset, split, tag, model, cfg: TrackerCfg, out_dir, seqs=None):
    out_dir = Path(out_dir)
    tot = dict(frames=0, seconds=0.0, graph=0.0, gcn=0.0, assoc=0.0, nodes=0, recomputed=0, cache_nodes=0)
    per_frame = []
    for seq in (seqs or list_seqs(dataset, split)):
        meta, frames = iter_frames(dataset, split, seq, tag, min_conf=min(cfg.det_thresh, cfg.birth_thresh))
        trk = GCNTracker(model, cfg, meta["wh"])
        rows = []
        for f, box, conf, cls, feat in frames:
            t0 = time.perf_counter()
            r = trk.update(box, conf, cls, feat)
            dt = time.perf_counter() - t0
            tot["seconds"] += dt; per_frame.append((len(box), dt))
            rows.append((f, r))
        write_result(out_dir / f"{seq}.txt", rows)
        tot["frames"] += trk.t["frames"]; tot["nodes"] += trk.t["nodes"]
        for k in ("graph", "gcn", "assoc"):
            tot[k] += trk.t[k]
        tot["recomputed"] += trk.cache.n_recomputed; tot["cache_nodes"] += trk.cache.n_nodes
    n = max(tot["frames"], 1)
    pf = np.array(per_frame)
    return dict(frames=tot["frames"], track_fps=n / max(tot["seconds"], 1e-9), track_ms=1e3 * tot["seconds"] / n,
                graph_ms=1e3 * tot["graph"] / n, gcn_ms=1e3 * tot["gcn"] / n, assoc_ms=1e3 * tot["assoc"] / n,
                nodes_per_frame=tot["nodes"] / n, recompute_frac=tot["recomputed"] / max(tot["cache_nodes"], 1),
                per_frame=dict(n_det=pf[:, 0].astype(int).tolist(), ms=(1e3 * pf[:, 1]).round(4).tolist()))
