"""Phase 7: efficiency on named hardware.

- Detector time per frame at batch size 1 with GPU warm-up, over full sequences (preprocess + inference + NMS +
  feature pooling; image decoding from disk reported separately).
- Parameters and FLOPs of the detector and of the GCN, counted separately.
- Per-method association time comes from the main runs' timing.json (measured on one CPU thread); this script
  combines both into end-to-end FPS and bins association time by objects per frame.

Usage: python scripts/efficiency.py <dataset> --weights <best.pt> --device 0 [--max-frames 1500]
Output: results/efficiency/<dataset>/{detector.json, summary.json}
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from pipeline import SPLITS  # noqa: E402
from oracletrack.data.convert import image_path, list_seqs, load_meta  # noqa: E402
from oracletrack.detector.cache import FeatureDetector  # noqa: E402
from oracletrack.graph.model import load_model  # noqa: E402
from oracletrack.utils import hardware, write_json  # noqa: E402

RES = ROOT / "results"


def detector_timing(dataset, split, weights, device, max_frames):
    import cv2
    det = FeatureDetector(weights, device)
    seqs = list_seqs(dataset, split)
    m0 = load_meta(dataset, split, seqs[0])
    warm = cv2.imread(image_path(m0, 1))
    for _ in range(30):
        det([warm])
    t_read = t_det = 0.0; n = 0; pre = inf = post = 0.0
    per_seq = max(1, max_frames // len(seqs))
    for seq in seqs:
        m = load_meta(dataset, split, seq)
        for f in range(1, min(m["n_frames"], per_seq) + 1):
            t0 = time.perf_counter(); img = cv2.imread(image_path(m, f)); t1 = time.perf_counter()
            det([img]); torch.cuda.synchronize(); t2 = time.perf_counter()
            sp = det.model.predictor.results[0].speed if hasattr(det.model.predictor, "results") and det.model.predictor.results else None
            t_read += t1 - t0; t_det += t2 - t1; n += 1
    return dict(frames=n, detector_ms=1e3 * t_det / n, image_read_ms=1e3 * t_read / n, detector_fps=n / t_det, batch_size=1, warmup_frames=30)


def model_complexity(weights, gcn_path, nodes=100):
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops
    y = YOLO(weights)
    out = dict(detector_params=int(sum(p.numel() for p in y.model.parameters())), detector_gflops_640=float(get_flops(y.model, 640)))
    if gcn_path and Path(gcn_path).exists():
        m = load_model(gcn_path)
        out.update(gcn_params=m.n_params(), gcn_params_projection=sum(p.numel() for p in m.proj.parameters()),
                   gcn_params_gcn=sum(p.numel() for p in m.layers.parameters()))
        # FLOPs (multiply-adds) per frame for n nodes with k=8 neighbours: projection + per layer (dense linear + sparse aggregation)
        dims = [6 + m.cfg["app_dim"], *m.cfg["hidden"]]
        macs = nodes * m.cfg["raw_dim"] * m.cfg["app_dim"] + sum(nodes * dims[i] * dims[i + 1] + nodes * 9 * dims[i + 1] for i in range(len(dims) - 1))
        out.update(gcn_macs_per_frame=int(macs), gcn_macs_nodes=nodes)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset"); ap.add_argument("--weights", required=True); ap.add_argument("--device", default="0")
    ap.add_argument("--max-frames", type=int, default=1500)
    ap.add_argument("--retime", action="store_true", help="run every method again, one at a time, one CPU thread, and use those timings")
    a = ap.parse_args()
    if a.retime:      # the main runs are executed many at a time; their timings are contended. Repeat them alone.
        from oracletrack.eval.experiment import run_one
        for c in sorted((RES / "main" / a.dataset).glob("*/config.json")):
            rid = c.parent.name
            if rid.rsplit("_s", 1)[-1] in ("1", "2"):      # first seed is enough for timing
                continue
            spec = json.loads(c.read_text()); spec.pop("resolved_params", None)
            spec.update(exp=f"efficiency/{a.dataset}/runs", keep_raw=False, force=True, threads=1)
            m = run_one(spec)
            print("retimed", rid, round(m["track_fps"], 1), "fps; HOTA", round(m["overall"]["HOTA"], 2), flush=True)
    out = RES / "efficiency" / a.dataset
    split = SPLITS[a.dataset][2]
    det = detector_timing(a.dataset, split, a.weights, a.device, a.max_frames)
    cx = model_complexity(a.weights, RES / "models" / a.dataset / "S_s0" / "gcn.pt")
    write_json(out / "detector.json", dict(det, **cx, hardware=hardware(), split=split))
    rows = {}
    tdir = RES / "efficiency" / a.dataset / "runs"
    src = tdir if any(tdir.glob("*/timing.json")) else RES / "main" / a.dataset
    for t in sorted(src.glob("*/timing.json")):
        tm = json.loads(t.read_text()); pf = tm.pop("per_frame")
        nd, ms = np.array(pf["n_det"]), np.array(pf["ms"])
        bins = [0, 10, 25, 50, 100, 200, 10 ** 6]
        scaling = {f"{lo}-{hi if hi < 10 ** 6 else 'inf'}": dict(frames=int(((nd >= lo) & (nd < hi)).sum()),
                                                                 ms=float(ms[(nd >= lo) & (nd < hi)].mean()) if ((nd >= lo) & (nd < hi)).any() else None)
                   for lo, hi in zip(bins[:-1], bins[1:])}
        rows[t.parent.name] = dict(assoc_ms=tm["track_ms"], graph_ms=tm.get("graph_ms"), gcn_ms=tm.get("gcn_ms"), match_ms=tm.get("assoc_ms"),
                                   assoc_fps=tm["track_fps"], total_ms=det["detector_ms"] + tm["track_ms"],
                                   total_fps=1e3 / (det["detector_ms"] + tm["track_ms"]), scaling=scaling)
    write_json(out / "summary.json", dict(detector=det, complexity=cx, methods=rows, hardware=hardware(),
                                          timing_source=str(src.relative_to(ROOT)),
                                          note="association timed on one CPU thread; detector on GPU, batch 1; image decoding excluded from total"))
    print(json.dumps(dict(det, **cx), indent=1))
