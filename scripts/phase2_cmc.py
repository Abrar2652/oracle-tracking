"""Phase 2: image-registration camera motion per frame.

--mask gt  : "perfect camera motion" oracle (tuning splits only; ground-truth boxes masked out).
--mask det : usable at test time; cached detections with score >= 0.3 are masked out instead.

For each frame f >= 2: corners are found on background pixels of frame f-1 (ground-truth boxes masked out, which
is what makes this an oracle), followed into frame f with pyramidal Lucas-Kanade, and a similarity transform is
fitted with RANSAC. Stored as (n_frames, 2, 3) in original pixels; row f-1 takes frame f-1 coordinates to frame f.
Failed registrations are stored as the identity and counted in <seq>.json.

Usage: python scripts/phase2_cmc.py <dataset> <split> [--workers 12]
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oracletrack.data.convert import image_path, list_seqs, load_gt, load_meta  # noqa: E402
from oracletrack.tracker.oracle import cmc_path  # noqa: E402

SIDE = 960   # registration runs on images resized so that the longer side is at most this


def one(args):
    import cv2
    cv2.setNumThreads(1)
    dataset, split, seq, mask_kind, tag = args
    out = cmc_path(dataset, split, seq, "oracle" if mask_kind == "gt" else "image")
    if out.exists():
        return seq, json.loads(out.with_suffix(".json").read_text())
    meta = load_meta(dataset, split, seq)
    if mask_kind == "gt":
        gt = load_gt(dataset, split, seq)
    else:
        from oracletrack.detector.cache import load_cache
        c = load_cache(dataset, split, seq, tag); k = c["conf"] >= 0.3; b = c["box"][k]
        gt = np.column_stack([c["frame"][k], np.zeros(k.sum()), b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]])
    n = meta["n_frames"]; s = min(1.0, SIDE / max(meta["width"], meta["height"]))
    W = np.tile(np.array([[1, 0, 0], [0, 1, 0]], np.float64), (n, 1, 1))
    fr = gt[:, 0].astype(int)
    prev, fail, inl = None, 0, []
    for f in range(1, n + 1):
        g = cv2.imread(image_path(meta, f), cv2.IMREAD_GRAYSCALE)
        if s < 1:
            g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        if prev is not None:
            mask = np.full(prev.shape, 255, np.uint8)
            for x, y, w, h in gt[fr == f - 1][:, 2:6] * s:
                mask[max(int(y), 0):int(y + h) + 1, max(int(x), 0):int(x + w) + 1] = 0
            p0 = cv2.goodFeaturesToTrack(prev, maxCorners=1000, qualityLevel=0.01, minDistance=3, blockSize=3, mask=mask)
            ok = False
            if p0 is not None and len(p0) >= 8:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, p0, None)
                k = st.ravel() == 1
                if k.sum() >= 8:
                    A, inliers = cv2.estimateAffinePartial2D(p0[k], p1[k], method=cv2.RANSAC, ransacReprojThreshold=1.0)
                    if A is not None:
                        A = A.copy(); A[:, 2] /= s
                        W[f - 1] = A; ok = True; inl.append(float(inliers.mean()))
            fail += not ok
        prev = g
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, W)
    info = dict(frames=n, failed=int(fail), mean_inlier_frac=float(np.mean(inl)) if inl else None,
                median_shift_px=float(np.median(np.linalg.norm(W[1:, :, 2], axis=1))) if n > 1 else 0.0)
    out.with_suffix(".json").write_text(json.dumps(info))
    return seq, info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset"); ap.add_argument("split"); ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--mask", default="gt", choices=["gt", "det"]); ap.add_argument("--tag", default="yolo11s")
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        for seq, info in ex.map(one, [(a.dataset, a.split, s, a.mask, a.tag) for s in list_seqs(a.dataset, a.split)]):
            print(a.dataset, a.split, seq, info, flush=True)
