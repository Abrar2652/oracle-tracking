"""Baseline trackers on the shared cached detections.

boxmot trackers (ByteTrack, OC-SORT, BoT-SORT, StrongSORT, Deep OC-SORT) and the reference SORT implementation.
All run class-aware (per_class=True; SORT: one instance per class), like GCN-Track's class gate.
Appearance-based trackers receive the cached detector features (pooled P3, 128-d, L2-normalised) as embeddings.
Trackers with camera-motion compensation receive the video frame.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from oracletrack.data.convert import image_path, list_seqs, load_meta
from oracletrack.tracker.run import iter_frames, write_result

ROOT = Path(__file__).resolve().parents[1]

# name -> (class, config class, uses appearance, uses frame, {grid axis: (config fields, values)})
GRIDS = {
    "sort":       dict(det=[0.3, 0.4, 0.5], match=[0.2, 0.3, 0.4], buffer=[1, 10, 30]),
    "bytetrack":  dict(det=[0.4, 0.5, 0.6], match=[0.7, 0.8, 0.9], buffer=[10, 30, 60]),
    "ocsort":     dict(det=[0.3, 0.4, 0.5], match=[0.2, 0.3, 0.4], buffer=[10, 30, 60]),
    "botsort":    dict(det=[0.4, 0.5, 0.6], match=[0.7, 0.8, 0.9], buffer=[10, 30, 60]),
    "strongsort": dict(det=[0.3, 0.4, 0.5], match=[0.2, 0.3, 0.4], buffer=[10, 30, 60]),
    "deepocsort": dict(det=[0.3, 0.4, 0.5], match=[0.2, 0.3, 0.4], buffer=[10, 30, 60]),
}
DEFAULTS = {k: dict(det=v["det"][1], match=v["match"][1], buffer=v["buffer"][1]) for k, v in GRIDS.items()}
USES_EMB = {"botsort", "strongsort", "deepocsort"}
USES_FRAME = {"botsort", "strongsort", "deepocsort"}
# Phase 2: the same trackers with their camera-motion compensation switched the other way (same grid, same budget).
CMC_VARIANTS = {"bytetrack_cmc": ("bytetrack", True), "ocsort_cmc": ("ocsort", True), "botsort_nocmc": ("botsort", False),
                "strongsort_nocmc": ("strongsort", False), "deepocsort_nocmc": ("deepocsort", False)}
for _v, (_p, _on) in CMC_VARIANTS.items():
    GRIDS[_v] = GRIDS[_p]
    if _p in USES_EMB:
        USES_EMB.add(_v)
    if _on:
        USES_FRAME.add(_v)


def config_fields(name, det, match, buffer):
    """Map the three tuned axes (detection confidence, match threshold, track buffer) to each tracker's fields."""
    if name == "bytetrack":
        return dict(track_thresh=det, match_thresh=match, max_age=buffer, max_lost_frames=buffer)
    if name == "ocsort":
        return dict(det_thresh=det, iou_threshold=match, max_age=buffer)
    if name == "botsort":
        return dict(track_high_thresh=det, new_track_thresh=det, match_thresh=match, max_age=buffer, max_lost_frames=buffer)
    if name == "strongsort":
        return dict(min_conf=det, max_cos_dist=match, max_age=buffer)
    if name == "deepocsort":
        return dict(det_thresh=det, iou_threshold=match, max_age=buffer)
    raise KeyError(name)


class SortPerClass:
    def __init__(self, det, match, buffer):
        sys.path.insert(0, str(ROOT / "third_party" / "sort"))
        import sort as S
        self.S, self.kw, self.det, self.trk = S, dict(max_age=buffer, min_hits=3, iou_threshold=match), det, {}
        S.KalmanBoxTracker.count = 0

    def update(self, box, conf, cls):
        out = []
        for c in set(cls.tolist()) | set(self.trk):
            t = self.trk.setdefault(c, self.S.Sort(**self.kw))
            m = (cls == c) & (conf >= self.det)
            d = np.column_stack([box[m], conf[m]]) if m.any() else np.empty((0, 5))
            r = t.update(d)
            if len(r):
                out.append(np.column_stack([r[:, :4], r[:, 4], np.ones(len(r)), np.full(len(r), c)]))
        return np.concatenate(out) if out else np.zeros((0, 7))


def make_boxmot(name, det, match, buffer):
    import boxmot
    extra = {}
    if name in CMC_VARIANTS:
        name, on = CMC_VARIANTS[name]
        extra = dict(use_cmc=on)
    cls = {"bytetrack": (boxmot.ByteTrack, boxmot.ByteTrackConfig), "ocsort": (boxmot.OcSort, boxmot.OcSortConfig),
           "botsort": (boxmot.BotSort, boxmot.BotSortConfig), "strongsort": (boxmot.StrongSort, boxmot.StrongSortConfig),
           "deepocsort": (boxmot.DeepOcSort, boxmot.DeepOcSortConfig)}[name]
    return cls[0](cls[1](**config_fields(name, det, match, buffer), **extra), per_class=True)


def run_baseline(dataset, split, tag, name, params, out_dir, seqs=None):
    import cv2, torch
    from boxmot.structures import Boxes, Detections
    out_dir = Path(out_dir)
    tot_t, tot_f, per_frame = 0.0, 0, []
    for seq in (seqs or list_seqs(dataset, split)):
        meta, frames = iter_frames(dataset, split, seq, tag, min_conf=0.1 if CMC_VARIANTS.get(name, (name,))[0] in ("bytetrack", "botsort") else params["det"])
        m = load_meta(dataset, split, seq)
        trk = SortPerClass(**params) if name == "sort" else make_boxmot(name, **params)
        rows = []
        for f, box, conf, cls, feat in frames:
            img = cv2.imread(image_path(m, f)) if name in USES_FRAME else None
            t0 = time.perf_counter()
            if name == "sort":
                r = trk.update(box, conf, cls)
            else:
                if name in USES_EMB:
                    e = torch.nn.functional.normalize(torch.as_tensor(feat, dtype=torch.float32), dim=1)
                    d = Detections(geometry=Boxes(torch.as_tensor(box, dtype=torch.float32).reshape(-1, 4)), scores=torch.as_tensor(conf, dtype=torch.float32),
                                   class_ids=torch.as_tensor(cls, dtype=torch.int64), embeddings=e.reshape(len(box), -1) if len(box) else None)
                    o = trk.update(d, img)
                    r = np.column_stack([o.geometry.values.numpy(), o.track_ids.numpy() + 1, o.scores.numpy(), o.class_ids.numpy()]) if len(o.track_ids) else np.zeros((0, 7))
                else:
                    o = trk.update(np.column_stack([box, conf, cls]).astype(np.float32).reshape(-1, 6), img)
                    r = np.column_stack([o[:, :4], o[:, 4] + 1, o[:, 5], o[:, 6]]) if len(o) else np.zeros((0, 7))
            dt = time.perf_counter() - t0
            tot_t += dt; tot_f += 1; per_frame.append((len(box), dt))
            rows.append((f, r))
        write_result(out_dir / f"{seq}.txt", rows)
    pf = np.array(per_frame)
    return dict(frames=tot_f, track_fps=tot_f / max(tot_t, 1e-9), track_ms=1e3 * tot_t / max(tot_f, 1),
                per_frame=dict(n_det=pf[:, 0].astype(int).tolist(), ms=(1e3 * pf[:, 1]).round(4).tolist()))
