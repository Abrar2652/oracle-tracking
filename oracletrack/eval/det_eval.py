"""Per-frame detection metrics for video data : does tracking change detection quality?

Detections are scored against the cleaned ground truth of the evaluated classes (same ignore-region rule as the
tracking evaluation; MOT17: pedestrians flagged for evaluation). Matching is PASCAL-VOC style: per frame and
class, detections in descending score order take the unmatched ground-truth box with the highest IoU >= 0.5.
- precision, recall, F1: at the given operating point (all boxes handed in).
- AP50: area under the all-point interpolated precision-recall curve over the boxes handed in, pooled over
  sequences, averaged over classes. For a tracker's output the curve stops at the tracker's operating point, so
  its AP50 is bounded by its recall; compare AP50 only between rows built from the same score range.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from oracletrack.data.convert import SPECS, list_seqs
from oracletrack.eval.mot_eval import clean_gt, filter_result, load_result
from oracletrack.tracker.gcn_tracker import iou_matrix
from oracletrack.tracker.run import iter_frames


def _xyxy(a):
    return np.column_stack([a[:, 0], a[:, 1], a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]])


def match_frame(gt_xyxy, det_xyxy, det_conf, thr=0.5):
    tp = np.zeros(len(det_xyxy), bool)
    if len(gt_xyxy) == 0 or len(det_xyxy) == 0:
        return tp
    iou = iou_matrix(det_xyxy, gt_xyxy)
    used = np.zeros(len(gt_xyxy), bool)
    for i in np.argsort(-det_conf):
        row = np.where(used, -1, iou[i])
        j = int(row.argmax())
        if row[j] >= thr:
            tp[i] = True; used[j] = True
    return tp


def score(dataset, split, dets: dict):
    """dets: {seq: array[frame, x, y, w, h, conf, cls]} with cls = tracking class id. Returns metrics dict."""
    spec = SPECS[dataset]
    per_cls = {}
    for seq in list_seqs(dataset, split):
        gt = clean_gt(dataset, split, seq)
        if spec["preproc"]:
            gt = gt[(gt[:, 7] == 1) & (gt[:, 6] == 1)]
        d = dets.get(seq, np.zeros((0, 7)))
        for cid in spec["track_classes"]:
            g = gt[gt[:, 7] == cid]; dc = d[d[:, 6] == cid]
            if len(g) == 0:
                continue                      # as in the tracking evaluation: class absent from this sequence
            rec = per_cls.setdefault(cid, dict(conf=[], tp=[], n_gt=0))
            rec["n_gt"] += len(g)
            for f in np.unique(np.concatenate([g[:, 0], dc[:, 0]])):
                gf, df = g[g[:, 0] == f], dc[dc[:, 0] == f]
                tp = match_frame(_xyxy(gf[:, 2:6]), _xyxy(df[:, 1:5]), df[:, 5])
                rec["conf"].append(df[:, 5]); rec["tp"].append(tp)
    out = {}; TP = FP = NGT = 0; aps = []
    for cid, rec in per_cls.items():
        conf = np.concatenate(rec["conf"]) if rec["conf"] else np.zeros(0); tp = np.concatenate(rec["tp"]) if rec["tp"] else np.zeros(0, bool)
        o = np.argsort(-conf); t = tp[o]
        ctp, cfp = np.cumsum(t), np.cumsum(~t)
        r = ctp / max(rec["n_gt"], 1); p = ctp / np.maximum(ctp + cfp, 1)
        mr = np.concatenate([[0], r, [r[-1] if len(r) else 0]]); mp = np.concatenate([[1], p, [0]])
        mp = np.maximum.accumulate(mp[::-1])[::-1]
        ap = float(np.sum((mr[1:] - mr[:-1]) * mp[1:]))
        aps.append(ap); TP += int(tp.sum()); FP += int((~tp).sum()); NGT += rec["n_gt"]
        out[spec["track_classes"][cid]] = dict(AP50=100 * ap, precision=100 * tp.sum() / max(len(tp), 1), recall=100 * tp.sum() / max(rec["n_gt"], 1))
    P, R = TP / max(TP + FP, 1), TP / max(NGT, 1)
    return dict(precision=100 * P, recall=100 * R, F1=100 * 2 * P * R / max(P + R, 1e-9), AP50=100 * float(np.mean(aps)) if aps else 0.0,
                TP=TP, FP=FP, FN=NGT - TP, per_class=out)


def raw_dets(dataset, split, tag, min_conf=0.05):
    """Cached detector output of the tracked classes, ignore-region filtered, as {seq: [frame,x,y,w,h,conf,cls]}."""
    out = {}
    for seq in list_seqs(dataset, split):
        meta, frames = iter_frames(dataset, split, seq, tag, min_conf)
        rows = [np.column_stack([np.full(len(b), f), np.zeros(len(b)), b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1], c, k])
                for f, b, c, k, _ in frames if len(b)]
        a = filter_result(dataset, split, seq, np.concatenate(rows) if rows else np.zeros((0, 8)))
        out[seq] = a[:, [0, 2, 3, 4, 5, 6, 7]]
    return out


def tracker_dets(dataset, split, res_dir):
    out = {}
    for seq in list_seqs(dataset, split):
        a = filter_result(dataset, split, seq, load_result(Path(res_dir) / f"{seq}.txt"))
        out[seq] = a[:, [0, 2, 3, 4, 5, 6, 7]]
    return out
