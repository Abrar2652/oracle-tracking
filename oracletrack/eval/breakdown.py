"""Size, occlusion and occlusion-recovery breakdowns for one tracker output.

Matching: per (sequence, evaluated class), ground truth and tracker boxes are matched frame by frame with the
CLEAR-MOT rule at IoU 0.5 (py-motmetrics accumulator), after the same ignore-region filtering as the main
evaluation. The global identity assignment (IDF1) is the standard minimum-cost assignment between ground-truth
and tracker identities over IDFP + IDFN (Ristani et al.), implemented in `global_id_assignment` below; the
summed IDTP is checked against TrackEval's IDTP in tests/test_breakdown.py.

Definitions (all bins are over ground-truth boxes):
- size bins: box area < 32^2, 32^2..96^2, > 96^2 pixels at original resolution;
- occlusion bins: VisDrone occlusion field (0 none, 1 partial 1-50%, 2 heavy 50-100%); MOT17 visibility ratio
  (>= 0.75 low occlusion, 0.25..0.75 partial, < 0.25 heavy);
  UAVDT occlusion code of the toolkit's gt_whole files (1 no-occ -> none, 3 medium-occ and 4 small-occ -> partial,
  2 large-occ -> heavy);
- recall = matched ground-truth boxes / ground-truth boxes in the bin;
- IDSW = identity switches that happen at a ground-truth box in the bin;
- IDR = identity true positives (boxes matched to the track's globally assigned hypothesis id) / ground-truth boxes;
- IDF1 (size bins only) = 2 IDTP / (GT boxes in bin + tracker boxes in bin), tracker boxes binned by their own
  area. Occlusion is not defined for tracker boxes, so occlusion bins report IDR instead of IDF1.
- recovery: for each ground-truth track, every gap of n consecutive frames in which the object is not matched
  (missed, or absent from the ground truth, e.g. fully occluded) between two matched frames. The gap is
  "re-identified" if the tracker id after the gap equals the id before it. Reported per gap length bin.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import motmetrics as mm

from oracletrack.data.convert import SPECS, list_seqs
from oracletrack.eval.mot_eval import clean_gt, filter_result, load_result

SIZE_BINS = ["small(<32^2)", "medium(32^2-96^2)", "large(>96^2)"]
OCC_BINS = ["none", "partial", "heavy"]
GAP_BINS = [(1, 1), (2, 3), (4, 10), (11, 30), (31, 10 ** 9)]
GAP_NAMES = ["1", "2-3", "4-10", "11-30", ">30"]


def size_bin(area):
    return np.digitize(area, [32 ** 2, 96 ** 2])


def occ_bin(dataset, gt):
    if dataset == "visdrone":
        return np.clip(gt[:, 9].astype(int), 0, 2)
    if dataset in ("mot17", "mot20"):
        return np.where(gt[:, 8] >= 0.75, 0, np.where(gt[:, 8] >= 0.25, 1, 2))
    if dataset == "uavdt":      # toolkit codes: 1 no-occ, 2 large-occ, 3 medium-occ, 4 small-occ
        o = gt[:, 9].astype(int)
        return np.where(o == 2, 2, np.where((o == 3) | (o == 4), 1, 0))
    return np.zeros(len(gt), int)


def global_id_assignment(gt_count: dict, hyp_count: dict, tp: dict) -> dict:
    """gt id -> tracker id maximising identity true positives. gt_count/hyp_count: boxes per id;
    tp[(o, h)]: frames in which o and h overlap with IoU >= 0.5."""
    from scipy.optimize import linear_sum_assignment
    oids, hids = sorted(gt_count), sorted(hyp_count)
    oi = {o: i for i, o in enumerate(oids)}; hi = {h: i for i, h in enumerate(hids)}
    no, nh = len(oids), len(hids)
    big = 1e12
    fp = np.zeros((no + nh, no + nh)); fn = np.zeros((no + nh, no + nh))
    fp[no:, :nh] = big; fn[:no, nh:] = big
    for o, c in gt_count.items():
        fn[oi[o], :nh] = c; fn[oi[o], nh + oi[o]] = c
    for h, c in hyp_count.items():
        fp[:no, hi[h]] = c; fp[hi[h] + no, hi[h]] = c
    for (o, h), c in tp.items():
        fp[oi[o], hi[h]] -= c; fn[oi[o], hi[h]] -= c
    r, c = linear_sum_assignment(fp + fn)
    return {oids[i]: hids[j] for i, j in zip(r, c) if i < no and j < nh}


def breakdown(dataset, split, res_dir, seqs=None):
    spec = SPECS[dataset]
    S = dict(gt=np.zeros(3), tp=np.zeros(3), sw=np.zeros(3), idtp=np.zeros(3), hyp=np.zeros(3))
    O = dict(gt=np.zeros(3), tp=np.zeros(3), sw=np.zeros(3), idtp=np.zeros(3))
    gaps = defaultdict(lambda: [0, 0])
    for seq in (seqs or list_seqs(dataset, split)):
        gt_all = clean_gt(dataset, split, seq)
        res_all = filter_result(dataset, split, seq, load_result(Path(res_dir) / f"{seq}.txt"))
        for cid in spec["track_classes"]:
            if spec["preproc"]:
                gt = gt_all[(gt_all[:, 7] == 1) & (gt_all[:, 6] == 1)]; res = res_all
            else:
                gt = gt_all[gt_all[:, 7] == cid]; res = res_all[res_all[:, 7] == cid]
            if len(gt) == 0:
                continue
            sb, ob = size_bin(gt[:, 4] * gt[:, 5]), occ_bin(dataset, gt)
            np.add.at(S["hyp"], size_bin(res[:, 4] * res[:, 5]), 1)
            np.add.at(S["gt"], sb, 1); np.add.at(O["gt"], ob, 1)
            acc = mm.MOTAccumulator(auto_id=False)
            frames = np.unique(np.concatenate([gt[:, 0], res[:, 0]])).astype(int)
            gi = defaultdict(list); ri = defaultdict(list)
            for i, f in enumerate(gt[:, 0].astype(int)): gi[f].append(i)
            for i, f in enumerate(res[:, 0].astype(int)): ri[f].append(i)
            row_of = {}
            tp_pairs = defaultdict(int); overlap = defaultdict(set)   # (gt id, hyp id) -> frames; gt row -> overlapping hyp ids
            for f in frames:
                g, r = gi.get(f, []), ri.get(f, [])
                d = mm.distances.iou_matrix(gt[g, 2:6], res[r, 2:6], max_iou=0.5) if g and r else np.empty((len(g), len(r)))
                acc.update(gt[g, 1].astype(int).tolist(), res[r, 1].astype(int).tolist(), d, frameid=int(f))
                for i in g:
                    row_of[(int(f), int(gt[i, 1]))] = i
                if g and r:
                    for a_, b_ in zip(*np.nonzero(np.isfinite(d))):
                        o_, h_ = int(gt[g[a_], 1]), int(res[r[b_], 1])
                        tp_pairs[(o_, h_)] += 1; overlap[g[a_]].add(h_)
            ev = acc.mot_events.reset_index()
            ev = ev[ev["Type"].isin(["MATCH", "SWITCH", "MISS"])]
            matched = {}     # gt id -> list of (frame, hyp id, gt row)
            for f, t, o, h in zip(ev["FrameId"], ev["Type"], ev["OId"], ev["HId"]):
                if t == "MISS":
                    continue
                i = row_of[(int(f), int(o))]
                S["tp"][sb[i]] += 1; O["tp"][ob[i]] += 1
                if t == "SWITCH":
                    S["sw"][sb[i]] += 1; O["sw"][ob[i]] += 1
                matched.setdefault(int(o), []).append((int(f), int(h), i))
            gcount = defaultdict(int); hcount = defaultdict(int)
            for o in gt[:, 1].astype(int): gcount[int(o)] += 1
            for h in res[:, 1].astype(int): hcount[int(h)] += 1
            assign = global_id_assignment(gcount, hcount, tp_pairs)
            for i, hs in overlap.items():
                if assign.get(int(gt[i, 1])) in hs:
                    S["idtp"][sb[i]] += 1; O["idtp"][ob[i]] += 1
            for o, lst in matched.items():
                prev_f, prev_h = None, None
                for f, h, i in sorted(lst):
                    if prev_f is not None and f - prev_f > 1:
                        n = f - prev_f - 1
                        b = next(k for k, (lo, hi) in enumerate(GAP_BINS) if lo <= n <= hi)
                        gaps[b][0] += 1; gaps[b][1] += int(h == prev_h)
                    prev_f, prev_h = f, h
    div = lambda a, b: (100 * a / np.maximum(b, 1)).round(3).tolist()
    return dict(
        size={n: dict(gt=int(S["gt"][i]), recall=div(S["tp"], S["gt"])[i], IDSW=int(S["sw"][i]), IDR=div(S["idtp"], S["gt"])[i],
                      IDF1=float(round(200 * S["idtp"][i] / max(S["gt"][i] + S["hyp"][i], 1), 3))) for i, n in enumerate(SIZE_BINS)},
        occlusion={n: dict(gt=int(O["gt"][i]), recall=div(O["tp"], O["gt"])[i], IDSW=int(O["sw"][i]), IDR=div(O["idtp"], O["gt"])[i])
                   for i, n in enumerate(OCC_BINS)},
        recovery={GAP_NAMES[b]: dict(gaps=gaps[b][0], reidentified=gaps[b][1], rate=float(round(100 * gaps[b][1] / max(gaps[b][0], 1), 3)))
                  for b in range(len(GAP_BINS))})
