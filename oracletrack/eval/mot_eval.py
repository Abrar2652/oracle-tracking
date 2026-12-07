"""TrackEval wrapper.

Tracker output (internal format): one file per sequence, rows frame,id,x,y,w,h,conf,cls (cls = dataset-native id).

Class handling
- mot17: single class, MOTChallenge preprocessing on (distractor classes, zero-marked boxes), as TrackEval does.
- visdrone / uavdt: following the VisDrone MOT toolkit (evaluateTrackB.m, eval/dropObjects.m, eval/classEval.m):
  ground-truth and result boxes with >= 50% of their area inside ignore regions are dropped; each evaluated
  class is matched separately; a (sequence, class) pair is evaluated only if the ground truth has that class
  in that sequence. Each (sequence, class) pair is handed to TrackEval as one sequence. The headline score
  pools all pairs with TrackEval's sequence combination (the toolkit's overall score is pooled the same way);
  the class-averaged score is reported next to it.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from oracletrack.data.convert import SPECS, list_seqs, load_gt, load_ignore, load_meta, proc_dir

TE = Path(__file__).resolve().parents[2] / "third_party" / "TrackEval"
sys.path.insert(0, str(TE))
import trackeval  # noqa: E402

SUMMARY_FIELDS = ["HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW", "FP", "FN", "MT", "ML", "Frag", "Recall", "Precision",
                  "GT_dets", "GT_ids", "Trk_dets", "Trk_ids"]


def ignore_fraction(frames: np.ndarray, xywh: np.ndarray, ign: np.ndarray) -> np.ndarray:
    """Fraction of each box's area covered by the union of that frame's ignore regions (exact, via a
    coordinate-compressed grid)."""
    out = np.zeros(len(frames))
    if len(ign) == 0 or len(frames) == 0:
        return out
    for f in np.unique(ign[:, 0]):
        sel = np.where(frames == f)[0]
        if len(sel) == 0:
            continue
        r = ign[ign[:, 0] == f][:, 1:]
        rx1, ry1, rx2, ry2 = r[:, 0], r[:, 1], r[:, 0] + r[:, 2], r[:, 1] + r[:, 3]
        xs = np.unique(np.concatenate([rx1, rx2])); ys = np.unique(np.concatenate([ry1, ry2]))
        cx = (xs[:-1] + xs[1:]) / 2; cy = (ys[:-1] + ys[1:]) / 2
        mask = np.zeros((len(cy), len(cx)), bool)
        for a, b, c, d in zip(rx1, ry1, rx2, ry2):
            mask |= ((cy[:, None] > b) & (cy[:, None] < d)) & ((cx[None, :] > a) & (cx[None, :] < c))
        b = xywh[sel]
        bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
        ox = np.clip(np.minimum(bx2[:, None], xs[None, 1:]) - np.maximum(bx1[:, None], xs[None, :-1]), 0, None)
        oy = np.clip(np.minimum(by2[:, None], ys[None, 1:]) - np.maximum(by1[:, None], ys[None, :-1]), 0, None)
        cov = np.einsum("ny,yx,nx->n", oy, mask.astype(float), ox)
        out[sel] = cov / np.maximum(b[:, 2] * b[:, 3], 1e-9)
    return out


def contained_in_ignore(frames: np.ndarray, xywh: np.ndarray, ign: np.ndarray) -> np.ndarray:
    """UAVDT rule (evaluateTracking.m): True for boxes lying strictly inside one ignore region of their frame."""
    out = np.zeros(len(frames), bool)
    if len(ign) == 0 or len(frames) == 0:
        return out
    for f in np.unique(ign[:, 0]):
        sel = np.where(frames == f)[0]
        if len(sel) == 0:
            continue
        r = ign[ign[:, 0] == f][:, 1:]; b = xywh[sel]
        inside = (b[:, None, 0] > r[None, :, 0]) & (b[:, None, 1] > r[None, :, 1]) & \
                 (b[:, None, 0] + b[:, None, 2] < r[None, :, 0] + r[None, :, 2]) & (b[:, None, 1] + b[:, None, 3] < r[None, :, 1] + r[None, :, 3])
        out[sel] = inside.any(1)
    return out


def in_ignore(dataset, frames, xywh, ign) -> np.ndarray:
    if SPECS[dataset].get("ignore_rule") == "contained":
        return contained_in_ignore(frames, xywh, ign)
    return ignore_fraction(frames, xywh, ign) >= 0.5


def clean_gt(dataset, split, seq, root=None) -> np.ndarray:
    """Ground truth as evaluated (non-MOT17 datasets): boxes flagged 0 are removed, and the dataset's ignore-region
    rule is applied to the ground truth exactly as to results. The VisDrone toolkit does this; the UAVDT toolkit
    applies ignore regions to results only, which would count the 0.16% of ground-truth boxes lying inside ignore
    regions as misses for every tracker, so they are removed here as well (oracletrack/data/README.md)."""
    gt = load_gt(dataset, split, seq, root)
    if SPECS[dataset]["preproc"]:
        return gt
    gt = gt[gt[:, 6] != 0]
    ign = load_ignore(dataset, split, seq, root)
    return gt[~in_ignore(dataset, gt[:, 0], gt[:, 2:6], ign)]


def eval_seq_name(seq, cname, dataset):
    return seq if SPECS[dataset]["preproc"] else f"{seq}__{cname}"


def prepare_gt(dataset, split, root=None, force=False):
    """Write the MOTChallenge-layout ground truth for TrackEval. Returns (gt_folder, {eval_seq: length}, {eval_seq: class})."""
    spec = SPECS[dataset]
    base = proc_dir(dataset, None, root) / "trackeval" / split
    gt_fol = base / "gt" / f"{spec['benchmark']}-{split}"
    info_p = base / "seq_info.json"
    if info_p.exists() and not force:
        d = json.loads(info_p.read_text()); return base / "gt", d["len"], d["cls"]
    if gt_fol.exists():
        shutil.rmtree(gt_fol)
    seq_len, seq_cls = {}, {}
    for seq in list_seqs(dataset, split, root):
        meta = load_meta(dataset, split, seq, root); gt = clean_gt(dataset, split, seq, root)
        for cid, cname in spec["track_classes"].items():
            g = gt if spec["preproc"] else gt[gt[:, 7] == cid]
            if len(g) == 0:
                continue
            es = eval_seq_name(seq, cname, dataset)
            d = gt_fol / es / "gt"; d.mkdir(parents=True, exist_ok=True)
            if spec["preproc"]:
                rows = g[:, :9]
            else:
                rows = np.column_stack([g[:, :6], np.ones(len(g)), np.ones(len(g)), np.ones(len(g))])
            np.savetxt(d / "gt.txt", rows, fmt=["%d", "%d", "%.2f", "%.2f", "%.2f", "%.2f", "%d", "%d", "%.5f"], delimiter=",")
            (gt_fol / es / "seqinfo.ini").write_text(
                f"[Sequence]\nname={es}\nimDir=img1\nframeRate={meta['fps']}\nseqLength={meta['n_frames']}\n"
                f"imWidth={meta['width']}\nimHeight={meta['height']}\nimExt=.jpg\n")
            seq_len[es] = meta["n_frames"]; seq_cls[es] = cname
    info_p.write_text(json.dumps(dict(len=seq_len, cls=seq_cls)))
    return base / "gt", seq_len, seq_cls


def load_result(path: Path) -> np.ndarray:
    if not path.exists() or path.stat().st_size == 0:
        return np.zeros((0, 8))
    return np.loadtxt(path, delimiter=",", ndmin=2)


def filter_result(dataset, split, seq, res: np.ndarray, root=None) -> np.ndarray:
    """Apply the dataset's ignore-region rule to tracker output and clip to the sequence length."""
    meta = load_meta(dataset, split, seq, root)
    res = res[(res[:, 0] >= 1) & (res[:, 0] <= meta["n_frames"])]
    if not SPECS[dataset]["preproc"]:
        ign = load_ignore(dataset, split, seq, root)
        res = res[~in_ignore(dataset, res[:, 0], res[:, 2:6], ign)]
    return res


def _summ(hota, clear, ident):
    g = lambda d, k: float(d[k])
    return dict(HOTA=100 * float(np.mean(hota["HOTA"])), DetA=100 * float(np.mean(hota["DetA"])), AssA=100 * float(np.mean(hota["AssA"])),
                MOTA=100 * g(clear, "MOTA"), IDF1=100 * g(ident, "IDF1"), IDSW=int(clear["IDSW"]), FP=int(clear["CLR_FP"]),
                FN=int(clear["CLR_FN"]), MT=int(clear["MT"]), ML=int(clear["ML"]), Frag=int(clear["Frag"]),
                Recall=100 * g(clear, "CLR_Re"), Precision=100 * g(clear, "CLR_Pr"),
                GT_dets=int(clear["CLR_TP"] + clear["CLR_FN"]), GT_ids=int(clear["MT"] + clear["PT"] + clear["ML"]),
                Trk_dets=int(clear["CLR_TP"] + clear["CLR_FP"]), IDTP=int(ident["IDTP"]), IDFP=int(ident["IDFP"]), IDFN=int(ident["IDFN"]))


def evaluate(dataset, split, res_dir, out_json=None, root=None, cores=8, quiet=True, seqs=None) -> dict:
    """Evaluate one tracker's output directory. Returns {'overall': {...}, 'class_avg': {...}, 'per_class': {...}, 'per_seq': {...}}."""
    spec = SPECS[dataset]
    gt_folder, seq_len, seq_cls = prepare_gt(dataset, split, root)
    if seqs is not None:
        keep = {es for es in seq_len if es.split("__")[0] in set(seqs)}
        seq_len = {k: v for k, v in seq_len.items() if k in keep}; seq_cls = {k: v for k, v in seq_cls.items() if k in keep}
    res_dir = Path(res_dir)
    if not res_dir.is_dir():  # a missing folder used to be scored as an empty prediction set (HOTA 0)
        raise FileNotFoundError(f"tracker output folder missing: {res_dir}")
    cid_of = {v: k for k, v in spec["track_classes"].items()}
    tmp = Path(tempfile.mkdtemp(prefix="te_"))
    try:
        data = tmp / f"{spec['benchmark']}-{split}" / "trk" / "data"; data.mkdir(parents=True)
        cache = {}
        n_trk_ids = {}
        for es, cname in seq_cls.items():
            seq = es.split("__")[0]
            if seq not in cache:
                cache[seq] = filter_result(dataset, split, seq, load_result(res_dir / f"{seq}.txt"), root)
            r = cache[seq]
            r = r[r[:, 7] == cid_of[cname]] if len(spec["track_classes"]) > 1 or not spec["preproc"] else r
            n_trk_ids[es] = len(np.unique(r[:, 1]))
            rows = np.column_stack([r[:, :6], r[:, 6], -np.ones((len(r), 3))])
            np.savetxt(data / f"{es}.txt", rows, fmt=["%d", "%d", "%.2f", "%.2f", "%.2f", "%.2f", "%.4f", "%d", "%d", "%d"], delimiter=",")
        ecfg = trackeval.Evaluator.get_default_eval_config()
        ecfg.update(USE_PARALLEL=cores > 1, NUM_PARALLEL_CORES=cores, PRINT_RESULTS=False, PRINT_ONLY_COMBINED=True,
                    PRINT_CONFIG=False, TIME_PROGRESS=False, OUTPUT_SUMMARY=False, OUTPUT_DETAILED=False,
                    PLOT_CURVES=False, OUTPUT_EMPTY_CLASSES=False, DISPLAY_LESS_PROGRESS=True, BREAK_ON_ERROR=True,
                    RETURN_ON_ERROR=False, LOG_ON_ERROR=None)
        dcfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
        dcfg.update(GT_FOLDER=str(gt_folder), TRACKERS_FOLDER=str(tmp), TRACKERS_TO_EVAL=["trk"], BENCHMARK=spec["benchmark"],
                    SPLIT_TO_EVAL=split, DO_PREPROC=spec["preproc"], SEQ_INFO=seq_len, PRINT_CONFIG=False, SKIP_SPLIT_FOL=False)
        metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR({"PRINT_CONFIG": False}), trackeval.metrics.Identity({"PRINT_CONFIG": False})]
        buf = io.StringIO()
        with (contextlib.redirect_stdout(buf) if quiet else contextlib.nullcontext()):
            res, msg = trackeval.Evaluator(ecfg).evaluate([trackeval.datasets.MotChallenge2DBox(dcfg)], metrics)
        assert msg["MotChallenge2DBox"]["trk"] == "Success", msg
        res = res["MotChallenge2DBox"]["trk"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    def combine(names):
        parts = [{es: res[es]["pedestrian"][m.get_name()] for es in names} for m in metrics]
        s = _summ(*[m.combine_sequences(p) for m, p in zip(metrics, parts)])
        s["Trk_ids"] = int(sum(n_trk_ids[es] for es in names))
        return s

    all_es = list(seq_cls)
    out = dict(dataset=dataset, split=split, overall=combine(all_es), per_class={}, per_seq={})
    for cname in spec["track_classes"].values():
        names = [es for es in all_es if seq_cls[es] == cname]
        if names:
            out["per_class"][cname] = combine(names)
    for seq in sorted({es.split("__")[0] for es in all_es}):
        out["per_seq"][seq] = combine([es for es in all_es if es.split("__")[0] == seq])
    # per evaluated sequence, the counts TrackEval pools for HOTA (used by the bootstrap over sequences)
    out["hota_parts"] = {es: {k: np.asarray(res[es]["pedestrian"]["HOTA"][k], float).tolist() for k in ("HOTA_TP", "HOTA_FN", "HOTA_FP", "AssA")}
                         for es in all_es}
    pc = list(out["per_class"].values())
    out["class_avg"] = {k: float(np.mean([c[k] for c in pc])) for k in ["HOTA", "DetA", "AssA", "MOTA", "IDF1"]}
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(out, indent=1))
    return out


def write_gt_as_tracker(dataset, split, out_dir, root=None):
    """Sanity input: the (uncleaned) ground truth of the evaluated classes written as a tracker result."""
    spec = SPECS[dataset]; out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for seq in list_seqs(dataset, split, root):
        gt = load_gt(dataset, split, seq, root)
        if spec["preproc"]:      # MOT17: evaluated pedestrians only
            gt = gt[(gt[:, 7] == 1) & (gt[:, 6] == 1)]
        else:
            gt = gt[np.isin(gt[:, 7], list(spec["track_classes"])) & (gt[:, 6] != 0)]
        np.savetxt(out_dir / f"{seq}.txt", np.column_stack([gt[:, :6], np.ones(len(gt)), gt[:, 7]]),
                   fmt=["%d", "%d", "%.2f", "%.2f", "%.2f", "%.2f", "%.2f", "%d"], delimiter=",")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset"); ap.add_argument("split"); ap.add_argument("res_dir", nargs="?")
    ap.add_argument("--gt-check", action="store_true"); ap.add_argument("--out")
    a = ap.parse_args()
    if a.gt_check:
        d = tempfile.mkdtemp(prefix="gtchk_")
        write_gt_as_tracker(a.dataset, a.split, d)
        r = evaluate(a.dataset, a.split, d, a.out)
        print(a.dataset, a.split, {k: r["overall"][k] for k in ["HOTA", "MOTA", "IDF1", "IDSW", "FP", "FN", "GT_dets", "GT_ids"]})
        assert all(abs(r["overall"][k] - 100) < 1e-6 for k in ["HOTA", "MOTA", "IDF1"]), "ground truth does not score 100"
        shutil.rmtree(d)
    else:
        r = evaluate(a.dataset, a.split, a.res_dir, a.out)
        print(json.dumps({"overall": r["overall"], "class_avg": r["class_avg"]}, indent=1))
