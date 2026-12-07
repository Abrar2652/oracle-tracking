"""Checks of the published-YOLOX detection caches (tuning splits only; reported splits are refused).

  counts : boxes per split and tag (any split: counts read no ground truth).
  det    : detection-only precision / recall / AP50 at IoU 0.5 against the repo's cleaned ground truth
           (oracletrack.eval.det_eval.score), at score thresholds 0.1 / 0.5 / 0.6, tuning splits only.
  smoke  : one Base tracking run per tuning split from the new cache (plumbing check), written to
           results/phase2/smoke_yolox/<dataset>/<name>/.
  gt     : ground truth handed in as tracker output (conversion check), tuning splits only.

Usage: python scripts/phase2_yolox_check.py counts|det|smoke|gt"""
import json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oracletrack.data.convert import list_seqs, load_gt, proc_dir  # noqa: E402
from oracletrack.detector.cache import load_cache  # noqa: E402

OUT = ROOT / "results" / "phase2" / "smoke_yolox"
TUNING = {"mot17": "tune", "dancetrack": "val_tune"}
REPORTED = {"mot17": "val_half", "dancetrack": "val_report"}
CHECKS = [("mot17", "tune", "yolo11s"), ("mot17", "tune", "yolox_x_ablation"), ("dancetrack", "val_tune", "yolox_x_dance")]
# Base = the components kept in Step 2 (PHASE2_LOG.md 2026-12-03, results/phase2/base/selected.json): Kalman, second
# pass, no appearance, confirmation, duplicate removal, cost-limited solver. Thresholds: BaseCfg defaults
# (det_high 0.5, det_low 0.1, match 0.8, buffer 30), not tuned for the new detections.
BASE = dict(motion="kalman", second_pass=True, app="none", confirm=True, dedup=True, score_fuse=False, solver="limit")


def tuning_only(dataset, split):
    assert split == TUNING[dataset] and split != REPORTED[dataset], f"{dataset}/{split} is not a tuning split"


def counts():
    res = {}
    for ds, splits, tags in [("mot17", ["tune", "val_half"], ["yolo11s", "yolox_x_ablation"]),
                             ("dancetrack", ["val_tune", "val_report"], ["yolox_x_dance"])]:
        for sp in splits:
            for tag in tags:
                if not (proc_dir(ds) / "cache" / tag / sp).exists():
                    continue
                n = n1 = n5 = fr = 0
                for seq in list_seqs(ds, sp):
                    c = load_cache(ds, sp, seq, tag)
                    n += len(c["conf"]); n1 += int((c["conf"] >= 0.1).sum()); n5 += int((c["conf"] >= 0.5).sum()); fr += int(c["n_frames"])
                    assert c["feat"].shape[0] == len(c["conf"])
                res[f"{ds}/{sp}/{tag}"] = dict(seqs=len(list_seqs(ds, sp)), frames=fr, boxes=n, boxes_ge_0_1=n1, boxes_ge_0_5=n5,
                                               feat_dim=int(c["feat"].shape[1]))
                print(f"{ds:10s} {sp:10s} {tag:18s}", res[f"{ds}/{sp}/{tag}"], flush=True)
    return res


def det(only=None):
    from oracletrack.eval.det_eval import raw_dets, score
    res = {}
    for ds, sp, tag in CHECKS:
        if only and ds != only:
            continue
        tuning_only(ds, sp)
        for thr in (0.1, 0.5, 0.6):
            m = score(ds, sp, raw_dets(ds, sp, tag, min_conf=thr))
            m.pop("per_class")
            res[f"{ds}/{sp}/{tag}/score>={thr}"] = m
            print(f"{ds:10s} {sp:9s} {tag:18s} >= {thr}: P {m['precision']:.2f} R {m['recall']:.2f} F1 {m['F1']:.2f} "
                  f"AP50 {m['AP50']:.2f} TP {m['TP']} FP {m['FP']} FN {m['FN']}", flush=True)
    return res


def smoke():
    from oracletrack.tracker.run2 import run_one
    res = {}
    for ds, sp, tag in [("mot17", "tune", "yolox_x_ablation"), ("dancetrack", "val_tune", "yolox_x_dance")]:
        tuning_only(ds, sp)
        _, m = run_one(dict(exp="smoke_yolox", name=f"base_{tag}", dataset=ds, split=sp, tag=tag, cfg=BASE, keep_raw=True))
        o = m["overall"]; res[f"{ds}/{sp}/{tag}"] = {k: o[k] for k in ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW")}
        print(ds, sp, tag, res[f"{ds}/{sp}/{tag}"], flush=True)
    return res


def gt():
    """Ground truth written as tracker output (evaluated rows only for MOT17-style preprocessing is TrackEval's job)."""
    import shutil, tempfile
    from oracletrack.eval.mot_eval import evaluate
    res = {}
    ds, sp = "dancetrack", "val_tune"
    tuning_only(ds, sp)
    tmp = Path(tempfile.mkdtemp(prefix="gt_as_trk_"))
    try:
        for seq in list_seqs(ds, sp):
            g = load_gt(ds, sp, seq)
            np.savetxt(tmp / f"{seq}.txt", np.column_stack([g[:, :6], np.ones(len(g)), g[:, 7]]),
                       fmt=["%d", "%d", "%.2f", "%.2f", "%.2f", "%.2f", "%.4f", "%d"], delimiter=",")
        o = evaluate(ds, sp, tmp, cores=4)["overall"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    res[f"{ds}/{sp}"] = {k: o[k] for k in ("HOTA", "MOTA", "IDF1", "GT_dets", "GT_ids")}
    print(res, flush=True)
    return res


if __name__ == "__main__":
    what, only = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
    r = det(only) if what == "det" else dict(counts=counts, smoke=smoke, gt=gt)[what]()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{what}{'_' + only if only else ''}.json").write_text(json.dumps(r, indent=1) + "\n")
