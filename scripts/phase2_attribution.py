"""Phase 2: how much of the perfect-association headroom belongs to each kind of identity change?

Counterfactual relabeling of the stored Base output on the tuning splits. Each output box is given the
ground-truth identity it overlaps (IoU >= 0.5). For every ground-truth object the sequence of track ids is read
in time order, and identity changes are classified as in scripts/phase2_switch_types.py:
  return      the new track id was held by this object before (two tracks alternate on one object)
  gap         first change to this id, with at least one unmatched frame in between
  contiguous  first change to this id, between consecutive frames
A counterfactual "fix" of a category keeps the previous id across every change of that category (the boxes of
the new segment are relabeled). A segment is left alone if the id is already used by another box in one of its
frames. Detections are unchanged, so only association moves.
Usage: python scripts/phase2_attribution.py   ->  results/phase2/attribution/<dataset>.json, results/tables/phase2_attribution.csv
"""
import csv, json, sys, tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from pipeline import SPLITS
from oracletrack.data.convert import list_seqs
from oracletrack.tracker.run2 import P2, run_one
from oracletrack.utils import write_json

FIXES = {"none": (), "returns": ("ret",), "gap": ("gap",), "contiguous": ("contiguous",), "returns+gap": ("ret", "gap"),
         "returns+contiguous": ("ret", "contiguous"), "all": ("ret", "gap", "contiguous")}


def relabel(dataset, split, seq, r, fix):
    from oracletrack.tracker.oracle import SeqOracle
    orc = SeqOracle(dataset, split, seq)
    r = r.copy(); fr = r[:, 0].astype(int)
    hist = defaultdict(list)
    for f in np.unique(fr):
        idx = np.nonzero(fr == f)[0]; q = r[idx]
        box = np.column_stack([q[:, 2], q[:, 3], q[:, 2] + q[:, 4], q[:, 3] + q[:, 5]]).astype(np.float32)
        g = orc.match(int(f), box, q[:, 7].astype(int))
        for i, gid in zip(idx, g):
            if gid >= 0:
                hist[int(gid)].append((int(f), int(i), int(r[i, 1])))
    used = defaultdict(set)
    for f, t in zip(fr, r[:, 1].astype(int)):
        used[int(f)].add(int(t))
    n = dict(fixed=0, blocked=0)
    for h in hist.values():
        segs = []                                   # [tid, [(frame, row)]]
        for f, i, t in h:
            if segs and segs[-1][0] == t:
                segs[-1][1].append((f, i))
            else:
                segs.append([t, [(f, i)]])
        seen = {segs[0][0]}; L = segs[0][0]
        for (t0, a), (t1, b) in zip(segs, segs[1:]):
            kind = "ret" if t1 in seen else ("gap" if b[0][0] - a[-1][0] > 1 else "contiguous")
            seen.add(t1)
            if kind in fix and L != t1:
                if any(L in used[f] for f, _ in b):
                    n["blocked"] += 1; L = t1
                else:
                    for f, i in b:
                        used[f].discard(t1); used[f].add(L); r[i, 1] = L
                    n["fixed"] += 1
            else:
                L = t1
    return r, n


def one(dataset):
    from oracletrack.eval.mot_eval import evaluate, load_result
    split = SPLITS[dataset][1]
    cfg = json.loads((P2 / "base" / "selected.json").read_text())[dataset]["cfg"]
    run_one(dict(exp="base_raw", name="base", dataset=dataset, split=split, tag="yolo11s", cfg=cfg, keep_raw=True))
    raw = P2 / "base_raw" / dataset / "base" / "raw"
    out = {}
    for name, fix in FIXES.items():
        with tempfile.TemporaryDirectory() as d:
            tot = dict(fixed=0, blocked=0)
            for seq in list_seqs(dataset, split):
                r, n = relabel(dataset, split, seq, load_result(raw / f"{seq}.txt"), fix)
                np.savetxt(Path(d) / f"{seq}.txt", r, fmt=["%d", "%d", "%.2f", "%.2f", "%.2f", "%.2f", "%.4f", "%d"], delimiter=",")
                for k in tot: tot[k] += n[k]
            o = evaluate(dataset, split, d, cores=1)["overall"]
        out[name] = dict(HOTA=o["HOTA"], AssA=o["AssA"], IDF1=o["IDF1"], IDSW=o["IDSW"], **tot)
    write_json(P2 / "attribution" / f"{dataset}.json", out)
    return dataset, out


if __name__ == "__main__":
    rows = []
    with ProcessPoolExecutor(4) as ex:
        for d, out in ex.map(one, ["visdrone", "mot17", "mot20", "uavdt"]):
            b = out["none"]["HOTA"]
            for k, v in out.items():
                rows.append([d, k, round(v["HOTA"], 2), round(v["HOTA"] - b, 2), round(v["AssA"], 2), round(v["IDF1"], 2), v["IDSW"], v["fixed"], v["blocked"]])
                print(*rows[-1], flush=True)
    with open(ROOT / "results" / "tables" / "phase2_attribution.csv", "w", newline="") as f:
        c = csv.writer(f); c.writerow(["dataset", "fixed_category", "HOTA", "gain", "AssA", "IDF1", "IDSW", "segments_relabeled", "segments_blocked"]); c.writerows(rows)
