"""Phase 2 (review response): what blocks a counterfactual repair?

The attribution study (scripts/phase2_attribution.py) calls a repair "blocked" when the id an object held before
its identity change is used by another box in a frame of the new segment. A reviewer asked whether "blocked" is
really an exchange. This script reads the stored Base output on the tuning splits (results/phase2/base_raw) and,
for every identity change of every ground-truth object (object o moves from id L to id t), looks at the first frame
of the new segment in which L is held by another box, and classifies that box:
  exchange       it overlaps another object o2 whose previous id (its last id before that frame) was t: o and o2 swapped ids
  other_object   it overlaps another object o2 that did not hold t (o2 took L, a one-way take-over)
  unmatched      it overlaps no ground-truth object (L continued on a false positive or a drifted box)
  free           L is not held by any box during the new segment (the repair would not be blocked)
Same matching as the attribution study (IoU >= 0.5, one-to-one, same class). Detections and ids are not changed.
Usage: python scripts/phase2_exchanges.py   ->  results/phase2/attribution/exchanges.json, results/tables/phase2_exchanges.csv
"""
import csv, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from pipeline import SPLITS
from oracletrack.data.convert import list_seqs
from oracletrack.tracker.run2 import P2
from oracletrack.utils import write_json

KINDS = ["exchange", "other_object", "unmatched", "free"]


def seq_counts(dataset, split, seq, r):
    from oracletrack.tracker.oracle import SeqOracle
    orc = SeqOracle(dataset, split, seq)
    fr = r[:, 0].astype(int); tid = r[:, 1].astype(int)
    gid_of = np.full(len(r), -1)
    for f in np.unique(fr):
        idx = np.nonzero(fr == f)[0]; q = r[idx]
        box = np.column_stack([q[:, 2], q[:, 3], q[:, 2] + q[:, 4], q[:, 3] + q[:, 5]]).astype(np.float32)
        gid_of[idx] = orc.match(int(f), box, q[:, 7].astype(int))
    holder = defaultdict(dict)                       # frame -> track id -> gt id of the box holding it (-1 = none)
    hist = defaultdict(list)                         # gt id -> [(frame, track id)]
    for i in np.argsort(fr, kind="stable"):
        holder[fr[i]][tid[i]] = int(gid_of[i])
        if gid_of[i] >= 0:
            hist[int(gid_of[i])].append((int(fr[i]), int(tid[i])))
    def prev_id(g, f):                               # last id object g held strictly before frame f
        h = hist.get(g, []); p = None
        for ff, t in h:
            if ff >= f: break
            p = t
        return p
    c = Counter(); ck = defaultdict(Counter)
    for g, h in hist.items():
        segs = []
        for f, t in h:
            if segs and segs[-1][0] == t: segs[-1][1].append(f)
            else: segs.append([t, [f]])
        seen = {segs[0][0]}
        for (L, a), (t, b) in zip(segs, segs[1:]):
            kind = "ret" if t in seen else ("gap" if b[0] - a[-1] > 1 else "contiguous")
            seen.add(t)
            k = "free"
            for f in b:
                if L in holder[f]:
                    g2 = holder[f][L]
                    k = "unmatched" if g2 < 0 else ("exchange" if prev_id(g2, f) == t else "other_object")
                    break
            c[k] += 1; ck[kind][k] += 1
    return c, ck


def one(dataset):
    from oracletrack.eval.mot_eval import load_result
    split = SPLITS[dataset][1]; raw = P2 / "base_raw" / dataset / "base" / "raw"
    tot = Counter(); by = defaultdict(Counter)
    for seq in list_seqs(dataset, split):
        c, ck = seq_counts(dataset, split, seq, load_result(raw / f"{seq}.txt"))
        tot.update(c)
        for k, v in ck.items(): by[k].update(v)
    return dataset, dict(all={k: tot[k] for k in KINDS}, by_change={k: {kk: v[kk] for kk in KINDS} for k, v in by.items()})


if __name__ == "__main__":
    out, rows = {}, []
    with ProcessPoolExecutor(4) as ex:
        for d, o in ex.map(one, ["visdrone", "mot17", "mot20", "uavdt"]):
            out[d] = o; n = sum(o["all"].values()); blocked = n - o["all"]["free"]
            rows.append([d, n, blocked] + [o["all"][k] for k in KINDS])
            print(d, "changes", n, "blocked", blocked, o["all"], flush=True)
    write_json(P2 / "attribution" / "exchanges.json", out)
    with open(ROOT / "results" / "tables" / "phase2_exchanges.csv", "w", newline="") as f:
        c = csv.writer(f); c.writerow(["dataset", "identity_changes", "blocked"] + KINDS); c.writerows(rows)
