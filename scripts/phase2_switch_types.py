"""Phase 2 diagnostic: what kind of identity changes does a run contain?

Each detection in a result file is given the ground-truth identity it overlaps (IoU >= 0.5, as in the oracle).
For every ground-truth identity the sequence of track ids is read in time order. A change of track id is
- "return"  if the new track id was held by this identity before (two tracks alternate on one object),
- "gap"     if at least one frame without a matched box lies between the two boxes, and it is not a return,
- "contiguous" otherwise (the id changes between consecutive frames).
Usage: python scripts/phase2_switch_types.py <dataset> <row> [<row> ...]
"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from pipeline import SPLITS
from oracletrack.data.convert import list_seqs
from oracletrack.eval.experiment import RESULTS
from oracletrack.eval.mot_eval import load_result
from oracletrack.tracker.oracle import SeqOracle


def switch_types(dataset, res_dir, split=None):
    split = split or SPLITS[dataset][1]
    n = dict(changes=0, ret=0, gap=0, contiguous=0, boxes=0)
    for seq in list_seqs(dataset, split):
        orc = SeqOracle(dataset, split, seq); r = load_result(Path(res_dir) / f"{seq}.txt")
        hist = defaultdict(list)
        for f in np.unique(r[:, 0]).astype(int):
            q = r[r[:, 0] == f]
            box = np.column_stack([q[:, 2], q[:, 3], q[:, 2] + q[:, 4], q[:, 3] + q[:, 5]]).astype(np.float32)
            g = orc.match(f, box, q[:, 7].astype(int))
            for gid, tid in zip(g, q[:, 1].astype(int)):
                if gid >= 0:
                    hist[int(gid)].append((f, int(tid)))
        for h in hist.values():
            seen = {h[0][1]}; n["boxes"] += len(h)
            for (f0, t0), (f1, t1) in zip(h, h[1:]):
                if t1 != t0:
                    n["changes"] += 1
                    k = "ret" if t1 in seen else ("gap" if f1 - f0 > 1 else "contiguous")
                    n[k] += 1
                seen.add(t1)
    return n


if __name__ == "__main__":
    d = sys.argv[1]
    for row in sys.argv[2:]:
        p = RESULTS / "phase2" / "oracles" / d / row
        s = switch_types(d, p / "raw"); (p / "switch_types.json").write_text(json.dumps(s))
        print(d, row, s, flush=True)
