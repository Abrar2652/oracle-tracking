"""Diagnostic (review response, hard negatives): same test as scripts/embedding_quality.py, but each query only
chooses among the K = 5 same-class detections of frame t whose centers are nearest to the query box center (the true
match is always included), i.e. among its spatial neighbors, the nodes a GCN layer averages over.
Result: results/diagnostics/embedding_quality_hard.json

Original description: how well does each embedding identify the same object across frames, independent of the tracker?

For validation frames t and t+g (g = 1 and g = 10), detections (score >= 0.25) are matched to ground truth
(IoU >= 0.5, same class). For every detection in frame t+g whose object was also detected in frame t, the most
similar detection of the same class in frame t is retrieved by cosine similarity. Top-1 accuracy = share of queries
whose retrieved detection has the same ground-truth identity. Chance = one over the number of same-class candidates
(reported). Embeddings: raw pooled detector feature; trained projection f; GCN output on the graph of the frame's
detections (zero velocity input), for variants S and P, seed 0. The main models are trained on the joint graph
(detections plus tracks), so the within-frame ablation model of S is included where it exists: it is trained on
exactly the kind of graph this test builds. No position is used at retrieval time by raw and
projection; the GCN sees box geometry as node input.

Usage: python scripts/embedding_quality.py   -> results/diagnostics/embedding_quality.json
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from pipeline import SPLITS, model_path  # noqa: E402
from oracletrack.data.convert import SPECS, list_seqs  # noqa: E402
from oracletrack.eval.mot_eval import clean_gt  # noqa: E402
from oracletrack.graph.model import load_model  # noqa: E402
from oracletrack.tracker.gcn_tracker import TrackerCfg, build_inputs, iou_matrix  # noqa: E402
from oracletrack.tracker.run import iter_frames  # noqa: E402
from oracletrack.utils import write_json  # noqa: E402

K = 5

if __name__ == "__main__":
    torch.set_num_threads(4)
    out = {}
    for ds in SPLITS:
        if not Path(model_path(ds, "S", 0)).exists():
            continue
        split = SPLITS[ds][1]
        models = {v: load_model(model_path(ds, v, 0)).eval() for v in "SP"}
        wf = ROOT / "results" / "models" / ds / "ablation" / "S_within_frame_graph_s0" / "gcn.pt"
        if wf.exists():      # the ablation model trained on within-frame graphs, which is the graph this test builds
            models["S, trained on within-frame graphs"] = load_model(wf).eval()
        tcfg = {v: TrackerCfg(**m.extra.get("train_cfg", {}).get("tracker", {})) for v, m in models.items()}
        hit = {}; n = {}; cand = {}
        for seq in list_seqs(ds, split):
            meta, it = iter_frames(ds, split, seq, "yolo11s", 0.25)
            gt = clean_gt(ds, split, seq)
            if SPECS[ds]["preproc"]:
                gt = gt[(gt[:, 6] != 0) & (gt[:, 7] == 1)]
            gcls = np.ones(len(gt), int) if ds == "uavdt" else gt[:, 7].astype(int)
            fr = []
            for f, box, conf, cls, feat in it:
                if f % 5 != 1 and (f - 1) % 5 != 1 and (f - 10) % 5 != 1:      # frames t = 1, 6, 11, ... plus their t+1 and t+10
                    fr.append(None); continue
                g = gt[gt[:, 0] == f]; gc = gcls[gt[:, 0] == f]; ident = np.full(len(box), -1, int)
                if len(box) and len(g):
                    gx = np.column_stack([g[:, 2], g[:, 3], g[:, 2] + g[:, 4], g[:, 3] + g[:, 5]])
                    io = np.where(cls[:, None] == gc[None, :], iou_matrix(box, gx), 0.0)
                    r, c = linear_sum_assignment(-io); k = io[r, c] >= 0.5; ident[r[k]] = g[c[k], 1].astype(int)
                emb = {}
                if len(box) >= 2:
                    with torch.no_grad():
                        emb["raw detector feature"] = F.normalize(torch.as_tensor(feat), dim=1).numpy()
                        for v, m in models.items():
                            geom, pf, A, _, _ = build_inputs(m, box, np.zeros((len(box), 2), np.float32), feat, meta["wh"], tcfg[v])
                            if v == "S":
                                emb["trained projection f (S)"] = F.normalize(pf, dim=1).numpy()
                            emb[f"GCN embedding ({v})"] = F.normalize(m(geom, pf, A), dim=1).numpy()
                fr.append((cls, ident, emb, box))
            for t in range(0, len(fr), 5):
                for gap in (1, 10):
                    if t + gap >= len(fr) or fr[t] is None or fr[t + gap] is None or not fr[t][2] or not fr[t + gap][2]:
                        continue
                    (c0, i0, e0, _), (c1, i1, e1, _) = fr[t], fr[t + gap]
                    q = np.flatnonzero((i1 >= 0) & np.isin(i1, i0[i0 >= 0]))
                    if not len(q):
                        continue
                    same = c1[q][:, None] == c0[None, :]
                    b0 = fr[t][3]; b1 = fr[t + gap][3]
                    ctr0 = (b0[:, :2] + b0[:, 2:]) / 2; ctr1 = (b1[q, :2] + b1[q, 2:]) / 2
                    dist = np.linalg.norm(ctr1[:, None] - ctr0[None], axis=2); dist = np.where(same, dist, np.inf)
                    truth = i0[None, :] == i1[q][:, None]
                    keep = np.zeros_like(same)
                    for r_ in range(len(q)):
                        nn = np.argsort(dist[r_])[:K]; keep[r_, nn[np.isfinite(dist[r_, nn])]] = True
                    same = same & (keep | truth)
                    for name in e0:
                        s = np.where(same, e1[name][q] @ e0[name].T, -2.0)
                        # ties (collapsed embeddings) are broken at random, not by index order
                        s = s + 1e-9 * np.random.default_rng(t).random(s.shape)
                        key = (name, gap)
                        hit[key] = hit.get(key, 0) + int((i0[s.argmax(1)] == i1[q]).sum()); n[key] = n.get(key, 0) + len(q)
                        cand[key] = cand.get(key, 0.0) + float((1.0 / same.sum(1)).sum())
        out[ds] = {f"{name} | gap {gap}": dict(embedding=name, gap=gap, queries=n[(name, gap)], top1=100 * hit[(name, gap)] / n[(name, gap)],
                                              chance=100 * cand[(name, gap)] / n[(name, gap)]) for (name, gap) in sorted(n)}
        for k, v in out[ds].items():
            print(ds, k, f"top1 {v['top1']:.1f}  chance {v['chance']:.1f}  n {v['queries']}", flush=True)
    write_json(ROOT / "results" / "diagnostics" / "embedding_quality_hard.json", out)
