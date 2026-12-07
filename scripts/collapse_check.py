"""Diagnostic: did the stage-2 embedding collapse?

For every trained model (variant, seed) the GCN embeddings of the detections (score >= 0.25) in 200 validation
frames (evenly spaced over the split's sequences, zero velocity input) are computed and three numbers reported:
  mean_norm        mean L2 norm of the raw 64-d embedding;
  mean_pair_cos    mean cosine similarity between two different detections of the same frame
                   (1.0 = every object has the same embedding, so the appearance term cannot tell objects apart);
  zero_frac        fraction of embeddings with norm below 1e-12, the floor of the L2 normalization (the normalized
                   vector is then ~0 and its cosine distance to anything is 1,
                   above the 0.35 gate, so nothing can be matched).
The final training losses are copied from train_info.json.

Usage: python scripts/collapse_check.py            -> results/diagnostics/collapse.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from pipeline import SPLITS  # noqa: E402
from oracletrack.data.convert import list_seqs  # noqa: E402
from oracletrack.graph.model import load_model  # noqa: E402
from oracletrack.tracker.gcn_tracker import TrackerCfg, build_inputs  # noqa: E402
from oracletrack.tracker.run import iter_frames  # noqa: E402
from oracletrack.utils import write_json  # noqa: E402

if __name__ == "__main__":
    torch.set_num_threads(4)
    out = {}
    for ds in SPLITS:
        mdir = ROOT / "results" / "models" / ds
        if not mdir.exists():
            continue
        split = SPLITS[ds][1]; seqs = list_seqs(ds, split); per = max(200 // len(seqs), 1)
        frames = []
        for seq in seqs:
            meta, it = iter_frames(ds, split, seq, "yolo11s", 0.25)
            fr = list(it); idx = np.linspace(0, len(fr) - 1, per).astype(int)
            frames += [(meta["wh"], fr[i]) for i in idx if len(fr[i][1]) >= 2]
        paths = [(f"{v}_s{s}", v, s, mdir / f"{v}_s{s}" / "gcn.pt") for v in "PS" for s in range(3)]
        paths += [(q.parent.name, q.parent.name[0], 0, q) for q in sorted((mdir / "ablation").glob("*_s0/gcn.pt"))]   # ablation models, seed 0
        for name, v, s, p in paths:
            if True:
                if not p.exists():
                    continue
                m = load_model(p); m.eval()
                tcfg = TrackerCfg(**m.extra.get("train_cfg", {}).get("tracker", {}))
                norms, cos, zero, n = [], [], 0, 0
                with torch.no_grad():
                    for wh, (_, box, conf, cls, feat) in frames:
                        geom, f, A, _, _ = build_inputs(m, box, np.zeros((len(box), 2), np.float32), feat, wh, tcfg)
                        g = m(geom, f, A); gn = F.normalize(g, dim=1); c = gn @ gn.T
                        k = len(box); norms.append(g.norm(dim=1).mean().item()); cos.append(((c.sum() - c.diag().sum()) / (k * (k - 1))).item())
                        zero += int((g.norm(dim=1) < 1e-12).sum()); n += k
                log = json.loads((p.parent / "train_info.json").read_text())["train_log"][-1]
                out[f"{ds}/{name}"] = dict(dataset=ds, model=name, variant=v, seed=s, frames=len(frames), detections=n, mean_norm=float(np.mean(norms)),
                                             mean_pair_cos=float(np.mean(cos)), zero_frac=zero / max(n, 1),
                                             final_l_assoc=log.get("l_assoc"), final_l_temp=log.get("l_temp"))
                print(f"{ds}/{name}", {k: (round(x, 6) if isinstance(x, float) else x) for k, x in out[f"{ds}/{name}"].items() if k not in ("dataset", "variant", "seed")}, flush=True)
    write_json(ROOT / "results" / "diagnostics" / "collapse.json", out)
