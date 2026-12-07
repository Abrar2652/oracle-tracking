"""Stage 2: train the appearance projection and the GCN on cached detections (detector frozen).

One optimisation step = one window of K consecutive frames (original paper, Sec. Training Procedure). For each pair
of consecutive frames (t-1, t) in the window a graph is built (joint: nodes of both frames; within: one graph
per frame), all pairs of the window are stacked into one block-diagonal graph, and the losses are summed.

Variant P (paper-faithful, no identity labels)
  L_assoc = sum_{(i,j) in E_t} w_ij ||g_i - g_j||^2
  L_temp  = sum_{(i,j) in M_t} ||g_i^t - g_j^{t-1}||^2,  M_t = gated Hungarian matches of the model's own embeddings
Variant S (identity-supervised)
  L_assoc -> symmetric InfoNCE over ground-truth identities between frames t-1 and t (temperature 0.1)
  L_temp  -> mean ||g_i^t - g_j^{t-1}||^2 over ground-truth matches (L2-normalised embeddings)
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from oracletrack.data.convert import SPECS, list_seqs, load_gt, proc_dir
from oracletrack.detector.cache import load_cache
from oracletrack.graph.build import edge_weights, knn_radius, neighbours_to_edges, normalised_adjacency
from oracletrack.graph.model import DEPTH_TO_HIDDEN, GCN, save_model
from oracletrack.tracker.gcn_tracker import VEL_FEAT_SCALE, TrackerCfg, centres, gated_hungarian, iou_matrix
from oracletrack.utils import run_info, write_json


@dataclass
class TrainCfg:
    dataset: str = "visdrone"
    split: str = "train"
    tag: str = "yolo11s"
    variant: str = "S"            # P | S
    graph_mode: str = "joint"     # joint | within
    K: int = 8
    epochs: int = 5
    lr: float = 1e-3
    lam_assoc: float = 0.15
    lam_temp: float = 0.05
    tau: float = 0.1
    depth: int = 3
    dropout: float = 0.2
    use_velocity: bool = True
    min_conf: float = 0.1         # detections below this score are not used for training
    seed: int = 0
    device: str = "cuda"
    tracker: dict = field(default_factory=lambda: TrackerCfg().to_dict())   # k, r, alpha, beta, gamma, gates, ...


def track_class_map(dataset):
    """Detector class id -> tracking class id (uavdt merges all vehicle classes into one)."""
    spec = SPECS[dataset]
    if dataset == "uavdt":
        return {c: 1 for c in spec["det_classes"]}
    return {c: c for c in spec["track_classes"]}


def load_frames(dataset, split, tag, min_conf=0.1, seqs=None):
    """Per sequence: list over frames of dict(box, conf, cls, feat, gid, vel). gid = matched ground-truth track id
    (IoU >= 0.5, Hungarian) or -1. vel = label-free provisional velocity from an IoU pre-match to the previous frame."""
    cmap = track_class_map(dataset)
    gate = TrackerCfg().iou_gate
    out = {}
    for seq in (seqs or list_seqs(dataset, split)):
        c = load_cache(dataset, split, seq, tag)
        gt = load_gt(dataset, split, seq)
        wh_ = c["box"][:, 2:] - c["box"][:, :2]
        keep = (c["conf"] >= min_conf) & np.isin(c["cls"], list(cmap)) & (wh_[:, 0] >= 1) & (wh_[:, 1] >= 1)
        fr, box, conf, feat = c["frame"][keep], c["box"][keep], c["conf"][keep], c["feat"][keep]
        cls = np.array([cmap[int(k)] for k in c["cls"][keep]], int)
        frames, prev = [], None
        order = np.argsort(fr, kind="stable"); bounds = np.searchsorted(fr[order], np.arange(1, int(c["n_frames"]) + 2))
        gorder = np.argsort(gt[:, 0], kind="stable"); gb = np.searchsorted(gt[gorder, 0], np.arange(1, int(c["n_frames"]) + 2))
        for f in range(int(c["n_frames"])):
            idx = order[bounds[f]:bounds[f + 1]]
            b = box[idx]; g = gt[gorder[gb[f]:gb[f + 1]]]
            gid = np.full(len(b), -1, int)
            if len(b) and len(g):
                gx = np.column_stack([g[:, 2], g[:, 3], g[:, 2] + g[:, 4], g[:, 3] + g[:, 5]])
                iou = iou_matrix(b, gx)
                r, cc = gated_hungarian(1 - iou, iou >= 0.5)
                gid[r] = g[cc, 1].astype(int)
            vel = np.zeros((len(b), 2), np.float32)
            if prev is not None and len(b) and len(prev["box"]):
                iou = iou_matrix(b, prev["box"])
                r, cc = gated_hungarian(1 - iou, (iou >= gate) & (cls[idx][:, None] == prev["cls"][None, :]))
                vel[r] = centres(b[r]) - centres(prev["box"][cc])
            cur = dict(box=b, conf=conf[idx], cls=cls[idx], feat=feat[idx].astype(np.float32), gid=gid, vel=vel)
            frames.append(cur); prev = cur
        out[seq] = dict(frames=frames, wh=(int(c["width"]), int(c["height"])))
    return out


def window_batch(model, frames, wh, t0, cfg: TrainCfg, tcfg: TrackerCfg, device):
    """Stack the K-1 consecutive frame pairs of one window into a block-diagonal graph."""
    W, H = wh
    s = tcfg.input_size / max(W, H)
    B, V, R, src_l, dst_l, pairs, off = [], [], [], [], [], [], 0
    for t in range(t0 + 1, t0 + cfg.K):
        a, b = frames[t], frames[t - 1]          # a: frame t, b: frame t-1
        na, nb = len(a["box"]), len(b["box"])
        if na == 0 or nb == 0:
            continue
        pb = b["box"] + np.concatenate([b["vel"], b["vel"]], 1)      # previous-frame nodes at their predicted position,
        box = np.concatenate([a["box"], pb]); vel = np.concatenate([a["vel"], b["vel"]])   # as track nodes are at inference
        pos = torch.as_tensor(centres(box) * s, dtype=torch.float32, device=device)
        if cfg.graph_mode == "joint":
            nbr = knn_radius(pos, tcfg.k, tcfg.r)
        else:
            nbr = torch.cat([knn_radius(pos[:na], tcfg.k, tcfg.r), torch.where((x := knn_radius(pos[na:], tcfg.k, tcfg.r)) >= 0, x + na, x)])
        sr, ds = neighbours_to_edges(nbr)
        src_l.append(sr + off); dst_l.append(ds + off)
        B.append(box); V.append(vel); R.append(np.concatenate([a["feat"], b["feat"]]))
        pairs.append((off, na, nb, a, dict(b, box=pb))); off += na + nb
    if not pairs:
        return None
    box = torch.as_tensor(np.concatenate(B), dtype=torch.float32, device=device)
    vs = torch.as_tensor(np.concatenate(V), dtype=torch.float32, device=device) * s
    raw = torch.as_tensor(np.concatenate(R), dtype=torch.float32, device=device)
    c = torch.stack([(box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2], 1)
    whT = torch.tensor([W, H], dtype=torch.float32, device=device)
    geom = torch.cat([c / whT, (box[:, 2:] - box[:, :2]) / whT, vs / VEL_FEAT_SCALE], 1)
    f = model.project(raw)
    src, dst = torch.cat(src_l), torch.cat(dst_l)
    w = edge_weights(c * s, vs, f, src, dst, tcfg.alpha, tcfg.beta, tcfg.gamma, tcfg.constant_edges)
    A = normalised_adjacency(off, src, dst, w)
    g = model(geom, f, A)
    return g, (src, dst, w), pairs


def losses(g, edges, pairs, cfg: TrainCfg, tcfg: TrackerCfg):
    src, dst, w = edges
    zero = g.sum() * 0
    la, lt = zero, zero
    if cfg.variant == "P":
        la = (w * ((g[src] - g[dst]) ** 2).sum(1)).sum()
        gn = F.normalize(g.detach(), dim=1).cpu().numpy()
        for off, na, nb, a, b in pairs:
            cosd = 1 - gn[off:off + na] @ gn[off + na:off + na + nb].T
            iou = iou_matrix(a["box"], b["box"])
            valid = (cosd <= tcfg.cos_gate) & (iou >= tcfg.iou_gate) & (a["cls"][:, None] == b["cls"][None, :])
            r, c = gated_hungarian(tcfg.mu * cosd + (1 - tcfg.mu) * (1 - iou), valid)
            if len(r):
                lt = lt + ((g[off + r] - g[off + na + c]) ** 2).sum()
    else:
        gn = F.normalize(g, dim=1)
        n_pos = 0
        for off, na, nb, a, b in pairs:
            same = (a["gid"][:, None] == b["gid"][None, :]) & (a["gid"][:, None] >= 0)
            r, c = np.nonzero(same)
            if len(r) == 0:
                continue
            ga, gb = gn[off:off + na], gn[off + na:off + na + nb]
            logits = ga @ gb.t() / cfg.tau
            rt = torch.as_tensor(r, device=g.device); ct = torch.as_tensor(c, device=g.device)
            la = la + F.cross_entropy(logits[rt], ct, reduction="sum") + F.cross_entropy(logits.t()[ct], rt, reduction="sum")
            lt = lt + ((ga[rt] - gb[ct]) ** 2).sum()
            n_pos += len(r)
        if n_pos:
            la = la / (2 * n_pos); lt = lt / n_pos
    return la, lt


def train(cfg: TrainCfg, out_dir: Path, data=None):
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    dev = cfg.device
    tcfg = TrackerCfg(**cfg.tracker)
    data = data or load_frames(cfg.dataset, cfg.split, cfg.tag, cfg.min_conf)
    raw_dim = next(iter(data.values()))["frames"][0]["feat"].shape[1]
    model = GCN(raw_dim=raw_dim, hidden=DEPTH_TO_HIDDEN[cfg.depth], dropout=cfg.dropout, use_velocity=cfg.use_velocity).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    windows = [(seq, t0) for seq, d in data.items() for t0 in range(0, len(d["frames"]) - cfg.K + 1, cfg.K)]
    rng = np.random.default_rng(cfg.seed)
    log = []; t_start = time.time()
    for ep in range(cfg.epochs):
        model.train()
        tot = np.zeros(3); n = 0
        for wi in rng.permutation(len(windows)):
            seq, t0 = windows[wi]
            # random window phase so that later epochs see different frame groupings
            t0 = min(t0 + int(rng.integers(0, cfg.K)), len(data[seq]["frames"]) - cfg.K)
            out = window_batch(model, data[seq]["frames"], data[seq]["wh"], t0, cfg, tcfg, dev)
            if out is None or out[0].shape[0] < 2:
                continue
            la, lt = losses(*out, cfg, tcfg)
            loss = cfg.lam_assoc * la + cfg.lam_temp * lt
            if not loss.requires_grad:
                continue
            opt.zero_grad(); loss.backward(); opt.step()
            tot += [loss.item(), float(la), float(lt)]; n += 1
        log.append(dict(epoch=ep + 1, loss=tot[0] / max(n, 1), l_assoc=tot[1] / max(n, 1), l_temp=tot[2] / max(n, 1), steps=n,
                        seconds=time.time() - t_start))
        print(json.dumps(log[-1]), flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_model(model, out_dir / "gcn.pt", extra=dict(train_cfg=asdict(cfg)))
    info = run_info(asdict(cfg), cfg.seed)
    info.update(train_log=log, train_seconds=time.time() - t_start, n_windows=len(windows), n_params=model.n_params(),
                n_params_gcn=sum(p.numel() for p in model.layers.parameters()), n_params_proj=sum(p.numel() for p in model.proj.parameters()))
    write_json(out_dir / "train_info.json", info)
    return model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    for k, v in asdict(TrainCfg()).items():
        if k != "tracker":
            ap.add_argument(f"--{k}", type=(lambda x: x.lower() == "true") if isinstance(v, bool) else type(v), default=v)
    a = vars(ap.parse_args()); out = Path(a.pop("out"))
    train(TrainCfg(**a), out)
