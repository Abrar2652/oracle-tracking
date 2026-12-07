"""GCN-Track online tracker.

The original paper's inference algorithm never assigns identities; this module supplies the missing tracker
constant-velocity prediction, graph over detections and track states, GCN embeddings,
gated Hungarian matching on cost = mu*(1-cos) + (1-mu)*(1-IoU), track birth and death.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from oracletrack.graph.build import (IncrementalNeighbours, edge_weights, knn_radius, neighbours_to_edges,
                                   normalised_adjacency)

BIG = 1e6
VEL_FEAT_SCALE = 10.0  # node-feature velocity = (pixels per frame at detector-input scale) / 10


@dataclass
class TrackerCfg:
    k: int = 8
    r: float = 80.0
    eps: float = 4.0
    alpha: float = 0.01
    beta: float = 0.1
    gamma: float = 0.5
    constant_edges: bool = False
    cos_gate: float = 0.35
    iou_gate: float = 0.25
    mu: float = 0.5
    buffer: int = 3
    det_thresh: float = 0.25
    birth_thresh: float = 0.4
    graph_mode: str = "joint"      # joint: detections + track states; within: detections only
    embed: str = "gcn"             # gcn | proj (trained projection f) | raw (pooled detector feature)
    class_aware: bool = True
    input_size: int = 640          # pixel quantities (r, eps, alpha, beta) are defined at this scale
    device: str = "cpu"

    def to_dict(self):
        return asdict(self)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a (n,4), b (m,4) xyxy -> (n,m) IoU."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return (inter / (aa[:, None] + ab[None, :] - inter + 1e-9)).astype(np.float32)


def gated_hungarian(cost: np.ndarray, valid: np.ndarray):
    """Minimum-cost matching restricted to valid pairs. Returns (rows, cols) index arrays."""
    if cost.size == 0 or not valid.any():
        return np.zeros(0, int), np.zeros(0, int)
    c = np.where(valid, cost, BIG)
    r, c_ = linear_sum_assignment(c)
    keep = valid[r, c_]
    return r[keep], c_[keep]


def centres(b):
    return np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1)


def build_inputs(model, boxes, vel, raw, wh, cfg: TrackerCfg, nbr=None, device="cpu"):
    """Shared by training and inference. boxes (n,4) xyxy and vel (n,2) in original pixels; raw (n,raw_dim).
    Returns geom, f, A_hat, (src, dst, w), scaled positions."""
    W, H = wh
    s = cfg.input_size / max(W, H)
    b = torch.as_tensor(boxes, dtype=torch.float32, device=device)
    v = torch.as_tensor(vel, dtype=torch.float32, device=device)
    c = torch.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1)
    pos, vs = c * s, v * s
    geom = torch.cat([c / torch.tensor([W, H], device=device), (b[:, 2:] - b[:, :2]) / torch.tensor([W, H], device=device),
                      vs / VEL_FEAT_SCALE], 1)
    f = model.project(torch.as_tensor(raw, dtype=torch.float32, device=device))
    if nbr is None:
        nbr = knn_radius(pos, cfg.k, cfg.r)
    src, dst = neighbours_to_edges(nbr)
    w = edge_weights(pos, vs, f, src, dst, cfg.alpha, cfg.beta, cfg.gamma, cfg.constant_edges)
    A = normalised_adjacency(b.shape[0], src, dst, w)
    return geom, f, A, (src, dst, w), pos


class GCNTracker:
    def __init__(self, model, cfg: TrackerCfg, wh: tuple[int, int]):
        self.model, self.cfg, self.wh = model, cfg, wh
        self.dev = cfg.device
        raw_dim = model.cfg["raw_dim"] if model is not None else 0
        self.raw_dim = raw_dim
        self.box = np.zeros((0, 4), np.float32); self.vel = np.zeros((0, 2), np.float32)
        self.feat = np.zeros((0, raw_dim), np.float32); self.emb = None
        self.cls = np.zeros(0, int); self.miss = np.zeros(0, int); self.ids = np.zeros(0, int)
        self.next_id = 1
        self.frame = 0
        self.cache = IncrementalNeighbours(cfg.k, cfg.r, cfg.eps)
        self.t = dict(graph=0.0, gcn=0.0, assoc=0.0, frames=0, nodes=0)
        self.record = False            # analysis hook: keep the pre-update state of each frame in self.dbg
        self.dbg = None

    # ------------------------------------------------------------------
    def _embed(self, boxes, vel, raw, keys):
        """Embeddings for a node set. Returns (n, d) float32 numpy, L2-normalised."""
        cfg = self.cfg
        n = len(boxes)
        if n == 0:
            return np.zeros((0, 1), np.float32)
        if cfg.embed == "raw":
            e = torch.as_tensor(raw, dtype=torch.float32)
            return F.normalize(e, dim=1).numpy()
        with torch.no_grad():
            if cfg.embed == "proj":
                e = self.model.project(torch.as_tensor(raw, dtype=torch.float32, device=self.dev))
                return F.normalize(e, dim=1).cpu().numpy()
            t0 = time.perf_counter()
            s = cfg.input_size / max(self.wh)
            pos = torch.as_tensor(centres(boxes) * s, dtype=torch.float32, device=self.dev)
            nbr = self.cache.update(keys, pos)
            geom, f, A, edges, _ = build_inputs(self.model, boxes, vel, raw, self.wh, cfg, nbr=nbr, device=self.dev)
            t1 = time.perf_counter()
            g = self.model(geom, f, A)
            e = F.normalize(g, dim=1).cpu().numpy()
            t2 = time.perf_counter()
            self.t["graph"] += t1 - t0; self.t["gcn"] += t2 - t1; self.t["nodes"] += n
            self._last_graph = (edges, pos, keys)
        return e

    # ------------------------------------------------------------------
    def update(self, boxes, conf, cls, raw):
        """boxes (n,4) xyxy original pixels. Returns (m,7) rows [x1,y1,x2,y2,id,conf,cls]."""
        cfg = self.cfg
        self.frame += 1; self.t["frames"] += 1
        keep = conf >= cfg.det_thresh
        boxes, conf, cls, raw = boxes[keep].astype(np.float32), conf[keep], cls[keep].astype(int), raw[keep]
        nD, nT = len(boxes), len(self.ids)

        ta = time.perf_counter()
        pbox = self.box + np.concatenate([self.vel, self.vel], 1)          # constant-velocity prediction
        iou = iou_matrix(boxes, pbox)
        same = (cls[:, None] == self.cls[None, :]) if cfg.class_aware else np.ones((nD, nT), bool)
        # provisional motion for detections: IoU-only pre-match against predicted tracks
        dvel = np.zeros((nD, 2), np.float32)
        prov = np.full(nD, -1, int)
        if nD and nT:
            r, c = gated_hungarian(1 - iou, (iou >= cfg.iou_gate) & same)
            dvel[r] = (centres(boxes[r]) - centres(self.box[c])) / (self.miss[c][:, None] + 1)
            prov[r] = self.ids[c]
        self.t["assoc"] += time.perf_counter() - ta

        # embeddings
        if cfg.graph_mode == "joint" and cfg.embed == "gcn":
            keys = [("d", int(p)) if p >= 0 else ("n", self.frame, i) for i, p in enumerate(prov)] + \
                   [("t", int(i)) for i in self.ids]
            e = self._embed(np.concatenate([boxes, pbox]), np.concatenate([dvel, self.vel]),
                            np.concatenate([raw, self.feat]) if nT else raw, keys)
            eD, eT = e[:nD], e[nD:]
        else:
            keys = [("d", int(p)) if p >= 0 else ("n", self.frame, i) for i, p in enumerate(prov)]
            eD = self._embed(boxes, dvel, raw, keys)
            eT = self.emb if (self.emb is not None and nT) else np.zeros((0, eD.shape[1]), np.float32)

        ta = time.perf_counter()
        mr, mc = np.zeros(0, int), np.zeros(0, int)
        if nD and nT:
            cosd = 1.0 - eD @ eT.T
            valid = (cosd <= cfg.cos_gate) & (iou >= cfg.iou_gate) & same
            cost = cfg.mu * cosd + (1 - cfg.mu) * (1 - iou)
            mr, mc = gated_hungarian(cost, valid)

        out_ids = np.full(nD, -1, int)
        if self.record:
            self.dbg = dict(boxes=boxes, pbox=pbox.copy(), dvel=dvel, tvel=self.vel.copy(), raw=raw, tfeat=self.feat.copy(), eD=eD,
                            eT=np.array(eT), tids=self.ids.copy(), tmiss=self.miss.copy(), iou=iou, out_ids=out_ids)
        # matched tracks
        if len(mr):
            self.vel[mc] = (centres(boxes[mr]) - centres(self.box[mc])) / (self.miss[mc][:, None] + 1)
            self.box[mc] = boxes[mr]; self.feat[mc] = raw[mr]; self.miss[mc] = 0
            if self.emb is not None:
                self.emb[mc] = eD[mr]
            out_ids[mr] = self.ids[mc]
        # unmatched tracks coast, then die after the buffer
        um = np.ones(nT, bool); um[mc] = False
        self.box[um] = pbox[um]; self.miss[um] += 1
        alive = self.miss <= cfg.buffer
        self._keep(alive)
        # births
        ud = (out_ids < 0) & (conf >= cfg.birth_thresh)
        nb = int(ud.sum())
        if nb:
            new_ids = np.arange(self.next_id, self.next_id + nb); self.next_id += nb
            out_ids[ud] = new_ids
            self.box = np.concatenate([self.box, boxes[ud]]); self.vel = np.concatenate([self.vel, np.zeros((nb, 2), np.float32)])
            self.feat = np.concatenate([self.feat, raw[ud]]) if len(self.feat) else raw[ud].astype(np.float32)
            self.cls = np.concatenate([self.cls, cls[ud]]); self.miss = np.concatenate([self.miss, np.zeros(nb, int)])
            self.ids = np.concatenate([self.ids, new_ids])
            self.emb = eD[ud].copy() if (self.emb is None or len(self.emb) == 0) else np.concatenate([self.emb, eD[ud]])
        self.t["assoc"] += time.perf_counter() - ta
        m = out_ids >= 0
        return np.concatenate([boxes[m], out_ids[m, None], conf[m, None], cls[m, None]], 1)

    def _keep(self, alive):
        self.box, self.vel, self.feat = self.box[alive], self.vel[alive], self.feat[alive]
        self.cls, self.miss, self.ids = self.cls[alive], self.miss[alive], self.ids[alive]
        if self.emb is not None:
            self.emb = self.emb[alive]

    def timing(self):
        f = max(self.t["frames"], 1)
        return dict(graph_ms=1e3 * self.t["graph"] / f, gcn_ms=1e3 * self.t["gcn"] / f, assoc_ms=1e3 * self.t["assoc"] / f,
                    frames=self.t["frames"], nodes_per_frame=self.t["nodes"] / f,
                    recompute_frac=self.cache.n_recomputed / max(self.cache.n_nodes, 1))
