"""Phase 2, Step 1: headroom oracles on top of the no-GCN tracker.

`OracleTracker` with every switch off reproduces `GCNTracker(embed="raw")` row for row (tests/test_oracle.py).
Each switch replaces one decision of the tracker with ground truth. Used on tuning splits only.

Switches
- assoc = "gt"       a detection that overlaps a ground-truth box (IoU >= 0.5, one-to-one, same class) joins the
                     track that last held that ground-truth identity, however long ago; it never joins another
                     track. Detections without a ground-truth box are matched by the normal rule.
- pos = "gt_lost"    the predicted box of a track that was unmatched in the previous frame is the ground-truth box
                     of the identity it last held (if that identity is annotated in the current frame).
- pos = "gt_all"     the same for every track, matched or not.
- cam = "gt_median"  before prediction every track box is shifted by the component-wise median displacement of all
                     ground-truth boxes present in the previous and the current frame.
- cam = "image"      before prediction every track box is warped by the similarity transform registered between
                     the two images on background pixels (ground-truth boxes masked out); scripts/phase2_cmc.py.
- buffer             frames a track may stay unmatched (the base tracker uses 3).

A track's ground-truth identity is the identity of the last ground-truth-overlapping detection matched to it.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from oracletrack.data.convert import SPECS, load_gt, proc_dir
from oracletrack.tracker.gcn_tracker import centres, gated_hungarian, iou_matrix

INF_BUFFER = 10 ** 9


@dataclass
class OracleCfg:
    det_thresh: float = 0.25
    birth_thresh: float = 0.4
    mu: float = 0.5
    cos_gate: float = 0.35
    iou_gate: float = 0.25
    buffer: int = 3
    class_aware: bool = True
    assoc: str = "base"     # base | gt
    pos: str = "cv"         # cv | gt_lost | gt_all
    cam: str = "none"       # none | gt_median | image

    def to_dict(self):
        return asdict(self)


def cmc_path(dataset, split, seq, kind="oracle"):
    """kind: "oracle" (ground-truth boxes masked) or "image" (detections masked, usable at test time)."""
    return proc_dir(dataset) / f"cmc_{kind}" / split / f"{seq}.npy"


class SeqOracle:
    """Ground truth of one sequence, indexed for the oracle switches. Uses every annotated row (also rows that the
    evaluation ignores), because the oracles need positions, not scores."""

    def __init__(self, dataset, split, seq, cam="none"):
        gt = load_gt(dataset, split, seq)
        self.class_aware = len(SPECS[dataset]["track_classes"]) > 1 or not SPECS[dataset]["preproc"]
        self.fr = {}
        fr = gt[:, 0].astype(int)
        for f in np.unique(fr):
            g = gt[fr == f]
            xyxy = np.column_stack([g[:, 2], g[:, 3], g[:, 2] + g[:, 4], g[:, 3] + g[:, 5]]).astype(np.float32)
            ids = g[:, 1].astype(int)
            self.fr[int(f)] = (ids, xyxy, g[:, 7].astype(int), {int(i): k for k, i in enumerate(ids)})
        self.warp = np.load(cmc_path(dataset, split, seq)) if cam == "image" else None

    def match(self, f, boxes, cls, thr=0.5):
        """Ground-truth identity of each detection (-1 if none): one-to-one, IoU >= thr, same class where class-aware."""
        out = np.full(len(boxes), -1, int)
        if f not in self.fr or len(boxes) == 0:
            return out
        ids, xyxy, gcls, _ = self.fr[f]
        iou = iou_matrix(boxes, xyxy)
        ok = iou >= thr
        if self.class_aware:
            ok &= cls[:, None] == gcls[None, :]
        if ok.any():
            r, c = linear_sum_assignment(np.where(ok, 1 - iou, 1e6))
            k = ok[r, c]
            out[r[k]] = ids[c[k]]
        return out

    def box(self, f, gid):
        e = self.fr.get(f)
        if e is None:
            return None
        k = e[3].get(int(gid))
        return None if k is None else e[1][k]

    def cam(self, f, mode):
        """2x3 transform taking frame f-1 coordinates to frame f coordinates."""
        A = np.array([[1, 0, 0], [0, 1, 0]], np.float64)
        if mode == "image":
            return self.warp[f - 1] if 1 <= f <= len(self.warp) else A
        a, b = self.fr.get(f - 1), self.fr.get(f)
        if a is None or b is None:
            return A
        common = [i for i in b[3] if i in a[3]]
        if not common:
            return A
        d = centres(b[1][[b[3][i] for i in common]]) - centres(a[1][[a[3][i] for i in common]])
        A[:, 2] = np.median(d, 0)
        return A


class OracleTracker:
    def __init__(self, cfg: OracleCfg, orc: SeqOracle | None, raw_dim: int):
        self.cfg, self.orc = cfg, orc
        self.box = np.zeros((0, 4), np.float32); self.vel = np.zeros((0, 2), np.float32)
        self.emb = np.zeros((0, raw_dim), np.float32)
        self.cls = np.zeros(0, int); self.miss = np.zeros(0, int); self.ids = np.zeros(0, int)
        self.gid = np.zeros(0, int); self.gtpos = np.zeros(0, bool)
        self.next_id = 1

    def update(self, f, boxes, conf, cls, raw):
        cfg, orc = self.cfg, self.orc
        keep = conf >= cfg.det_thresh
        boxes, conf, cls, raw = boxes[keep].astype(np.float32), conf[keep], cls[keep].astype(int), raw[keep].astype(np.float32)
        nD, nT = len(boxes), len(self.ids)
        eD = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
        dgid = orc.match(f, boxes, cls) if orc is not None else np.full(nD, -1, int)

        if cfg.cam != "none" and nT:
            A = orc.cam(f, cfg.cam)
            L, t = A[:, :2], A[:, 2]
            c = centres(self.box) @ L.T + t
            wh = (self.box[:, 2:] - self.box[:, :2]) * np.sqrt(abs(np.linalg.det(L)))
            self.box = np.concatenate([c - wh / 2, c + wh / 2], 1).astype(np.float32)
            self.vel = (self.vel @ L.T).astype(np.float32)

        pbox = self.box + np.concatenate([self.vel, self.vel], 1)
        gtp = np.zeros(nT, bool)
        if cfg.pos != "cv" and nT:
            sel = self.gid >= 0
            if cfg.pos == "gt_lost":
                sel &= self.miss >= 1
            for i in np.nonzero(sel)[0]:
                b = orc.box(f, self.gid[i])
                if b is not None:
                    pbox[i] = b; gtp[i] = True

        iou = iou_matrix(boxes, pbox)
        same = (cls[:, None] == self.cls[None, :]) if cfg.class_aware else np.ones((nD, nT), bool)
        freeD = np.ones(nD, bool); freeT = self.miss <= cfg.buffer
        fr_, fc_ = [], []
        if cfg.assoc == "gt":
            where = {int(g): i for i, g in enumerate(self.gid) if g >= 0}
            for d in np.nonzero(dgid >= 0)[0]:
                freeD[d] = False
                i = where.get(int(dgid[d]))
                if i is not None:
                    fr_.append(d); fc_.append(i)
            freeT &= self.gid < 0
        mr, mc = np.zeros(0, int), np.zeros(0, int)
        if nD and nT:
            cosd = 1.0 - eD @ self.emb.T
            valid = (cosd <= cfg.cos_gate) & (iou >= cfg.iou_gate) & same & freeD[:, None] & freeT[None, :]
            cost = cfg.mu * cosd + (1 - cfg.mu) * (1 - iou)
            mr, mc = gated_hungarian(cost, valid)
        if fr_:
            mr = np.concatenate([mr, np.array(fr_, int)]); mc = np.concatenate([mc, np.array(fc_, int)])

        out_ids = np.full(nD, -1, int)
        if len(mr):
            div = np.where(self.gtpos[mc], 1, self.miss[mc] + 1)[:, None]
            self.vel[mc] = (centres(boxes[mr]) - centres(self.box[mc])) / div
            self.box[mc] = boxes[mr]; self.emb[mc] = eD[mr]; self.miss[mc] = 0; self.gtpos[mc] = False
            g = dgid[mr]; self.gid[mc] = np.where(g >= 0, g, self.gid[mc])
            out_ids[mr] = self.ids[mc]
        um = np.ones(nT, bool); um[mc] = False
        self.box[um] = pbox[um]; self.miss[um] += 1; self.gtpos[um] = gtp[um]
        alive = self.miss <= cfg.buffer
        if cfg.assoc == "gt":
            alive |= self.gid >= 0
        for k in ("box", "vel", "emb", "cls", "miss", "ids", "gid", "gtpos"):
            setattr(self, k, getattr(self, k)[alive])

        ud = (out_ids < 0) & (conf >= cfg.birth_thresh)
        nb = int(ud.sum())
        if nb:
            new_ids = np.arange(self.next_id, self.next_id + nb); self.next_id += nb
            out_ids[ud] = new_ids
            self.box = np.concatenate([self.box, boxes[ud]]); self.vel = np.concatenate([self.vel, np.zeros((nb, 2), np.float32)])
            self.emb = np.concatenate([self.emb, eD[ud]])
            self.cls = np.concatenate([self.cls, cls[ud]]); self.miss = np.concatenate([self.miss, np.zeros(nb, int)])
            self.ids = np.concatenate([self.ids, new_ids]); self.gid = np.concatenate([self.gid, dgid[ud]])
            self.gtpos = np.concatenate([self.gtpos, np.zeros(nb, bool)])
        m = out_ids >= 0
        return np.concatenate([boxes[m], out_ids[m, None], conf[m, None], cls[m, None]], 1)
