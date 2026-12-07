"""Phase 2 tracker ("Base" and everything built on it).

No graph network and no learned projection. Appearance is the pooled detector feature, optionally averaged over
time for one track (never over neighbours). Every component is a switch so that each can be compared with its
removal:

  motion       "kalman": Kalman filter on (cx, cy, w, h) with velocities (weights as in BoT-SORT);
               "cv": last observed centre displacement per frame, box size kept.
  second_pass  ByteTrack rule: tracks matched in the previous frame and still unmatched are matched by IoU alone
               to detections with det_low <= score < det_high.
  buffer       frames a track may stay unmatched.
  app          "none" | "last" (feature of the last matched detection) | "ema" (exponential moving average).
  fuse         "sum": cost = mu * cosine distance + (1 - mu) * (1 - IoU), pairs allowed where 1 - IoU <= match;
               "min": BoT-SORT rule, cost = min(1 - IoU, cosine distance / 2), appearance ignored where
               cosine distance / 2 > app_thresh or 1 - IoU > prox_thresh.
  confirm      ByteTrack rule: a new track (after the first frame) is reported only from its second consecutive
               match (IoU distance <= match3 against detections left over by the other passes), else it is dropped.
  dedup        ByteTrack rule: when a matched track and a lost track overlap with IoU > dedup_iou, the younger is dropped.
  score_fuse   ByteTrack rule: in the first pass IoU is multiplied by the detection score.
  cam          "none" | "image" (image registration, detections masked) | oracle sources, see oracle.py.

Hooks used by later steps
  lost-track prediction: `predictor(tracker, frame)` may return, for lost tracks, a box and a variance scale that
  is fed to the Kalman filter as a virtual measurement (Step 3). The oracle switch pos="gt_lost" uses the same path.
Oracle switches (assoc, pos, cam) are the ones defined in oracle.py and need a SeqOracle.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from scipy.optimize import linear_sum_assignment

from oracletrack.tracker.gcn_tracker import gated_hungarian, iou_matrix

SP, SV = 1.0 / 20, 1.0 / 160
F8 = np.eye(8); F8[:4, 4:] = np.eye(4)
EYE23 = np.array([[1, 0, 0], [0, 1, 0]], np.float64)


@dataclass
class BaseCfg:
    det_high: float = 0.5
    det_low: float = 0.1
    birth_delta: float = 0.0
    match: float = 0.8
    match2: float = 0.5
    buffer: int = 30
    motion: str = "kalman"
    second_pass: bool = True
    app: str = "ema"
    fuse: str = "sum"
    mu: float = 0.25
    app_thresh: float = 0.25
    prox_thresh: float = 0.5
    ema: float = 0.9
    cam: str = "none"
    class_aware: bool = True
    confirm: bool = False
    match3: float = 0.7
    dedup: bool = False
    dedup_iou: float = 0.85
    score_fuse: bool = False
    assoc: str = "base"     # base | gt | gt_ids | gt_real (knows which detections lie on an object, not which one)
    pos: str = "model"      # model | gt_lost | gt_all
    solver: str = "limit"     # limit | cardinality (gated Hungarian of the first study)
    virt_scale: float = 0.1  # measurement-noise scale of an oracle virtual measurement
    # Gated local appearance (GLA, Phase 2 method; all off = Base). The raw detector feature is used only where motion
    # is locally ambiguous, never as a global cost term, and never to allow a pair that the IoU gate rejects.
    gla_amb: bool = False      # first pass: add gla_lambda * cosine distance to pairs in rows/columns with >=2 valid
    gla_lambda: float = 0.5    #   candidates within gla_delta (in 1 - IoU) of the best one
    gla_delta: float = 0.1
    gla_reid: bool = False     # recovery pass: unmatched high-score detection resumes a lost track whose predicted centre
    gla_radius: float = 1.0    #   is within gla_radius * sqrt(track area) if cosine similarity >= gla_tau
    gla_tau: float = 0.8
    gla_admit: bool = False    # second pass: a low-score detection may also extend a track lost for 1..gla_k frames
    gla_k: int = 5             #   if cosine similarity >= gla_tau (Base: only tracks matched in the previous frame)
    orc_memory: bool = True    # identity oracles: a track with a ground-truth identity never expires (False: Base's buffer)
    orc_iou: float = 0.5       # IoU a detection needs with an annotation to receive its identity (one-to-one)
    orc_gate: bool = False     # identity oracles: a detection may join its identity's track only if their IoU passes
                               #   Base's gate (1 - IoU <= match, match2 for low-score detections)
    orc_nodup: bool = True     # identity oracles: no second track may be born on an identity that already has one
    gla_veto: float = -2.0     # appearance veto: an established track (age >= gla_age) may not take a detection whose
    gla_age: int = 3           #   centred cosine similarity to it is below gla_veto (-2 = off); first and second pass
    gla_center: bool = True    # centre features by the running mean of all features seen so far in the sequence
                               #   (causal); raw pooled features have cosine > 0.8 between almost any two objects

    def to_dict(self):
        return asdict(self)


def limited_assignment(cost, valid, limit):
    """Minimum-cost matching in which leaving a row and a column unmatched costs `limit` (the rule of the
    assignment solver in ByteTrack and BoT-SORT). Unlike a gated Hungarian matching it does not accept a poor
    crossed pair only to increase the number of matches."""
    n, m = cost.shape
    if n == 0 or m == 0 or not valid.any():
        return np.zeros(0, int), np.zeros(0, int)
    big = 1e6
    C = np.full((n + m, n + m), big)
    C[:n, :m] = np.where(valid, cost, big)
    C[np.arange(n), m + np.arange(n)] = limit / 2.0
    C[n + np.arange(m), np.arange(m)] = limit / 2.0
    C[n:, m:] = 0.0
    r, c = linear_sum_assignment(C)
    k = (r < n) & (c < m)
    r, c = r[k], c[k]
    k = valid[r, c]
    return r[k], c[k]


def xyxy2xywh(b):
    return np.column_stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]])


def xywh2xyxy(m):
    return np.column_stack([m[:, 0] - m[:, 2] / 2, m[:, 1] - m[:, 3] / 2, m[:, 0] + m[:, 2] / 2, m[:, 1] + m[:, 3] / 2])


def _std(m, pos_w, vel_w, xyah=False, a_pos=1e-2, a_vel=1e-5):
    """Standard deviations for state rows m. xywh state (BoT-SORT) scales with w and h; xyah state (ByteTrack)
    scales with h and uses constants for the aspect ratio."""
    if xyah:
        h = m[:, 3]; o = np.ones_like(h)
        return np.column_stack([pos_w * h, pos_w * h, a_pos * o, pos_w * h, vel_w * h, vel_w * h, a_vel * o, vel_w * h])
    w, h = m[:, 2], m[:, 3]
    return np.column_stack([pos_w * w, pos_w * h, pos_w * w, pos_w * h, vel_w * w, vel_w * h, vel_w * w, vel_w * h])


def kf_init(z, xyah=False):
    mean = np.concatenate([z, np.zeros_like(z)], 1).astype(np.float64)
    s = _std(z, 2 * SP, 10 * SV, xyah)
    cov = np.zeros((len(z), 8, 8)); i = np.arange(8); cov[:, i, i] = s ** 2
    return mean, cov


def kf_predict(mean, cov, xyah=False):
    q = _std(mean, SP, SV, xyah) ** 2
    mean = mean @ F8.T
    cov = F8 @ cov @ F8.T
    i = np.arange(8); cov[:, i, i] += q
    return mean, cov


def kf_update(mean, cov, z, rscale=1.0, xyah=False):
    """z (n,4) in the state's parametrisation. rscale scalar or (n,) multiplies the measurement standard deviation."""
    n = len(mean)
    if n == 0:
        return mean, cov
    r = (_std(mean, SP, SV, xyah, a_pos=1e-1)[:, :4] * np.broadcast_to(np.asarray(rscale, float), (n,))[:, None]) ** 2
    S = cov[:, :4, :4].copy(); i = np.arange(4); S[:, i, i] += r
    K = np.linalg.solve(S, cov[:, :4, :]).transpose(0, 2, 1)          # (n,8,4); S symmetric
    mean = mean + np.einsum("nij,nj->ni", K, z - mean[:, :4])
    cov = cov - K @ S @ K.transpose(0, 2, 1)
    return mean, cov


class BaseTracker:
    def __init__(self, cfg: BaseCfg, raw_dim: int, orc=None, cam_warp=None, predictor=None):
        self.cfg, self.orc, self.cam_warp, self.predictor = cfg, orc, cam_warp, predictor
        self.xyah = cfg.motion == "kalman_xyah"
        self.kf = cfg.motion in ("kalman", "kalman_xyah")
        self.mean = np.zeros((0, 8)); self.cov = np.zeros((0, 8, 8))
        self.emb = np.zeros((0, raw_dim), np.float32)
        self.cls = np.zeros(0, int); self.miss = np.zeros(0, int); self.ids = np.zeros(0, int)
        self.age = np.zeros(0, int); self.gid = np.zeros(0, int)
        self.born = np.zeros(0, int); self.ok = np.zeros(0, bool)
        self.n_frames = 0
        self.last_c = np.zeros((0, 2)); self.disp = np.zeros((0, 2)); self.moved = np.zeros(0, bool)
        self.next_id = 1
        self.frame = 0
        self.f_sum = np.zeros(raw_dim, np.float64); self.f_n = 0
        self.T = EYE23.copy()            # transform applied this frame (for predictors)

    # -- pieces -------------------------------------------------------------
    def xywh(self, idx=slice(None)):
        m = self.mean[idx, :4].copy()
        if self.xyah:
            m[:, 2] *= m[:, 3]
        return m

    def _z(self, z):
        """xywh measurement -> state parametrisation."""
        if self.xyah:
            z = z.copy(); z[:, 2] = z[:, 2] / np.maximum(z[:, 3], 1e-6)
        return z

    def _warp(self, A):
        L, t = A[:, :2], A[:, 2]
        if self.kf and not self.xyah:
            R8 = np.kron(np.eye(4), L)
            self.mean = self.mean @ R8.T; self.mean[:, :2] += t
            self.cov = R8 @ self.cov @ R8.T
        elif self.xyah:                      # position and velocity only; aspect ratio and height are left alone
            R4 = np.eye(8); R4[:2, :2] = L; R4[4:6, 4:6] = L
            self.mean = self.mean @ R4.T; self.mean[:, :2] += t
            self.cov = R4 @ self.cov @ R4.T
        else:
            self.mean[:, :2] = self.mean[:, :2] @ L.T + t
            self.mean[:, 4:6] = self.mean[:, 4:6] @ L.T
            self.mean[:, 2:4] *= np.sqrt(abs(np.linalg.det(L)))
        self.last_c = self.last_c @ L.T + t

    def _predict(self):
        if self.kf:
            lost = self.miss >= 1
            if self.xyah:
                self.mean[lost, 7] = 0        # ByteTrack: no height change while a track is lost
            else:
                self.mean[lost, 6:8] = 0      # BoT-SORT: no size change while a track is lost
            self.mean, self.cov = kf_predict(self.mean, self.cov, self.xyah)
        else:
            self.mean[:, :2] += self.mean[:, 4:6]

    def _virtual(self, idx, z, rscale):
        """Feed boxes z (xywh) to tracks idx as measurements with scaled noise (oracle position, Step 3 predictions)."""
        if len(idx) == 0:
            return
        if self.kf:
            m, c = kf_update(self.mean[idx], self.cov[idx], self._z(z), rscale, self.xyah)
            self.mean[idx], self.cov[idx] = m, c
        else:
            self.mean[idx, :4] = z

    def _solve(self, cost, valid, limit):
        if self.cfg.solver == "limit":
            return limited_assignment(cost, valid, limit)
        return gated_hungarian(cost, valid)

    def _cost(self, boxes, eD, di, ti, score=None):
        cfg = self.cfg
        iou = iou_matrix(boxes[di], xywh2xyxy(self.xywh(ti)).astype(np.float32))
        if score is not None:
            iou = iou * score[:, None]
        iou_d = 1.0 - iou
        if cfg.app == "none" or len(di) == 0 or len(ti) == 0:
            return iou_d, iou_d
        cos_d = np.clip(1.0 - eD[di] @ self.emb[ti].T, 0, 2)
        if cfg.fuse == "min":
            e = cos_d / 2.0
            e = np.where((e > cfg.app_thresh) | (iou_d > cfg.prox_thresh), 1.0, e)
            return np.minimum(iou_d, e), iou_d
        return cfg.mu * cos_d + (1 - cfg.mu) * iou_d, iou_d

    def _veto(self, eD, di, ti):
        sim = eD[di] @ self.emb[ti].T
        return (sim >= self.cfg.gla_veto) | (self.age[ti] < self.cfg.gla_age)[None, :]

    def _gla_amb(self, cost, iou_d, valid, eD, di, ti):
        """Appearance only where the IoU leaves >= 2 valid candidates within gla_delta of the best one (per detection
        or per track). Valid pairs stay acceptable (cost kept below the match limit), so appearance reorders locally
        ambiguous candidates but never creates or removes a match on its own."""
        cfg = self.cfg
        big = np.where(valid, iou_d, np.inf)
        rmin = big.min(1, keepdims=True); cmin = big.min(0, keepdims=True)
        near_r = valid & (iou_d <= rmin + cfg.gla_delta); near_c = valid & (iou_d <= cmin + cfg.gla_delta)
        amb = valid & ((near_r.sum(1) >= 2)[:, None] | (near_c.sum(0) >= 2)[None, :])
        if not amb.any():
            return cost
        cos_d = np.clip(1.0 - eD[di] @ self.emb[ti].T, 0, 2)
        return np.where(amb, np.minimum(cost + cfg.gla_lambda * cos_d, cfg.match * 0.999), cost)

    # -- one frame ----------------------------------------------------------
    def update(self, f, boxes, conf, cls, raw):
        cfg, orc = self.cfg, self.orc
        self.frame = f; self.n_frames += 1
        lo = cfg.det_low if cfg.second_pass else cfg.det_high
        keep = conf >= lo
        boxes, conf, cls, raw = boxes[keep].astype(np.float32), conf[keep], cls[keep].astype(int), raw[keep].astype(np.float32)
        nD, nT = len(boxes), len(self.ids)
        gla_on = cfg.gla_amb or cfg.gla_reid or cfg.gla_admit or cfg.gla_veto > -2.0
        if cfg.gla_center and gla_on and len(raw):
            self.f_sum += raw.sum(0); self.f_n += len(raw)
            raw = raw - (self.f_sum / self.f_n).astype(np.float32)
        eD = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
        dgid = orc.match(f, boxes, cls, cfg.orc_iou) if orc is not None else np.full(nD, -1, int)
        zD = xyxy2xywh(boxes) if nD else np.zeros((0, 4))

        self.T = EYE23.copy()
        if cfg.cam != "none":
            if cfg.cam == "image":
                self.T = self.cam_warp[f - 1] if 1 <= f <= len(self.cam_warp) else EYE23
            elif cfg.cam == "oracle_image":
                self.T = orc.cam(f, "image")
            elif cfg.cam == "oracle_gt_median":
                self.T = orc.cam(f, "gt_median")
            if nT:
                self._warp(self.T)
        if nT:
            self._predict()
            if self.predictor is not None:
                idx, z, rs = self.predictor(self, f)
                self._virtual(idx, z, rs)
            if cfg.pos != "model":
                sel = self.gid >= 0
                if cfg.pos == "gt_lost":
                    sel &= self.miss >= 1
                idx, z = [], []
                for i in np.nonzero(sel)[0]:
                    b = orc.box(f, self.gid[i])
                    if b is not None:
                        idx.append(i); z.append(b)
                if idx:
                    self._virtual(np.array(idx), xyxy2xywh(np.array(z, np.float64)), cfg.virt_scale)

        high = conf >= cfg.det_high
        freeD = np.ones(nD, bool); freeT = (self.miss <= cfg.buffer) & self.ok
        mr, mc = [], []
        gated = np.zeros(nD, bool)   # orc_gate: identity pairs outside Base's gate, handled as Base would handle them
        if cfg.assoc in ("gt", "gt_ids"):
            # gt: perfect association, any kept detection may extend its object's track.
            # gt_ids: perfect identities under Base's admission rule: a low-score detection may extend only a track
            # that was matched in the previous frame (the second-pass rule); otherwise it is discarded.
            where = {int(g): i for i, g in enumerate(self.gid) if g >= 0}
            for d in np.nonzero(dgid >= 0)[0]:
                freeD[d] = False
                i = where.get(int(dgid[d]))
                if i is not None and (cfg.assoc == "gt" or high[d] or self.miss[i] == 0):
                    if cfg.orc_gate:
                        iou = iou_matrix(boxes[d:d + 1], xywh2xyxy(self.xywh(np.array([i]))).astype(np.float32))[0, 0]
                        if 1.0 - iou > (cfg.match if high[d] else cfg.match2):
                            freeD[d] = True; gated[d] = True   # outside the gate: ordinary passes, may start a new track
                            continue
                    mr.append(d); mc.append(i)
            freeT &= self.gid < 0
        newT = ~self.ok & ~np.isin(np.arange(nT), mc)
        # first pass: high-score detections against all tracks within the buffer
        di, ti = np.nonzero(high & freeD)[0], np.nonzero(freeT)[0]
        if len(di) and len(ti):
            cost, iou_d = self._cost(boxes, eD, di, ti, conf[di] if cfg.score_fuse else None)
            valid = (cost <= cfg.match) if cfg.fuse == "min" and cfg.app != "none" else (iou_d <= cfg.match)
            valid &= iou_d < 1.0
            if cfg.class_aware:
                valid &= cls[di][:, None] == self.cls[ti][None, :]
            if cfg.assoc == "gt_real":
                valid &= (dgid[di] >= 0)[:, None] == (self.gid[ti] >= 0)[None, :]
            if cfg.gla_veto > -2.0:
                valid &= self._veto(eD, di, ti)
            if cfg.gla_amb and cfg.app == "none":
                cost = self._gla_amb(cost, iou_d, valid, eD, di, ti)
            r, c = self._solve(cost, valid, cfg.match)
            mr += di[r].tolist(); mc += ti[c].tolist()
            freeD[di[r]] = False; freeT[ti[c]] = False
        # second pass: low-score detections against tracks that were matched in the previous frame
        if cfg.second_pass:
            elig = self.miss == 0
            if cfg.gla_admit:
                elig = elig | ((self.miss >= 1) & (self.miss <= cfg.gla_k))
            di, ti = np.nonzero(~high & freeD)[0], np.nonzero(freeT & elig)[0]
            if len(di) and len(ti):
                iou_d = 1.0 - iou_matrix(boxes[di], xywh2xyxy(self.xywh(ti)).astype(np.float32))
                valid = iou_d <= cfg.match2
                if cfg.assoc == "gt_real":
                    valid &= (dgid[di] >= 0)[:, None] == (self.gid[ti] >= 0)[None, :]
                if cfg.gla_veto > -2.0:
                    valid &= self._veto(eD, di, ti)
                if cfg.gla_admit:                       # lost tracks need appearance agreement as well
                    lost = self.miss[ti] >= 1
                    valid &= ~lost[None, :] | ((eD[di] @ self.emb[ti].T) >= cfg.gla_tau)
                if cfg.class_aware:
                    valid &= cls[di][:, None] == self.cls[ti][None, :]
                r, c = self._solve(iou_d, valid, cfg.match2)
                mr += di[r].tolist(); mc += ti[c].tolist()
                freeD[di[r]] = False; freeT[ti[c]] = False
        # third pass: tracks born in the previous frame against the high-score detections left over
        di, ti = np.nonzero(high & freeD)[0], np.nonzero(newT)[0]
        if len(di) and len(ti):
            iou_d = 1.0 - iou_matrix(boxes[di], xywh2xyxy(self.xywh(ti)).astype(np.float32))
            valid = iou_d <= cfg.match3
            if cfg.assoc == "gt_real":
                valid &= (dgid[di] >= 0)[:, None] == (self.gid[ti] >= 0)[None, :]
            if cfg.class_aware:
                valid &= cls[di][:, None] == self.cls[ti][None, :]
            r, c = self._solve(iou_d, valid, cfg.match3)
            mr += di[r].tolist(); mc += ti[c].tolist()
            freeD[di[r]] = False
        if cfg.gla_reid:
            di = np.nonzero(high & freeD)[0]
            taken = np.zeros(nT, bool); taken[np.array(mc, int)] = True
            ti = np.nonzero(freeT & ~taken & (self.miss >= 1))[0]
            if len(di) and len(ti):
                tw = self.xywh(ti); sim = eD[di] @ self.emb[ti].T
                dist = np.linalg.norm(zD[di, None, :2] - tw[None, :, :2], axis=2)
                valid = (dist <= cfg.gla_radius * np.sqrt(np.maximum(tw[:, 2] * tw[:, 3], 1.0))[None, :]) & (sim >= cfg.gla_tau)
                if cfg.class_aware:
                    valid &= cls[di][:, None] == self.cls[ti][None, :]
                r, c = self._solve(1.0 - sim, valid, 1.0 - cfg.gla_tau)
                mr += di[r].tolist(); mc += ti[c].tolist()
                freeD[di[r]] = False
        mr, mc = np.array(mr, int), np.array(mc, int)

        out_ids = np.full(nD, -1, int)
        self.moved = np.zeros(nT, bool)
        if len(mr):
            if self.kf:
                m, c = kf_update(self.mean[mc], self.cov[mc], self._z(zD[mr]), 1.0, self.xyah)
                self.mean[mc], self.cov[mc] = m, c
            else:
                self.mean[mc, 4:6] = (zD[mr, :2] - self.last_c[mc]) / (self.miss[mc] + 1)[:, None]
                self.mean[mc, :4] = zD[mr]
            self.disp[mc] = zD[mr, :2] - self.last_c[mc]
            self.moved[mc] = self.miss[mc] == 0       # displacement over exactly one frame
            self.last_c[mc] = zD[mr, :2]
            if cfg.app == "ema" or (cfg.app == "none" and gla_on):
                hi = high[mr]                          # low-score detections do not update appearance
                e = cfg.ema * self.emb[mc[hi]] + (1 - cfg.ema) * eD[mr[hi]]
                self.emb[mc[hi]] = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
            else:
                self.emb[mc] = eD[mr]
            self.miss[mc] = 0; self.age[mc] += 1; self.ok[mc] = True
            g = dgid[mr]; self.gid[mc] = np.where(g >= 0, g, self.gid[mc])
            out_ids[mr] = self.ids[mc]
        um = np.ones(nT, bool); um[mc] = False
        self.miss[um] += 1
        alive = (self.miss <= cfg.buffer) & self.ok
        if cfg.assoc in ("gt", "gt_ids"):
            if cfg.orc_memory:
                alive |= (self.gid >= 0) & self.ok
        elif cfg.dedup and nT:
            a, b = np.nonzero(alive & (self.miss == 0))[0], np.nonzero(alive & (self.miss >= 1))[0]
            if len(a) and len(b):
                bx = xywh2xyxy(self.xywh()).astype(np.float32)
                ia, ib = np.nonzero(iou_matrix(bx[a], bx[b]) > cfg.dedup_iou)
                for i, j in zip(a[ia], b[ib]):
                    alive[j if self.born[i] <= self.born[j] else i] = False
                out_ids[np.isin(out_ids, self.ids[~alive])] = -2      # a dropped matched track keeps its box out of the output
        for k in ("mean", "cov", "emb", "cls", "miss", "ids", "age", "gid", "last_c", "disp", "moved", "born", "ok"):
            setattr(self, k, getattr(self, k)[alive])

        ud = (out_ids == -1) & (conf >= cfg.det_high + cfg.birth_delta)
        if cfg.assoc in ("gt", "gt_ids") and cfg.orc_nodup:   # a second track on an identity that already has one is not allowed
            have = set(self.gid[self.gid >= 0].tolist())
            ud &= ~(np.array([int(g) in have for g in dgid], bool) & ~gated)
        nb = int(ud.sum())
        if nb:
            new_ids = np.arange(self.next_id, self.next_id + nb); self.next_id += nb
            now_ok = (not cfg.confirm) or self.n_frames == 1
            if now_ok:
                out_ids[ud] = new_ids
            m, c = kf_init(self._z(zD[ud]), self.xyah)
            self.mean = np.concatenate([self.mean, m]); self.cov = np.concatenate([self.cov, c])
            self.emb = np.concatenate([self.emb, eD[ud]])
            self.cls = np.concatenate([self.cls, cls[ud]]); self.miss = np.concatenate([self.miss, np.zeros(nb, int)])
            self.ids = np.concatenate([self.ids, new_ids]); self.age = np.concatenate([self.age, np.ones(nb, int)])
            self.gid = np.concatenate([self.gid, dgid[ud]])
            self.last_c = np.concatenate([self.last_c, zD[ud, :2]]); self.disp = np.concatenate([self.disp, np.zeros((nb, 2))])
            self.moved = np.concatenate([self.moved, np.zeros(nb, bool)])
            self.born = np.concatenate([self.born, np.full(nb, f)]); self.ok = np.concatenate([self.ok, np.full(nb, now_ok)])
        m = out_ids >= 0
        return np.concatenate([boxes[m], out_ids[m, None], conf[m, None], cls[m, None]], 1)
