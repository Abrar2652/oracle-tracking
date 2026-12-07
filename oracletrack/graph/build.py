"""Dynamic graph construction: k-NN + radius sparsification, edge weights, normalised adjacency,
and the incremental neighbourhood cache (original paper, Eqs. edge_weight, incremental_update, adjacency)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def knn_radius(pos: torch.Tensor, k: int, r: float, rows: torch.Tensor | None = None) -> torch.Tensor:
    """Neighbour lists. pos: (n,2) centres. Returns (m,k) long tensor of neighbour indices, -1 padded,
    where m = n or len(rows). A neighbour is one of the k nearest other nodes and lies within r."""
    n = pos.shape[0]
    q = pos if rows is None else pos[rows]
    m = q.shape[0]
    if n <= 1 or m == 0:
        return torch.full((m, k), -1, dtype=torch.long, device=pos.device)
    d = torch.cdist(q, pos)
    self_idx = torch.arange(n, device=pos.device) if rows is None else rows
    d[torch.arange(m, device=pos.device), self_idx] = float("inf")
    kk = min(k, n - 1)
    dist, idx = torch.topk(d, kk, dim=1, largest=False)
    idx = torch.where(dist <= r, idx, torch.full_like(idx, -1))
    if kk < k:
        idx = torch.cat([idx, torch.full((m, k - kk), -1, dtype=torch.long, device=pos.device)], 1)
    return idx


def neighbours_to_edges(nbr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(n,k) neighbour lists -> directed edges (src=i, dst=j in N(i))."""
    n, k = nbr.shape
    src = torch.arange(n, device=nbr.device).unsqueeze(1).expand(n, k)
    m = nbr >= 0
    return src[m], nbr[m]


def edge_weights(pos, vel, feat, src, dst, alpha=0.01, beta=0.1, gamma=0.5, constant=False):
    """w_ij = exp(-alpha d_ij - beta ||dv_ij||^2 + gamma cos(f_i, f_j)). pos, vel in pixels."""
    if constant:
        return torch.ones(src.shape[0], device=pos.device, dtype=pos.dtype)
    d = (pos[src] - pos[dst]).norm(dim=1)
    dv2 = ((vel[src] - vel[dst]) ** 2).sum(1)
    e = -alpha * d - beta * dv2
    if gamma != 0 and feat is not None:
        e = e + gamma * F.cosine_similarity(feat[src], feat[dst], dim=1)
    return torch.exp(e)


def normalised_adjacency(n: int, src, dst, w) -> torch.Tensor:
    """Row-normalised adjacency with self-loops (original paper, Eq. adjacency):
    A[i,j] = w_ij / (1 + sum_k w_ik) for j in N(i);  A[i,i] = 1 / (1 + sum_k w_ik)."""
    A = torch.zeros(n, n, device=w.device, dtype=w.dtype)
    A = A.index_put((src, dst), w, accumulate=True)
    A = A + torch.eye(n, device=w.device, dtype=w.dtype)
    return A / A.sum(1, keepdim=True)


class IncrementalNeighbours:
    """Neighbour-list cache keyed by persistent node keys.

    A node's k-NN list is recomputed only if (a) it is new, (b) its centre moved more than eps since
    its last recompute, or (c) one of its cached neighbours left the scene. eps <= 0 disables the cache
    (every node is recomputed every frame), which is the full-recomputation reference.
    Cached lists store neighbour *keys*; they are mapped to the current frame's indices on use.
    """

    def __init__(self, k: int = 8, r: float = 80.0, eps: float = 4.0):
        self.k, self.r, self.eps = k, r, eps
        self.anchor: dict = {}   # key -> (x, y) at last recompute
        self.nbrs: dict = {}     # key -> list of neighbour keys
        self.n_nodes = 0
        self.n_recomputed = 0

    def reset(self):
        self.anchor.clear(); self.nbrs.clear(); self.n_nodes = 0; self.n_recomputed = 0

    def update(self, keys: list, pos: torch.Tensor) -> torch.Tensor:
        n = len(keys)
        self.n_nodes += n
        if n == 0:
            self.anchor.clear(); self.nbrs.clear()
            return torch.full((0, self.k), -1, dtype=torch.long, device=pos.device)
        if self.eps <= 0:
            self.n_recomputed += n
            return knn_radius(pos, self.k, self.r)
        index = {key: i for i, key in enumerate(keys)}
        p = pos.tolist()
        need = []
        for i, key in enumerate(keys):
            a = self.anchor.get(key)
            if a is None:
                need.append(i); continue
            dx, dy = p[i][0] - a[0], p[i][1] - a[1]
            if dx * dx + dy * dy > self.eps * self.eps or any(nk not in index for nk in self.nbrs[key]):
                need.append(i)
        out = torch.full((n, self.k), -1, dtype=torch.long, device=pos.device)
        need_set = set(need)
        for i, key in enumerate(keys):
            if i not in need_set:
                ids = [index[nk] for nk in self.nbrs[key]]
                if ids:
                    out[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=pos.device)
        if need:
            rows = torch.tensor(need, dtype=torch.long, device=pos.device)
            fresh = knn_radius(pos, self.k, self.r, rows=rows)
            out[rows] = fresh
            fl = fresh.tolist()
            for row, i in zip(fl, need):
                self.anchor[keys[i]] = (p[i][0], p[i][1])
                self.nbrs[keys[i]] = [keys[j] for j in row if j >= 0]
        self.n_recomputed += len(need)
        for key in [key for key in self.anchor if key not in index]:
            del self.anchor[key]; del self.nbrs[key]
        return out
