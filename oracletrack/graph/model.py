"""GCN: linear appearance projection + GCN, H' = dropout(BN(ReLU(A_hat H W + b)))."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

DEPTH_TO_HIDDEN = {1: (64,), 2: (128, 64), 3: (128, 128, 64), 4: (128, 128, 128, 64)}


class GCNLayer(nn.Module):
    def __init__(self, d_in, d_out, dropout):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)
        self.bn = nn.BatchNorm1d(d_out)
        self.drop = nn.Dropout(dropout)

    def forward(self, A, H):
        H = F.relu(A @ (H @ self.lin.weight.t()) + self.lin.bias)
        if H.shape[0] > 1 or not self.training:
            H = self.bn(H)
        return self.drop(H)


class GCN(nn.Module):
    """Node feature = [x, y, w, h, vx, vy, f] with f = Linear(raw appearance) in R^256."""

    def __init__(self, raw_dim=128, app_dim=256, hidden=(128, 128, 64), dropout=0.2, use_velocity=True):
        super().__init__()
        self.use_velocity = use_velocity
        self.proj = nn.Linear(raw_dim, app_dim)
        dims = [6 + app_dim, *hidden]
        self.layers = nn.ModuleList(GCNLayer(dims[i], dims[i + 1], dropout) for i in range(len(hidden)))
        self.cfg = dict(raw_dim=raw_dim, app_dim=app_dim, hidden=tuple(hidden), dropout=dropout,
                        use_velocity=use_velocity)

    def project(self, raw: torch.Tensor) -> torch.Tensor:
        return self.proj(F.normalize(raw, dim=1))

    def node_features(self, geom: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        """geom: (n,6) = normalised x, y, w, h, vx, vy."""
        if not self.use_velocity:
            geom = torch.cat([geom[:, :4], torch.zeros_like(geom[:, 4:])], 1)
        return torch.cat([geom, f], 1)

    def forward(self, geom, f, A_hat):
        H = self.node_features(geom, f)
        for layer in self.layers:
            H = layer(A_hat, H)
        return H

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def save_model(model: GCN, path, extra=None):
    torch.save({"cfg": model.cfg, "state": model.state_dict(), "extra": extra or {}}, path)


def load_model(path, device="cpu") -> GCN:
    ck = torch.load(path, map_location=device, weights_only=False)
    m = GCN(**ck["cfg"]).to(device)
    m.load_state_dict(ck["state"])
    m.eval()
    m.extra = ck.get("extra", {})
    return m
