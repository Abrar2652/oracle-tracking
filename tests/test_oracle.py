"""The oracle tracker with every switch off must reproduce the no-GCN tracker of the first study exactly."""
import numpy as np

from oracletrack.data.convert import list_seqs
from oracletrack.tracker.gcn_tracker import GCNTracker, TrackerCfg
from oracletrack.tracker.oracle import OracleCfg, OracleTracker
from oracletrack.tracker.run import iter_frames


class _M:
    cfg = dict(raw_dim=128)


def test_switches_off_equals_raw_tracker():
    ds, split = "mot17", "tune"
    seq = list_seqs(ds, split)[0]
    p = dict(det_thresh=0.4, birth_thresh=0.5, mu=0.25)
    meta, frames = iter_frames(ds, split, seq, "yolo11s", min_conf=0.4)
    frames = list(frames)
    _M.cfg["raw_dim"] = frames[0][4].shape[1]
    a = GCNTracker(_M(), TrackerCfg(embed="raw", **p), meta["wh"])
    b = OracleTracker(OracleCfg(**p), None, frames[0][4].shape[1])
    n = 0
    for f, box, conf, cls, feat in frames:
        ra, rb = a.update(box, conf, cls, feat), b.update(f, box, conf, cls, feat)
        assert ra.shape == rb.shape and np.allclose(ra, rb), f
        n += len(ra)
    assert n > 1000
