import oracletrack  # noqa: F401 (NumPy 2 shim for motmetrics)
import numpy as np, motmetrics as mm, torch, pytest
from oracletrack.tracker.gcn_tracker import GCNTracker, TrackerCfg, gated_hungarian, iou_matrix
from oracletrack.graph.model import GCN

def test_gated_hungarian():
    cost = np.array([[0.1, 0.9], [0.2, 0.05]]); valid = np.array([[False, True], [True, True]])
    r, c = gated_hungarian(cost, valid)
    assert dict(zip(r, c)) == {0: 1, 1: 0}                 # gate forbids the cheapest pair (0,0)
    r, c = gated_hungarian(cost, np.zeros((2, 2), bool)); assert len(r) == 0
    r, c = gated_hungarian(np.array([[0.1], [0.2]]), np.array([[False], [True]])); assert list(zip(r, c)) == [(1, 0)]

def test_iou():
    a = np.array([[0, 0, 10, 10.]]); b = np.array([[5, 0, 15, 10.], [20, 20, 30, 30.]])
    assert np.allclose(iou_matrix(a, b), [[1 / 3, 0]])

def _synthetic(n_obj=12, T=60, seed=0):
    rng = np.random.default_rng(seed)
    p0 = rng.uniform(100, 1100, (n_obj, 2)); v = rng.uniform(-4, 4, (n_obj, 2)); wh = rng.uniform(30, 60, (n_obj, 2))
    feat = rng.normal(size=(n_obj, 128)).astype(np.float32)
    frames = []
    for t in range(T):
        c = p0 + v * t
        boxes = np.concatenate([c - wh / 2, c + wh / 2], 1).astype(np.float32)
        frames.append((boxes, feat + 0.05 * rng.normal(size=feat.shape).astype(np.float32)))
    return frames

def _idf1(frames, trk):
    acc = mm.MOTAccumulator(auto_id=True)
    for boxes, feat in frames:
        n = len(boxes)
        out = trk.update(boxes, np.full(n, 0.9), np.zeros(n), feat)
        tl = lambda b: np.concatenate([b[:, :2], b[:, 2:4] - b[:, :2]], 1)
        acc.update(list(range(n)), out[:, 4].astype(int).tolist(), mm.distances.iou_matrix(tl(boxes), tl(out[:, :4]), max_iou=0.5))
    s = mm.metrics.create().compute(acc, metrics=["idf1", "num_switches", "mota"])
    return s["idf1"].iloc[0], s["num_switches"].iloc[0], s["mota"].iloc[0]

@pytest.mark.parametrize("embed,graph_mode", [("raw", "joint"), ("gcn", "joint"), ("gcn", "within"), ("proj", "joint")])
def test_synthetic_sequence_idf1_100(embed, graph_mode):
    torch.manual_seed(0)
    model = GCN().eval()
    # the GCN is untrained here, so its cosine gate is opened; the raw-feature run keeps the default gates
    cfg = TrackerCfg(embed=embed, graph_mode=graph_mode, cos_gate=0.35 if embed == "raw" else 2.0)
    idf1, sw, mota = _idf1(_synthetic(), GCNTracker(model, cfg, (1280, 720)))
    assert idf1 == 1.0 and sw == 0 and mota == 1.0

def test_birth_and_death():
    model = GCN().eval(); f = np.ones((1, 128), np.float32)
    trk = GCNTracker(model, TrackerCfg(embed="raw", buffer=3, birth_thresh=0.4, det_thresh=0.1), (640, 480))
    b = np.array([[10, 10, 50, 50.]], np.float32)
    assert len(trk.update(b, np.array([0.3]), np.zeros(1), f)) == 0          # below birth threshold: no track
    out = trk.update(b, np.array([0.9]), np.zeros(1), f); assert out[0, 4] == 1
    out = trk.update(b, np.array([0.3]), np.zeros(1), f); assert out[0, 4] == 1   # low score still extends a track
    e = (np.zeros((0, 4), np.float32), np.zeros(0), np.zeros(0), np.zeros((0, 128), np.float32))
    for _ in range(3): trk.update(*e)
    assert len(trk.ids) == 1                                                  # survives 3 missed frames
    out = trk.update(b, np.array([0.9]), np.zeros(1), f); assert out[0, 4] == 1   # recovered with the same id
    for _ in range(4): trk.update(*e)
    assert len(trk.ids) == 0                                                  # removed after more than 3 misses
    out = trk.update(b, np.array([0.9]), np.zeros(1), f); assert out[0, 4] == 2   # a new identity

def test_class_gate():
    model = GCN().eval(); f = np.ones((1, 128), np.float32); b = np.array([[10, 10, 50, 50.]], np.float32)
    trk = GCNTracker(model, TrackerCfg(embed="raw"), (640, 480))
    assert trk.update(b, np.array([0.9]), np.array([0]), f)[0, 4] == 1
    assert trk.update(b, np.array([0.9]), np.array([1]), f)[0, 4] == 2
