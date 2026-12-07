import math, torch
from oracletrack.graph.build import knn_radius, neighbours_to_edges, edge_weights, normalised_adjacency, IncrementalNeighbours
from oracletrack.graph.model import GCN

def test_edge_weight_hand_computed():
    pos = torch.tensor([[0., 0.], [30., 40.]]); vel = torch.tensor([[1., 0.], [0., 1.]])
    f = torch.tensor([[1., 0.], [1., 1.]])
    w = edge_weights(pos, vel, f, torch.tensor([0]), torch.tensor([1]), 0.01, 0.1, 0.5)
    # d = 50, ||dv||^2 = 2, cos = 1/sqrt(2)
    assert abs(w.item() - math.exp(-0.5 - 0.2 + 0.5 / math.sqrt(2))) < 1e-6
    w0 = edge_weights(pos, vel, f, torch.tensor([0]), torch.tensor([1]), 0.01, 0.1, 0.0)
    assert abs(w0.item() - math.exp(-0.7)) < 1e-6
    assert edge_weights(pos, vel, f, torch.tensor([0]), torch.tensor([1]), constant=True).item() == 1.0

def test_knn_and_radius():
    pos = torch.tensor([[0., 0.], [10., 0.], [20., 0.], [30., 0.], [500., 0.]])
    nbr = knn_radius(pos, k=2, r=80.)
    assert set(nbr[0].tolist()) == {1, 2} and set(nbr[1].tolist()) == {0, 2}
    assert nbr[4].tolist() == [-1, -1]                      # isolated by the radius gate
    assert 4 not in nbr[:4].flatten().tolist()
    assert (knn_radius(pos, k=8, r=15.)[0] >= 0).sum() == 1  # radius gate inside k
    assert knn_radius(pos, k=8, r=80.).shape == (5, 8)      # padded when n-1 < k

def test_adjacency_rows_sum_to_one_and_formula():
    torch.manual_seed(0)
    pos = torch.rand(20, 2) * 100; vel = torch.randn(20, 2); f = torch.randn(20, 8)
    src, dst = neighbours_to_edges(knn_radius(pos, 8, 80.))
    w = edge_weights(pos, vel, f, src, dst)
    A = normalised_adjacency(20, src, dst, w)
    assert torch.allclose(A.sum(1), torch.ones(20), atol=1e-6)
    i = 3; den = 1 + w[src == i].sum()
    assert torch.allclose(A[i, i], 1 / den)
    j = dst[src == i][0]; assert torch.allclose(A[i, j], w[src == i][0] / den)
    A1 = normalised_adjacency(1, src[:0], dst[:0], w[:0]); assert A1.item() == 1.0

def _edge_set(nbr):
    s, d = neighbours_to_edges(nbr); return set(zip(s.tolist(), d.tolist()))

def test_incremental_equals_full_at_eps0():
    torch.manual_seed(1)
    inc = IncrementalNeighbours(8, 80., eps=0.)
    pos = torch.rand(40, 2) * 300; keys = list(range(40))
    for t in range(15):
        pos = pos + torch.randn_like(pos) * 3
        if t == 5: pos, keys = pos[:-5], keys[:-5]                         # nodes leave
        if t == 9: pos, keys = torch.cat([pos, torch.rand(7, 2) * 300]), keys + list(range(100, 107))  # nodes enter
        assert _edge_set(inc.update(keys, pos)) == _edge_set(knn_radius(pos, 8, 80.))
    assert inc.n_recomputed == inc.n_nodes

def test_incremental_static_scene_reuses_and_handles_exit():
    inc = IncrementalNeighbours(2, 80., eps=4.)
    pos = torch.tensor([[0., 0.], [10., 0.], [20., 0.], [30., 0.]]); keys = ["a", "b", "c", "d"]
    full = _edge_set(inc.update(keys, pos)); assert inc.n_recomputed == 4
    assert _edge_set(inc.update(keys, pos + 1.0)) == full and inc.n_recomputed == 4   # moved < eps: reuse
    out = inc.update(keys[:3], pos[:3] + 1.0)                                          # "d" leaves
    assert _edge_set(out) == _edge_set(knn_radius(pos[:3], 2, 80.))
    n0 = inc.n_recomputed
    pos2 = pos[:3].clone(); pos2[0, 0] += 50.
    inc.update(keys[:3], pos2 + 1.0); assert inc.n_recomputed == n0 + 1               # only the mover

def test_model_shapes_and_param_count():
    m = GCN().eval()
    g = m(torch.rand(5, 6), m.project(torch.rand(5, 128)), torch.eye(5))
    assert g.shape == (5, 64)
    assert m.n_params() == (128 * 256 + 256) + (262 * 128 + 128 + 2 * 128) + (128 * 128 + 128 + 2 * 128) + (128 * 64 + 64 + 2 * 64)
