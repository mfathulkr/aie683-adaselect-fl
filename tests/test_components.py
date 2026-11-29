import numpy as np
import pytest
import torch

from adaselect.attacks import apply_attack, reported_q
from adaselect.data import stratified_split
from adaselect.model import CNN, num_params
from adaselect.partition import dirichlet_partition, label_tv_distance
from adaselect.selection import (AdaWeights, adaselect, cosine_matrix, krum_scores, krum_select,
                                 scaled_avg_rank, select_and_aggregate, trimmed_mean)


def test_cnn_parameter_count_matches_proposal():
    assert num_params(CNN()) == 184_586
    assert CNN()(torch.zeros(2, 1, 28, 28)).shape == (2, 10)


def test_stratified_split_sizes_and_disjoint():
    y = np.repeat(np.arange(10), 6000)
    s = stratified_split(y)
    assert [len(s[k]) for k in ["client_train", "client_holdout", "dev_val"]] == [42500, 7500, 10000]
    allidx = np.concatenate(list(s.values()))
    assert len(np.unique(allidx)) == 60000
    for k, n in [("client_train", 4250), ("client_holdout", 750), ("dev_val", 1000)]:
        assert (np.bincount(y[s[k]]) == n).all()


def test_partition_minimums_and_coverage():
    ty = np.repeat(np.arange(10), 4250)
    hy = np.repeat(np.arange(10), 750)
    p = dirichlet_partition(ty, hy, 20, 0.1, np.random.default_rng(3))
    assert min(map(len, p.train)) >= 200 and min(map(len, p.holdout)) >= 20
    assert sorted(np.concatenate(p.train).tolist()) == list(range(len(ty)))
    assert sorted(np.concatenate(p.holdout).tolist()) == list(range(len(hy)))


def test_tv_distance():
    g = np.repeat(np.arange(10), 10)
    assert label_tv_distance(g, g) == 0
    assert label_tv_distance(np.zeros(5, dtype=int), g) == pytest.approx(0.9)


def test_trimmed_mean_removes_extremes():
    U = torch.tensor([[0.0], [1.0], [2.0], [3.0], [100.0]])
    assert trimmed_mean(U, 1).item() == pytest.approx(2.0)
    with pytest.raises(ValueError):
        trimmed_mean(U, 3)


def test_scaled_rank_average_ties():
    r = scaled_avg_rank(np.array([1.0, 1.0, 3.0]))
    assert r.tolist() == [0.25, 0.25, 1.0]


def test_cosine_zero_vector_is_zero():
    U = torch.tensor([[1.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    C = cosine_matrix(U)
    assert C[0, 1] == 0 and C[1, 2] == 0 and C[1, 1] == 0
    assert C[0, 2] == pytest.approx(2 ** -0.5)


def test_attacks():
    U = torch.randn(6, 4)
    att = np.array([1, 4])
    A1 = apply_attack(U, att, "A1", 0)
    assert torch.allclose(A1[att], -U[att]) and torch.allclose(A1[[0, 2, 3, 5]], U[[0, 2, 3, 5]])
    assert torch.allclose(A1.norm(dim=1), U.norm(dim=1))
    A2 = apply_attack(U, att, "A2", 1.0)
    target = U.mean(0) + U.std(0, unbiased=False)
    assert torch.allclose(A2[1], target) and torch.allclose(A2[4], target)
    assert apply_attack(U, att, "clean", 1.0) is U
    q = reported_q(np.zeros(6), att, "A1")
    assert q[1] == 1 and q[4] == 1 and q[0] == 0
    assert reported_q(np.zeros(6), att, "clean").sum() == 0


def test_krum_prefers_cluster():
    torch.manual_seed(0)
    U = torch.cat([torch.randn(16, 5) * 0.1, torch.randn(4, 5) * 0.1 + 10])
    s = krum_scores(U, 4)
    assert s[:16].max() < s[16:].min()
    sel = krum_select(U, 10, 4, np.arange(20))
    assert all(i < 16 for i in sel)


def test_adaselect_ranking_and_ablations():
    # q favors client 0, d (norm) penalises client 1
    U = torch.tensor([[1.0, 0.0], [5.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    q = np.array([0.9, 0.95, 0.1, 0.2])
    order = np.arange(4)
    sel = adaselect(q, U, 2, AdaWeights(1, 1, 0), order)
    # r(q)=[2/3,1,0,1/3], r(d)=[0,1,0,2/3] (norms 1,5,1,1.41 -> avg ranks)
    assert sel[0] == 0
    # q-only rule picks the two highest q
    assert set(adaselect(q, U, 2, AdaWeights(1, 0, 0), order)) == {0, 1}
    # with only diversity, the second pick is orthogonal/opposite to the first
    sel_g = adaselect(q, U, 2, AdaWeights(0, 0, 1), np.array([3, 0, 1, 2]))
    assert sel_g[0] == 3  # all tied initially -> seeded order decides


def test_adaselect_tie_break_uses_seeded_order():
    U = torch.ones(5, 3)
    q = np.ones(5)
    assert adaselect(q, U, 3, AdaWeights(), np.array([4, 2, 0, 1, 3])) == [4, 2, 0]


def test_select_and_aggregate_shapes():
    U = torch.randn(20, 7)
    q = np.random.default_rng(0).random(20)
    rng = np.random.default_rng(0)
    for m in ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7"]:
        agg, sel = select_and_aggregate(m, U, q, 10, 4, np.arange(20), rng)
        assert agg.shape == (7,)
        if m in ("M0", "M1"):
            assert sel is None
        else:
            assert len(sel) == 10 and len(set(sel)) == 10
    agg, sel = select_and_aggregate("M3", U, q, 10, 4, np.arange(20), rng)
    assert torch.allclose(agg, trimmed_mean(U[sel], 2))
