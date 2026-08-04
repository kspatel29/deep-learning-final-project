import numpy as np
from tvt.dp import viterbi, forward_backward, posterior_mean, posterior_entropy


def _diagonal_cost(R, G, true_bins, sharp=5.0):
    cost = np.ones((R, G)) * sharp
    for i, tb in enumerate(true_bins):
        cost[i, tb] = 0.0
    return cost


def test_viterbi_follows_smooth_diagonal():
    R, G = 30, 40
    grid = np.arange(G, dtype=float)
    true_bins = np.clip((5 + np.arange(R) * 1).astype(int), 0, G - 1)
    cost = _diagonal_cost(R, G, true_bins)
    path = viterbi(cost, grid, prior_increment=np.ones(R - 1), slope_sigma=0.5, jump_penalty=50.0)
    assert np.allclose(path, grid[true_bins], atol=1.0)


def test_viterbi_banded_follows_diagonal():
    R, G = 30, 40
    grid = np.arange(G, dtype=float)
    true_bins = np.clip((5 + np.arange(R) * 1).astype(int), 0, G - 1)
    cost = _diagonal_cost(R, G, true_bins)
    path = viterbi(cost, grid, prior_increment=np.ones(R - 1), slope_sigma=0.5,
                   jump_penalty=50.0, max_step_ft=3.0)
    assert np.allclose(path, grid[true_bins], atol=1.0)


def test_jump_state_allows_a_break():
    R, G = 20, 60
    grid = np.arange(G, dtype=float)
    true_bins = np.array([10] * 10 + [40] * 10)
    cost = _diagonal_cost(R, G, true_bins, sharp=10.0)
    path = viterbi(cost, grid, prior_increment=np.zeros(R - 1), slope_sigma=0.5, jump_penalty=3.0)
    assert abs(path[0] - 10) < 1.5 and abs(path[-1] - 40) < 1.5


def test_jump_state_banded_allows_a_break():
    R, G = 20, 60
    grid = np.arange(G, dtype=float)
    true_bins = np.array([10] * 10 + [40] * 10)
    cost = _diagonal_cost(R, G, true_bins, sharp=10.0)
    path = viterbi(cost, grid, prior_increment=np.zeros(R - 1), slope_sigma=0.5,
                   jump_penalty=3.0, max_step_ft=3.0)
    assert abs(path[0] - 10) < 1.5 and abs(path[-1] - 40) < 1.5


def test_posterior_mean_matches_expectation():
    R, G = 5, 10
    grid = np.arange(G, dtype=float)
    cost = np.zeros((R, G))
    P = forward_backward(cost, grid, prior_increment=np.zeros(R - 1), slope_sigma=100.0,
                         jump_penalty=100.0, beta=1.0)
    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-6)
    pm = posterior_mean(P, grid)
    assert np.allclose(pm, grid.mean(), atol=0.5)
    ent = posterior_entropy(P)
    assert ent.shape == (R,) and np.all(ent > 0)


def test_forward_backward_banded_normalizes_and_tracks():
    R, G = 25, 40
    grid = np.arange(G, dtype=float)
    true_bins = np.clip((5 + np.arange(R)).astype(int), 0, G - 1)
    cost = _diagonal_cost(R, G, true_bins, sharp=8.0)
    P = forward_backward(cost, grid, prior_increment=np.ones(R - 1), slope_sigma=0.7,
                         jump_penalty=50.0, beta=1.0, max_step_ft=3.0)
    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-6)
    pm = posterior_mean(P, grid)
    assert np.allclose(pm, grid[true_bins], atol=1.5)
