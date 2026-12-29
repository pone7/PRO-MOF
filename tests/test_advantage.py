"""Unit tests verifying exact analytical Pass@K GRPO advantage formulas."""

import itertools
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pro_mof.rl.advantage import compute_pass_at_k_advantages


def brute_force_pass_k(rewards: list[float], k: int, eps: float = 1e-6) -> list[float]:
    n = len(rewards)
    subsets = list(itertools.combinations(range(n), k))
    max_vals = [max(rewards[i] for i in sub) for sub in subsets]
    mu = sum(max_vals) / len(max_vals)
    var = sum((v - mu) ** 2 for v in max_vals) / len(max_vals)
    std = math.sqrt(var)
    out = []
    for i in range(n):
        cond_vals = [max(rewards[j] for j in sub) for sub in subsets if i in sub]
        cond_mean = sum(cond_vals) / len(cond_vals)
        out.append((cond_mean - mu) / (std + eps))
    return out


def test_pass_k_equals_bruteforce_continuous():
    rewards = [0.2, -1.5, 2.7, 0.2, 1.1, 3.4, -0.4, 2.7, 0.9, 1.8]
    for k in (1, 2, 3, 4, 5):
        bf = torch.tensor(brute_force_pass_k(rewards, k), dtype=torch.float32)
        got = compute_pass_at_k_advantages(torch.tensor(rewards, dtype=torch.float32), k=k)
        max_diff = (bf - got).abs().max().item()
        assert max_diff < 1e-5, f"Mismatch for k={k}: max_diff={max_diff}, bf={bf}, got={got}"


def test_pass_k_equals_chen2025_binary():
    # Binary rewards: N=16, N_pos=4, N_neg=12, k=3
    n, n_pos, k = 16, 4, 3
    n_neg = n - n_pos
    rewards = torch.tensor([1.0] * n_pos + [0.0] * n_neg)
    got = compute_pass_at_k_advantages(rewards, k=k, eps=1e-9)

    r_bar = 1.0 - math.comb(n_neg, k) / math.comb(n, k)
    sigma = math.sqrt(r_bar * (1.0 - r_bar))
    a_pos = (1.0 - r_bar) / (sigma + 1e-9)
    a_neg = (1.0 - r_bar - math.comb(n_neg - 1, k - 1) / math.comb(n - 1, k - 1)) / (sigma + 1e-9)

    assert abs(got[0].item() - a_pos) < 1e-5, f"A_pos mismatch: {got[0].item()} vs {a_pos}"
    assert abs(got[-1].item() - a_neg) < 1e-5, f"A_neg mismatch: {got[-1].item()} vs {a_neg}"


if __name__ == "__main__":
    test_pass_k_equals_bruteforce_continuous()
    test_pass_k_equals_chen2025_binary()
    print("ALL PASS@K ADVANTAGE TESTS PASSED!")
