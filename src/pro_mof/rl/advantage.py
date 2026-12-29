"""Pass@K Group Relative Policy Optimization (GRPO) advantage estimators.

Implements:
1. Standard Pass@1 GRPO advantage (Eq. 1 / Eq. 4).
2. Exact analytical Pass@K advantage following Chen et al. (2025),
   "Pass@k Training for Adaptively Balancing Exploration and Exploitation of
   Large Reasoning Models" (arXiv:2508.10751), generalized analytically from
   binary rewards to arbitrary continuous scalar rewards R_1, ..., R_N.
"""

from __future__ import annotations

import math
from typing import Optional

import torch


def _comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return 0.0
    return float(math.comb(n, k))


def compute_pass_at_k_advantages(
    rewards: torch.Tensor,
    k: int = 3,
    eps: float = 1e-6,
    binary_success: Optional[torch.Tensor] = None,
    binary_weight: float = 0.0,
) -> torch.Tensor:
    """Compute exact analytical Pass@K group-relative advantages.

    Given a group of N scalar rewards R_1, ..., R_N, consider drawing a subset S
    of size K without replacement from {1, ..., N}, with subset reward
    M(S) = max_{j in S} R_j.

    Let:
        mu_K    = E_{|S|=K}[M(S)]
        sigma_K = Std_{|S|=K}[M(S)]
        r_i^(K) = E_{|S|=K}[M(S) | i in S]

    Then the Pass@K group-relative advantage of sample i is:
        A_i^(K) = (r_i^(K) - mu_K) / (sigma_K + eps)

    Properties:
    - When k == 1, this reduces identically to standard GRPO:
          A_i^(1) = (R_i - mean(R)) / (std(R) + eps).
    - When R_i in {0, 1}, this reduces algebraically identically to Chen et al. (2025):
          R_bar = 1 - C(N_neg, k) / C(N, k)
          A_pos = (1 - R_bar) / sqrt(R_bar * (1 - R_bar))
          A_neg = (1 - R_bar - C(N_neg - 1, k - 1) / C(N - 1, k - 1)) / sqrt(R_bar * (1 - R_bar)).
    - Ties are handled cleanly by averaging r_i^(K) across equal-reward samples,
      making the estimator strictly permutation-invariant.

    Args:
        rewards: 1D tensor of shape [N] (or 2D [B, N], computed independently per row).
        k: Pass@K parameter (1 <= k <= N).
        eps: Numerical stability constant.
        binary_success: Optional binary tensor (same shape as rewards) to blend
            exact binary Pass@K advantage with continuous Pass@K advantage.
        binary_weight: Blend weight in [0, 1] for binary_success if provided.

    Returns:
        Tensor of advantages with the same shape and device as `rewards`.
    """
    if rewards.ndim == 2:
        rows = [
            compute_pass_at_k_advantages(
                rewards[b],
                k=k,
                eps=eps,
                binary_success=None if binary_success is None else binary_success[b],
                binary_weight=binary_weight,
            )
            for b in range(rewards.shape[0])
        ]
        return torch.stack(rows, dim=0)

    if rewards.ndim != 1:
        raise ValueError(f"Expected 1D or 2D rewards tensor, got shape {rewards.shape}")

    n = rewards.shape[0]
    if n <= 1:
        return torch.zeros_like(rewards, dtype=torch.float32)

    k_eff = max(1, min(int(k), n))
    r_f64 = rewards.detach().to(dtype=torch.float64, device="cpu")

    if k_eff == 1:
        mu = r_f64.mean()
        std = r_f64.std(unbiased=False)
        adv = (r_f64 - mu) / (std + eps)
    else:
        # Sort ascending: r_sorted[0] <= ... <= r_sorted[n-1]
        r_sorted, order = torch.sort(r_f64, stable=True)
        r_list = r_sorted.tolist()

        denom_total = _comb(n, k_eff)
        denom_cond = _comb(n - 1, k_eff - 1)

        # Subset-max probability distribution over ranks j = k_eff-1 .. n-1
        p_max = [_comb(j, k_eff - 1) / denom_total for j in range(n)]
        mu_k = sum(p_max[j] * r_list[j] for j in range(k_eff - 1, n))
        var_k = sum(p_max[j] * ((r_list[j] - mu_k) ** 2) for j in range(k_eff - 1, n))
        std_k = math.sqrt(max(var_k, 0.0))

        if std_k < 1e-12:
            adv_sorted = [0.0] * n
        else:
            # Suffix sums of C(j-1, k_eff-2) * r_list[j] for j = 0 .. n-1
            terms = [
                (_comb(j - 1, k_eff - 2) * r_list[j]) if j >= max(1, k_eff - 1) else 0.0
                for j in range(n)
            ]
            suffix = [0.0] * (n + 1)
            for j in range(n - 1, -1, -1):
                suffix[j] = suffix[j + 1] + terms[j]

            cond_vals = [0.0] * n
            for m in range(n):
                self_term = _comb(m, k_eff - 1) * r_list[m]
                higher_term = suffix[m + 1]
                cond_vals[m] = (self_term + higher_term) / denom_cond

            # Enforce strict permutation invariance for tied rewards
            i = 0
            while i < n:
                j = i + 1
                while j < n and abs(r_list[j] - r_list[i]) <= 1e-12:
                    j += 1
                if j - i > 1:
                    avg_val = sum(cond_vals[i:j]) / (j - i)
                    for idx in range(i, j):
                        cond_vals[idx] = avg_val
                i = j

            adv_sorted = [(c - mu_k) / (std_k + eps) for c in cond_vals]

        adv = torch.empty(n, dtype=torch.float64)
        adv[order] = torch.tensor(adv_sorted, dtype=torch.float64)

    if binary_success is not None and binary_weight > 0.0:
        b_adv = compute_pass_at_k_advantages(
            binary_success.to(dtype=torch.float64),
            k=k_eff,
            eps=eps,
            binary_success=None,
            binary_weight=0.0,
        ).to(device="cpu", dtype=torch.float64)
        adv = (1.0 - binary_weight) * adv + binary_weight * b_adv

    return adv.to(device=rewards.device, dtype=torch.float32)


def compute_high_level_reward(
    low_level_rewards: torch.Tensor,
    mode: str = "max",
    k: int = 3,
) -> torch.Tensor:
    """Compute high-level chemical policy credit assignment from k low-level rewards.

    Algorithm 1 line 12: R_chem,j = max(R_{j,1}, ..., R_{j,k}).
    """
    if mode == "max":
        return low_level_rewards.max(dim=-1).values
    elif mode == "pass_k_mean":
        # Expected maximum over random K-subsets
        if low_level_rewards.ndim == 1:
            r_sorted = torch.sort(low_level_rewards).values
            n = r_sorted.shape[0]
            k_eff = max(1, min(k, n))
            weights = torch.tensor(
                [_comb(j, k_eff - 1) / _comb(n, k_eff) for j in range(n)],
                device=low_level_rewards.device,
                dtype=low_level_rewards.dtype,
            )
            return (weights * r_sorted).sum()
        return torch.stack(
            [compute_high_level_reward(row, mode="pass_k_mean", k=k) for row in low_level_rewards]
        )
    else:
        raise ValueError(f"Unknown high-level credit mode: {mode}")
