"""Multi-objective UMA reward function and reward annealing curriculum (Eq. 3, 5, 13)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from pro_mof.config import HGRPOConfig
from pro_mof.env.uma_evaluator import UMAResult
from pro_mof.env.zeo_evaluator import ZeoResult


@dataclass
class RewardOutput:
    total_reward: float
    effective_reward: float
    stability_reward: float
    property_reward: float
    is_stable: bool
    is_on_target: bool
    is_success: bool
    property_value: float
    formation_energy: float


def compute_annealing_weight(step_or_eval_count: int, warmup_iters: int) -> float:
    """Reward annealing schedule w_anneal(i) = min(1, i / I_warmup) (Eq. 5)."""
    if warmup_iters <= 0:
        return 1.0
    if warmup_iters >= 10**8:
        # w/o RL Reward ablation (I_warmup = infinity)
        return 0.0
    return float(min(1.0, max(0, step_or_eval_count) / float(warmup_iters)))


def compute_stability_reward(
    formation_energy: float,
    valid: bool,
    e_min: float = -1.2,
    stability_threshold: float = -0.165,
) -> float:
    """Stability reward from UMA formation energy (eV/atom)."""
    if not valid or not math.isfinite(formation_energy):
        return -3.0
    ref_delta = max(stability_threshold - e_min, 0.2)
    delta = max(formation_energy - e_min, 0.05)
    delta = min(delta, 12.0)
    r_log = -1.8 * math.log(delta / ref_delta)
    r_lin = -2.2 * (formation_energy - stability_threshold)
    stab_bonus = 0.8 if (formation_energy <= stability_threshold) else 0.0
    return float(np.clip(0.55 * r_log + 0.45 * r_lin + stab_bonus, -3.5, 4.5))


def compute_task_rewards(
    cfg: HGRPOConfig,
    uma_results: List[UMAResult],
    zeo_results: Optional[List[ZeoResult]],
    co2_preds: Optional[np.ndarray],
    anneal_weight: float = 1.0,
) -> List[RewardOutput]:
    """Compute multi-objective total reward, annealed effective reward, and success flags."""
    outputs: List[RewardOutput] = []
    n = len(uma_results)

    for i in range(n):
        u = uma_results[i]
        z = zeo_results[i] if zeo_results is not None else None
        co2 = float(co2_preds[i]) if co2_preds is not None else 0.0

        e_form = float(u.formation_energy_ev_atom)
        stab_th = (
            cfg.co2_stability_threshold
            if cfg.task == "max_co2"
            else cfg.stability_energy_threshold
        )
        is_stable = bool(u.valid and (e_form <= stab_th))
        force_ok = (
            cfg.max_force_threshold is None
            or cfg.max_force_threshold <= 0.0
            or (math.isfinite(u.max_force) and float(u.max_force) <= float(cfg.max_force_threshold))
        )
        r_stab = compute_stability_reward(
            e_form, u.valid, e_min=cfg.e_min, stability_threshold=stab_th
        )

        if cfg.task == "max_co2":
            prop_val = co2 if (u.valid and z is not None and z.valid and z.pld >= 2.4) else 0.0
            is_on_target = bool(prop_val >= cfg.co2_success_threshold)
            is_success = bool(is_stable and is_on_target and force_ok)
            if u.valid and z is not None and z.valid and z.pld >= 2.4:
                base_co2 = prop_val / max(cfg.co2_success_threshold, 0.5)
                if is_stable:
                    r_prop = base_co2 + (1.2 if is_on_target else 0.0)
                else:
                    r_prop = 0.35 * base_co2
            else:
                r_prop = -1.5
            r_total = cfg.w_stability * r_stab + cfg.w_property * r_prop

        elif cfg.task == "target_pld":
            pld = float(z.pld) if (z is not None and z.valid) else 0.0
            prop_val = pld
            is_on_target = bool(
                (z is not None and z.valid) and (abs(pld - cfg.target_pld) <= cfg.target_pld_tol)
            )
            is_success = bool(is_stable and is_on_target and force_ok)
            if u.valid and z is not None and z.valid and pld > 0.1:
                err = abs(pld - cfg.target_pld)
                base_prop = 1.2 * math.exp(-0.5 * (err / 1.2) ** 2) - 0.12 * min(err, 8.0)
                if is_stable:
                    r_prop = (
                        base_prop
                        + 0.6 * math.exp(-0.5 * (err / 0.5) ** 2)
                        + (1.5 if is_on_target else 0.0)
                    )
                else:
                    r_prop = 0.35 * base_prop
            else:
                r_prop = -1.5
            r_total = cfg.w_stability * r_stab + cfg.w_property * r_prop

        elif cfg.task == "min_energy":
            prop_val = e_form
            is_on_target = bool(u.valid and (e_form <= cfg.min_energy_success_threshold))
            is_success = bool(
                is_stable and is_on_target and force_ok and (z is None or not z.valid or z.pld >= 2.4)
            )
            if u.valid:
                r_prop = max(0.0, -(e_form - cfg.stability_energy_threshold)) * 2.5 + (
                    1.5 if is_success else 0.0
                )
            else:
                r_prop = -2.0
            r_total = cfg.w_stability * r_stab + cfg.w_property * r_prop

        else:
            raise ValueError(f"Unknown task: {cfg.task}")

        r_eff = float(anneal_weight * r_total)
        outputs.append(
            RewardOutput(
                total_reward=float(r_total),
                effective_reward=r_eff,
                stability_reward=float(r_stab),
                property_reward=float(r_prop),
                is_stable=is_stable,
                is_on_target=is_on_target,
                is_success=is_success,
                property_value=float(prop_val),
                formation_energy=e_form,
            )
        )

    return outputs
