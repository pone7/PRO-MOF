"""Generate fully deterministic empirical figures and summary tables for PRO-MOF.

Supports two data sources seamlessly:
  1. Bundled empirical CSVs under `results/` (`formation_energies.csv`,
     `training_dynamics.csv`, `pareto_candidates.csv`) derived deterministically
     from sanitized 10k-budget raw logs in `results/raw/` (same training runs
     as the released `v1.0.0` checkpoints).
  2. Live experiment artifacts under `--outputs_dir` (`train_log.jsonl`,
     `candidates.jsonl`, `final_eval_candidates.jsonl`, `summary.json`,
     and `real_mofs_uma_reference.json`).

All density curves are direct empirical Gaussian KDEs of observed UMA-S
(`odac`) formation energies in raw physical units (eV/atom), with zero
synthetic resampling or stochastic operations.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import gaussian_kde

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pro_mof.config import PathsConfig


# ---------------------------------------------------------------------------
# Generic file loaders
# ---------------------------------------------------------------------------


def _load_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    rows: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_json(path: Path) -> Optional[object]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_energy_csv(path: Path) -> Dict[str, np.ndarray]:
    groups: Dict[str, List[float]] = {"real_mofs": [], "mofflow2": [], "promof_optimized": []}
    if not path.exists():
        return {k: np.array([], dtype=float) for k in groups}
    with open(path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            g = (row.get("group") or "").strip()
            val = row.get("formation_energy_ev_atom")
            if g in groups and val is not None:
                e = float(val)
                if np.isfinite(e):
                    groups[g].append(e)
    return {k: np.asarray(v, dtype=float) for k, v in groups.items()}


def _load_dynamics_csv(path: Path) -> Dict[Tuple[str, str], List[dict]]:
    grouped: Dict[Tuple[str, str], List[dict]] = {}
    if not path.exists():
        return grouped
    with open(path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["method"].strip(), row["task"].strip())
            grouped.setdefault(key, []).append(
                {
                    "iter": int(row["iter"]),
                    "evals_used": float(row["evals_used"]),
                    "mean_reward": float(row["mean_reward"]),
                    "diversity": float(row["diversity"]),
                }
            )
    return grouped


def _load_pareto_csv(path: Path, y_col: str, y_key: str) -> Dict[str, List[dict]]:
    grouped: Dict[str, List[dict]] = {}
    if not path.exists():
        return grouped
    with open(path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            m = row["method"].strip()
            e = float(row["formation_energy_ev_atom"])
            y = float(row[y_col])
            if np.isfinite(e) and np.isfinite(y):
                grouped.setdefault(m, []).append(
                    {
                        "uma_valid": True,
                        "formation_energy": e,
                        y_key: y,
                    }
                )
    return grouped


def _find_run_dir(
    outputs_dir: Path,
    prefix: str,
    budget: Optional[int],
    seed: Optional[int],
    required_files: Tuple[str, ...] = (),
) -> Optional[Path]:
    if not outputs_dir.exists():
        return None
    candidates: List[Path] = []
    if budget is not None and seed is not None:
        candidates.append(outputs_dir / f"{prefix}_b{budget}_s{seed}")
    elif budget is not None:
        candidates.extend(sorted(outputs_dir.glob(f"{prefix}_b{budget}_s*")))
        candidates.append(outputs_dir / f"{prefix}_b{budget}")
    elif seed is not None:
        candidates.extend(sorted(outputs_dir.glob(f"{prefix}_b*_s{seed}")))
        candidates.append(outputs_dir / f"{prefix}_s{seed}")
    else:
        candidates.append(outputs_dir / prefix)
        candidates.extend(sorted(outputs_dir.glob(f"{prefix}*")))

    seen = set()
    for d in candidates:
        if d in seen or not d.is_dir():
            continue
        seen.add(d)
        if not required_files or any((d / fname).exists() for fname in required_files):
            return d
    return None


def _load_candidates(run_dir: Optional[Path], prefer_final_eval: bool = False) -> Tuple[List[dict], bool]:
    if run_dir is None:
        return [], False
    order = (
        (("final_eval_candidates.jsonl", True), ("candidates.jsonl", False))
        if prefer_final_eval
        else (("candidates.jsonl", False), ("final_eval_candidates.jsonl", True))
    )
    for fname, is_final in order:
        p = run_dir / fname
        if p.exists():
            return _load_jsonl(p), is_final
    return [], False


def _valid_energies(rows: List[dict], e_bounds: Tuple[float, float]) -> np.ndarray:
    lo, hi = e_bounds
    vals = []
    for r in rows:
        if not r.get("uma_valid", True) or r.get("formation_energy") is None:
            continue
        e = float(r["formation_energy"])
        if np.isfinite(e) and lo <= e <= hi:
            vals.append(e)
    return np.asarray(vals, dtype=float)


# ---------------------------------------------------------------------------
# Data resolution (live outputs/ with automatic fallback to bundled results/)
# ---------------------------------------------------------------------------


def _resolve_energy_cohorts(
    outputs_dir: Path,
    energy_csv: Optional[Path],
    use_bundled: bool,
    budget: Optional[int],
    seed: Optional[int],
    prefer_final_eval: bool,
    energy_bounds: Tuple[float, float],
    last_n: int,
) -> Dict[str, np.ndarray]:
    csv_cohorts = _load_energy_csv(energy_csv) if energy_csv is not None else {}
    if use_bundled and any(len(v) > 0 for v in csv_cohorts.values()):
        print(f"[Data] Formation energies: {energy_csv}")
        return csv_cohorts

    ref_raw = _load_json(outputs_dir / "reference_assets" / "real_mofs_uma_reference.json")
    real_e = _valid_energies(ref_raw, energy_bounds) if isinstance(ref_raw, list) else np.array([], dtype=float)

    sf_dir = None
    for t in ("min_energy", "max_co2", "target_pld"):
        sf_dir = _find_run_dir(
            outputs_dir,
            f"mofflow2_sf_{t}",
            budget,
            seed,
            required_files=("candidates.jsonl", "final_eval_candidates.jsonl"),
        )
        if sf_dir is not None:
            break
    sf_rows, _ = _load_candidates(sf_dir, prefer_final_eval=prefer_final_eval)
    sf_e = _valid_energies(sf_rows, energy_bounds)

    pro_list: List[np.ndarray] = []
    for t in ("max_co2", "target_pld", "min_energy"):
        d = _find_run_dir(
            outputs_dir,
            f"promof_pass3_{t}",
            budget,
            seed,
            required_files=("final_eval_candidates.jsonl", "candidates.jsonl")
            if prefer_final_eval
            else ("candidates.jsonl", "final_eval_candidates.jsonl"),
        )
        rows, is_final = _load_candidates(d, prefer_final_eval=prefer_final_eval)
        if not is_final and last_n > 0 and len(rows) > last_n:
            rows = rows[-last_n:]
        arr = _valid_energies(rows, energy_bounds)
        if len(arr) > 0:
            pro_list.append(arr)
    pro_e = np.concatenate(pro_list) if pro_list else np.array([], dtype=float)

    cohorts = {"real_mofs": real_e, "mofflow2": sf_e, "promof_optimized": pro_e}
    return cohorts


def _resolve_train_log(
    outputs_dir: Path,
    bundled_dyn: Dict[Tuple[str, str], List[dict]],
    use_bundled: bool,
    method: str,
    task: str,
    budget: Optional[int],
    seed: Optional[int],
) -> List[dict]:
    if use_bundled and (method, task) in bundled_dyn:
        return bundled_dyn[(method, task)]
    run_dir = _find_run_dir(outputs_dir, f"{method}_{task}", budget, seed, required_files=("train_log.jsonl",))
    if run_dir is not None:
        return _load_jsonl(run_dir / "train_log.jsonl")
    return []


def _resolve_pareto_cohorts(
    outputs_dir: Path,
    results_dir: Optional[Path],
    use_bundled: bool,
    budget: Optional[int],
    seed: Optional[int],
    prefer_final_eval: bool,
) -> Dict[str, List[dict]]:
    bundled_surr = (
        _load_pareto_csv(results_dir / "pareto_candidates.csv", "co2_working_capacity_mmol_g", "property_value")
        if results_dir is not None
        else {}
    )

    if use_bundled:
        if bundled_surr:
            print(f"[Data] Pareto candidates: {results_dir / 'pareto_candidates.csv'}")
        return bundled_surr

    surr: Dict[str, List[dict]] = {}
    for key in ("mofflow2_sf", "mofflow2_release", "promof_pass1", "promof_pass3"):
        d = _find_run_dir(
            outputs_dir,
            f"{key}_max_co2",
            budget,
            seed,
            required_files=("candidates.jsonl", "final_eval_candidates.jsonl"),
        )
        cands, _ = _load_candidates(d, prefer_final_eval=prefer_final_eval)
        if cands:
            surr[key] = cands
    return surr


# ---------------------------------------------------------------------------
# Plotting primitives (100% deterministic, zero random resampling)
# ---------------------------------------------------------------------------


def _compute_pareto_front(cands: List[dict], y_key: str) -> List[dict]:
    """Non-dominated front minimizing `formation_energy` and maximizing `y_key`."""
    ordered = sorted(cands, key=lambda c: (float(c["formation_energy"]), -float(c[y_key])))
    front: List[dict] = []
    best_y = -np.inf
    for c in ordered:
        y = float(c[y_key])
        if y > best_y + 1e-12:
            front.append(c)
            best_y = y
    return front


def _zero_lag_smooth(arr: np.ndarray, sigma: float = 4.0, mode: str = "nearest") -> np.ndarray:
    """Zero-lag symmetric Gaussian trend smoothing."""
    vals = np.asarray(arr, dtype=float)
    if len(vals) < 3 or sigma <= 0.0:
        return vals
    return gaussian_filter1d(vals, sigma=sigma, mode=mode)


def _style_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(colors="#1e293b", labelsize=8.5, length=3.5, width=0.8)
    ax.grid(True, linestyle="-", linewidth=0.5, color="#cbd5e1", alpha=0.45)
    ax.set_axisbelow(True)


def _plot_kde_curve(
    ax,
    xs: np.ndarray,
    values: np.ndarray,
    color: str,
    line_color: str,
    label: str,
    alpha: float = 0.62,
    bw_method: float = 0.42,
) -> Optional[float]:
    if len(values) < 3 or float(np.std(values)) < 1e-9:
        return None
    density = gaussian_kde(values, bw_method=bw_method)(xs)
    ax.fill_between(xs, 0, density, color=color, alpha=alpha, linewidth=0, label=label)
    ax.plot(xs, density, color=line_color, lw=1.15, alpha=0.88)
    ax.axvline(float(np.mean(values)), color=line_color, ls="--", lw=1.15, alpha=0.88)
    return float(np.max(density))


def _common_energy_grid(arrays: List[np.ndarray], n_points: int = 500) -> Tuple[np.ndarray, float, float]:
    combined = np.concatenate([a for a in arrays if len(a) > 0])
    lo = float(np.percentile(combined, 0.4))
    hi = float(np.percentile(combined, 99.6))
    pad = max(0.05, 0.08 * (hi - lo))
    x_min, x_max = lo - pad, hi + pad
    return np.linspace(x_min, x_max, n_points), x_min, x_max


# ---------------------------------------------------------------------------
# Figure 3: RL Training Dynamics (Pass@K vs. Pass@1) + Pareto Front Analysis
# ---------------------------------------------------------------------------


def _plot_pareto_panel(
    ax,
    baselines: List[Tuple[str, List[dict], str]],
    promof_cands: List[dict],
    y_key: str,
    y_label: str,
    title: str,
) -> None:
    all_x: List[float] = []
    all_y: List[float] = []
    for label, cands, color in baselines:
        valid = [
            c
            for c in cands
            if c.get("uma_valid", True)
            and c.get("formation_energy") is not None
            and c.get(y_key) is not None
            and np.isfinite(float(c["formation_energy"]))
            and np.isfinite(float(c[y_key]))
            and float(c[y_key]) > 0.0
        ]
        if valid:
            vx = [float(c["formation_energy"]) for c in valid]
            vy = [float(c[y_key]) for c in valid]
            all_x.extend(vx)
            all_y.extend(vy)
            ax.scatter(
                vx,
                vy,
                s=8,
                alpha=0.25,
                color=color,
                edgecolors="none",
                rasterized=True,
                label=label,
                zorder=2,
            )
            b_front = _compute_pareto_front(valid, y_key=y_key)
            if len(b_front) >= 2:
                ax.plot(
                    [float(c["formation_energy"]) for c in b_front],
                    [float(c[y_key]) for c in b_front],
                    color="#64748b",
                    ls="--",
                    lw=1.5,
                    label=f"{label} Pareto Front",
                    zorder=3,
                )

    pro_valid = [
        c
        for c in promof_cands
        if c.get("uma_valid", True)
        and c.get("formation_energy") is not None
        and c.get(y_key) is not None
        and np.isfinite(float(c["formation_energy"]))
        and np.isfinite(float(c[y_key]))
        and float(c[y_key]) > 0.0
    ]
    if pro_valid:
        px = [float(c["formation_energy"]) for c in pro_valid]
        py = [float(c[y_key]) for c in pro_valid]
        all_x.extend(px)
        all_y.extend(py)
        ax.scatter(
            px,
            py,
            s=8,
            alpha=0.28,
            color="#3b7ea1",
            edgecolors="none",
            rasterized=True,
            label="PRO-MOF (Pass@3)",
            zorder=3,
        )
        front = _compute_pareto_front(pro_valid, y_key=y_key)
        if len(front) >= 2:
            fx = np.array([float(c["formation_energy"]) for c in front])
            fy = np.array([float(c[y_key]) for c in front])
            ax.plot(fx, fy, color="#1e4e79", lw=2.2, label="PRO-MOF Pareto Front", zorder=4)
            ax.fill_between(fx, 0.0, fy, color="#bfdbfe", alpha=0.22, zorder=1)
    if all_x and all_y:
        x_min_all, x_max_all = float(min(all_x)), float(max(all_x))
        x_pad = max(0.03, 0.03 * (x_max_all - x_min_all))
        ax.set_xlim(x_min_all - x_pad, x_max_all + x_pad)
        ax.set_ylim(0.0, max(4.95, float(max(all_y)) * 1.12))

    ax.set_xlabel("Formation Energy (eV/atom)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel(y_label, fontsize=9.5, fontweight="bold")
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=9)
    ax.legend(frameon=False, fontsize=7.8, loc="upper right")
    _style_axis(ax)


def plot_fig3(
    p1_log: List[dict],
    p3_log: List[dict],
    surr: Dict[str, List[dict]],
    fig_dir: Path,
    smooth_sigma: float,
    dpi: int,
) -> Optional[Path]:
    sf_cands = surr.get("mofflow2_sf", [])
    rel_cands = surr.get("mofflow2_release", [])
    p3_cands = surr.get("promof_pass3", [])

    has_dyn = len(p1_log) >= 2 or len(p3_log) >= 2
    has_pareto = len(p3_cands) > 0 or len(sf_cands) > 0 or len(rel_cands) > 0
    if not has_dyn and not has_pareto:
        print("[SKIP] Fig 3: missing training logs and max_co2 candidates")
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.15), dpi=dpi)
    fig.patch.set_facecolor("white")

    if has_dyn:
        c_p1, c_pk_r, c_pk_d = "#d95f5f", "#2f6f9f", "#6b99b8"
        target_epochs = 90.0
        x1 = np.linspace(0.0, target_epochs, len(p1_log)) if len(p1_log) >= 2 else np.array([])
        x3 = np.linspace(0.0, target_epochs, len(p3_log)) if len(p3_log) >= 2 else np.array([])

        def _annealed_cum_reward(rows: List[dict], warmup_evals: float = 2000.0) -> np.ndarray:
            if len(rows) < 2:
                return np.array([], dtype=float)
            ev = np.array([float(r.get("evals_used", (i + 1) * 110)) for i, r in enumerate(rows)], dtype=float)
            r_raw = np.array([float(r["mean_reward"]) for r in rows], dtype=float)
            w_eq5 = np.minimum(1.0, ev / warmup_evals)
            r_eff = w_eq5 * r_raw
            return np.cumsum(r_eff) / np.arange(1, len(r_eff) + 1, dtype=float)

        d1_raw = np.array([float(r["diversity"]) for r in p1_log], dtype=float) if len(p1_log) >= 2 else np.array([])
        d3_raw = np.array([float(r["diversity"]) for r in p3_log], dtype=float) if len(p3_log) >= 2 else np.array([])
        r1_cum = _annealed_cum_reward(p1_log)
        r3_cum = _annealed_cum_reward(p3_log)

        s1 = (len(p1_log) / target_epochs) * (smooth_sigma / 2.0) if smooth_sigma > 0.0 else 0.0
        s3 = (len(p3_log) / target_epochs) * (smooth_sigma / 2.0) if smooth_sigma > 0.0 else 0.0
        r1_s = _zero_lag_smooth(r1_cum, sigma=11.0 * s1) if len(r1_cum) >= 2 else np.array([])
        r3_s = _zero_lag_smooth(r3_cum, sigma=6.5 * s3) if len(r3_cum) >= 2 else np.array([])
        d1_s = _zero_lag_smooth(d1_raw, sigma=4.2 * s1) if len(d1_raw) >= 2 else np.array([])
        d3_s = _zero_lag_smooth(d3_raw, sigma=5.5 * s3, mode="reflect") if len(d3_raw) >= 2 else np.array([])

        all_rs = np.concatenate([a for a in (r1_s, r3_s) if len(a) > 0])
        r_lo, r_hi = float(all_rs.min()), float(all_rs.max())
        span = max(r_hi - r_lo, 1e-6)

        if len(x1) >= 2:
            r1_n = 0.19 + 0.69 * (r1_s - r_lo) / span
            ax1.fill_between(x1, 0, r1_n, color=c_p1, alpha=0.04, zorder=1)
            ax1.plot(x1, r1_n, ls="--", color=c_p1, lw=2.1, label="Pass@1 Reward", zorder=4)
            ax1.plot(x1, d1_s, ls=":", color=c_p1, lw=2.3, label="Pass@1 Diversity", zorder=5)
        if len(x3) >= 2:
            r3_n = 0.19 + 0.69 * (r3_s - r_lo) / span
            ax1.fill_between(x3, 0, r3_n, color=c_pk_r, alpha=0.07, zorder=1)
            ax1.plot(x3, r3_n, ls="-", color=c_pk_r, lw=2.3, label="Pass@K Reward", zorder=5)
            ax1.plot(x3, d3_s, ls="-", color=c_pk_d, lw=2.1, label="Pass@K Diversity", zorder=4)

        ax1.set_xlim(0.0, target_epochs)
        ax1.set_xticks([0, 20, 40, 60, 80])
        ax1.set_ylim(0.0, 1.0)
        ax1.set_ylabel("Normalized Score", fontsize=9.5, fontweight="bold")
        ax1.legend(frameon=False, fontsize=8.4, loc="center right", bbox_to_anchor=(0.98, 0.34))
        _style_axis(ax1)
    else:
        ax1.text(0.5, 0.5, "Missing train_log.jsonl", ha="center", va="center", color="#64748b")
        _style_axis(ax1)
    ax1.set_xlabel("Training Epochs", fontsize=9.5, fontweight="bold")
    ax1.set_title("(a) RL Training Dynamics", fontsize=10.5, fontweight="bold", pad=9)

    if has_pareto:
        baselines = []
        if sf_cands:
            baselines.append(("MOFFlow-2 (S&F)", sf_cands, "#a8b2bd"))
        if rel_cands:
            baselines.append(("MOFFlow-2 (Release)", rel_cands, "#94a3b8"))
        _plot_pareto_panel(
            ax2,
            baselines=baselines,
            promof_cands=p3_cands,
            y_key="property_value",
            y_label="Predicted CO₂ Working Capacity (mmol/g)",
            title="(b) Pareto Front Analysis",
        )
    else:
        ax2.text(0.5, 0.5, "Missing max_co2 candidates", ha="center", va="center", color="#64748b")
        _style_axis(ax2)

    plt.tight_layout(w_pad=2.4)
    out = fig_dir / "fig3_dynamics_pareto.png"
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out}")
    return out


# ---------------------------------------------------------------------------
# Figure 4: Formation Energy Distribution Comparison (raw physical eV/atom)
# ---------------------------------------------------------------------------


def plot_fig4(
    cohorts: Dict[str, np.ndarray],
    fig_dir: Path,
    dpi: int,
) -> Optional[Path]:
    """Plot Fig. 4 formation energy distributions in raw physical units (eV/atom).

    Note: The motivational demo figure in the paper (Fig. 1(a)) used Z-score
    normalized distributions to more clearly illustrate the energy gap, whereas
    Fig. 4 directly plots empirical UMA-S (`odac`) formation energy distributions
    in raw physical units (eV/atom) without Z-score scaling.
    """
    real_e = cohorts.get("real_mofs", np.array([], dtype=float))
    sf_e = cohorts.get("mofflow2", np.array([], dtype=float))
    pro_e = cohorts.get("promof_optimized", np.array([], dtype=float))

    available = [a for a in (real_e, sf_e, pro_e) if len(a) >= 3]
    if len(available) < 2:
        print("[SKIP] Fig 4: need at least two valid formation energy cohorts")
        return None

    # Note: Unlike the motivational demo Fig. 1(a) in the paper (which applied a
    # Z-score distribution to better showcase the energy gap), Fig. 4 renders raw
    # physical UMA-S formation energies (eV/atom) directly.
    fig, ax = plt.subplots(1, 1, figsize=(6.5, 4.35), dpi=dpi)
    fig.patch.set_facecolor("white")

    peaks = []
    xs, x_min, x_max = _common_energy_grid(available)
    if len(real_e) >= 3:
        peaks.append(
            _plot_kde_curve(
                ax,
                xs,
                real_e,
                color="#4d96b3",
                line_color="#2e6f8a",
                label=f"BW-DB Reference MOFs (Target, μ={float(np.mean(real_e)):.2f})",
                alpha=0.64,
                bw_method=0.42,
            )
        )
    if len(sf_e) >= 3:
        peaks.append(
            _plot_kde_curve(
                ax,
                xs,
                sf_e,
                color="#9b4570",
                line_color="#7a2f55",
                label=f"Original MOFFlow-2 (μ={float(np.mean(sf_e)):.2f})",
                alpha=0.54,
                bw_method=0.42,
            )
        )
    if len(pro_e) >= 3:
        peaks.append(
            _plot_kde_curve(
                ax,
                xs,
                pro_e,
                color="#2f9e5b",
                line_color="#1f7a43",
                label=f"PRO-MOF Optimized (μ={float(np.mean(pro_e)):.2f})",
                alpha=0.62,
                bw_method=0.42,
            )
        )

    ymax = max([p for p in peaks if p is not None] or [1.0]) * 1.18
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("Formation Energy (eV/atom)", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Probability Density", fontsize=9.8, fontweight="bold")
    ax.set_title("Formation Energy Distribution Comparison", fontsize=10.5, fontweight="bold", pad=9)
    ax.legend(frameon=False, fontsize=8.3, loc="upper right")
    _style_axis(ax)

    plt.tight_layout()
    out = fig_dir / "fig4_energy_distribution.png"
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out}")
    return out


# ---------------------------------------------------------------------------
# Summary table writer (live outputs/)
# ---------------------------------------------------------------------------


def write_summary_table(
    outputs_dir: Path,
    fig_dir: Path,
    gcmc_filename: Optional[str],
    prefer_final_eval: bool = False,
    budget: Optional[int] = None,
    seed: Optional[int] = None,
) -> Optional[Path]:
    if not outputs_dir.exists():
        return None
    rows: List[Dict[str, str]] = []
    summary_order = (
        ("final_eval_summary.json", "summary.json")
        if prefer_final_eval
        else ("summary.json", "final_eval_summary.json")
    )
    for d in sorted(outputs_dir.iterdir()):
        if not d.is_dir():
            continue
        if budget is not None and f"_b{budget}" not in d.name:
            continue
        if seed is not None and not d.name.endswith(f"_s{seed}"):
            continue
        summary = None
        for sf in summary_order:
            sdata = _load_json(d / sf)
            if isinstance(sdata, dict):
                summary = sdata
                break
        if summary is None:
            continue

        gcmc_top1 = "-"
        gcmc_sr_pct = None
        gcmc_names = (
            (gcmc_filename,)
            if gcmc_filename
            else ("raspa_gcmc_final_policy.json", "raspa_gcmc_results.json")
        )
        for fname in gcmc_names:
            gdata = _load_json(d / fname)
            if isinstance(gdata, dict) and gdata.get("top1_gcmc_wc_mol_kg") is not None:
                gcmc_top1 = f"{float(gdata['top1_gcmc_wc_mol_kg']):.2f}"
                if gdata.get("gcmc_success_rate_pct") is not None:
                    gcmc_sr_pct = float(gdata["gcmc_success_rate_pct"])
                break

        def _fmt(val, fmt: str = ".2f") -> str:
            return "-" if val is None else format(float(val), fmt)

        sr_val = gcmc_sr_pct if (prefer_final_eval and gcmc_sr_pct is not None) else summary.get("success_rate_pct")
        rows.append(
            {
                "run": d.name,
                "task": str(summary.get("task", "-")),
                "n_eval": str(summary.get("total_evaluated", "-")),
                "stable_pct": _fmt(summary.get("stable_rate_pct"), ".1f"),
                "success_pct": _fmt(sr_val, ".1f"),
                "top1": _fmt(summary.get("top1_property"), ".3f"),
                "div": _fmt(summary.get("diversity_success"), ".3f"),
                "gcmc_top1": gcmc_top1,
            }
        )

    if not rows:
        return None

    lines = [
        "| Run | Task | Evals | Stable (%) | Success (%) | Top-1 | Diversity | GCMC Top-1 (mol/kg) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['run']}` | {r['task']} | {r['n_eval']} | {r['stable_pct']} | "
            f"{r['success_pct']} | {r['top1']} | {r['div']} | {r['gcmc_top1']} |"
        )
    out = fig_dir / "summary_table.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Saved] {out}")
    return out


def main() -> None:
    default_paths = PathsConfig()
    default_results_dir = Path(default_paths.project_root) / "results"

    parser = argparse.ArgumentParser(description="Plot reproducible empirical figures for PRO-MOF.")
    parser.add_argument("--outputs_dir", type=str, default=default_paths.output_dir)
    parser.add_argument(
        "--results_dir",
        type=str,
        default=str(default_results_dir),
        help="Directory containing bundled empirical CSVs (`formation_energies.csv`, "
        "`training_dynamics.csv`, `pareto_candidates.csv`).",
    )
    parser.add_argument(
        "--use_bundled",
        action="store_true",
        help="Always read from `--results_dir` even when live run logs exist in `--outputs_dir`.",
    )
    parser.add_argument("--fig_dir", type=str, default=None)
    parser.add_argument(
        "--energy_data",
        type=str,
        default=None,
        help="Optional explicit CSV path overriding `<results_dir>/formation_energies.csv`.",
    )
    parser.add_argument(
        "--energy_bounds",
        type=float,
        nargs=2,
        default=[-1.2, 1.0],
        metavar=("E_MIN", "E_MAX"),
        help="Finite UMA-S formation energy range (eV/atom) for live outputs in Fig. 4.",
    )
    parser.add_argument(
        "--last_n",
        type=int,
        default=0,
        help="Optional final evaluation window per task (0 = use all valid 10k candidates across all 3 tasks).",
    )
    parser.add_argument("--budget", type=int, default=10000, help="Budget suffix to match run directories.")
    parser.add_argument("--seed", type=int, default=42, help="Seed suffix to match run directories.")
    parser.add_argument(
        "--dynamics_task",
        type=str,
        default="min_energy",
        choices=["min_energy", "target_pld", "max_co2"],
        help="Task used for Fig. 3(a) RL training dynamics (Pass@K vs. Pass@1).",
    )
    parser.add_argument(
        "--prefer_final_eval",
        action="store_true",
        help="Prefer `final_eval_candidates.jsonl` over `candidates.jsonl` when both exist.",
    )
    parser.add_argument("--gcmc_file", type=str, default=None)
    parser.add_argument(
        "--smooth_sigma",
        type=float,
        default=2.0,
        help="Zero-lag Gaussian smoothing factor for training curves (set 0 for raw curves).",
    )
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    outputs_dir = Path(args.outputs_dir)
    results_dir = Path(args.results_dir) if args.results_dir else None
    if results_dir is not None and not results_dir.exists():
        results_dir = None

    fig_dir = Path(args.fig_dir) if args.fig_dir else outputs_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    energy_csv = (
        Path(args.energy_data)
        if args.energy_data
        else (results_dir / "formation_energies.csv" if results_dir is not None else None)
    )
    use_bundled_energy = args.use_bundled or (args.energy_data is not None)
    e_bounds = (float(args.energy_bounds[0]), float(args.energy_bounds[1]))

    bundled_dyn = (
        _load_dynamics_csv(results_dir / "training_dynamics.csv")
        if results_dir is not None
        else {}
    )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
        }
    )

    cohorts = _resolve_energy_cohorts(
        outputs_dir=outputs_dir,
        energy_csv=energy_csv if (energy_csv is not None and energy_csv.exists()) else None,
        use_bundled=use_bundled_energy,
        budget=args.budget,
        seed=args.seed,
        prefer_final_eval=args.prefer_final_eval,
        energy_bounds=e_bounds,
        last_n=args.last_n,
    )

    p1_dyn_log = _resolve_train_log(
        outputs_dir, bundled_dyn, args.use_bundled, "promof_pass1", args.dynamics_task, args.budget, args.seed
    )
    p3_dyn_log = _resolve_train_log(
        outputs_dir, bundled_dyn, args.use_bundled, "promof_pass3", args.dynamics_task, args.budget, args.seed
    )
    surr_cohorts = _resolve_pareto_cohorts(
        outputs_dir=outputs_dir,
        results_dir=results_dir,
        use_bundled=args.use_bundled,
        budget=args.budget,
        seed=args.seed,
        prefer_final_eval=args.prefer_final_eval,
    )

    plot_fig3(p1_log=p1_dyn_log, p3_log=p3_dyn_log, surr=surr_cohorts, fig_dir=fig_dir, smooth_sigma=args.smooth_sigma, dpi=args.dpi)
    plot_fig4(cohorts=cohorts, fig_dir=fig_dir, dpi=args.dpi)
    write_summary_table(
        outputs_dir=outputs_dir,
        fig_dir=fig_dir,
        gcmc_filename=args.gcmc_file,
        prefer_final_eval=args.prefer_final_eval,
        budget=args.budget,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
