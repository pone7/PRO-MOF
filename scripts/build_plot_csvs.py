"""Rebuild the plotting CSVs in `results/` from raw experiment logs in `results/raw/`.

This script uses only the Python standard library so anyone can audit and
reproduce `formation_energies.csv`, `training_dynamics.csv`, and
`pareto_candidates.csv` directly from the sanitized 10k-budget raw per-sample
records without needing GPUs or extra dependencies:

    python scripts/build_plot_csvs.py
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import statistics
from pathlib import Path
from typing import Iterable, List, Tuple


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def _resolve_file(raw_dir: Path, stem_name: str) -> Path:
    for candidate in (raw_dir / f"{stem_name}.gz", raw_dir / stem_name):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Missing raw file {stem_name}[.gz] in {raw_dir}")


def _load_json(path: Path) -> List[dict]:
    with _open_text(path) as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON list in {path}")
    return data


def _load_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    with _open_text(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _valid_energies(rows: Iterable[dict], e_bounds: Tuple[float, float]) -> List[float]:
    lo, hi = e_bounds
    vals: List[float] = []
    for r in rows:
        if not r.get("uma_valid", True) or r.get("formation_energy") is None:
            continue
        e = float(r["formation_energy"])
        if math.isfinite(e) and lo <= e <= hi:
            vals.append(e)
    return vals


def build_formation_energies(
    raw_dir: Path,
    out_path: Path,
    energy_bounds: Tuple[float, float],
    last_n: int,
) -> None:
    ref_rows = _load_json(_resolve_file(raw_dir, "real_mofs_uma_reference.json"))
    sf_rows = _load_jsonl(_resolve_file(raw_dir, "mofflow2_sf_max_co2_candidates.jsonl"))

    pro_rows: List[dict] = []
    for task in ("max_co2", "target_pld", "min_energy"):
        rows = _load_jsonl(_resolve_file(raw_dir, f"promof_pass3_{task}_candidates.jsonl"))
        if last_n > 0 and len(rows) > last_n:
            rows = rows[-last_n:]
        pro_rows.extend(rows)

    cohorts = [
        ("real_mofs", _valid_energies(ref_rows, energy_bounds)),
        ("mofflow2", _valid_energies(sf_rows, energy_bounds)),
        ("promof_optimized", _valid_energies(pro_rows, energy_bounds)),
    ]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "formation_energy_ev_atom"])
        for group, vals in cohorts:
            for e in vals:
                writer.writerow([group, f"{e:.6f}"])

    print(f"[Saved] {out_path}")
    for group, vals in cohorts:
        mu = statistics.mean(vals)
        sd = statistics.stdev(vals)
        print(f"  {group:18s}: n={len(vals):4d}, mean={mu:+.4f}, std={sd:.4f} eV/atom")


def build_training_dynamics(raw_dir: Path, out_path: Path) -> None:
    runs = [
        ("promof_pass1", "min_energy", "promof_pass1_min_energy_train_log.jsonl"),
        ("promof_pass3", "min_energy", "promof_pass3_min_energy_train_log.jsonl"),
    ]
    counts = []
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["method", "task", "iter", "evals_used", "mean_reward", "diversity"]
        )
        for method, task, fname in runs:
            rows = _load_jsonl(_resolve_file(raw_dir, fname))
            kept = 0
            for r in rows:
                writer.writerow(
                    [
                        method,
                        task,
                        int(r["iter"]),
                        int(r["evals_used"]),
                        f"{float(r['mean_reward']):.6f}",
                        f"{float(r['diversity']):.6f}",
                    ]
                )
                kept += 1
            counts.append((method, task, kept, len(rows)))

    print(f"[Saved] {out_path}")
    for method, task, kept, total in counts:
        print(f"  {method:14s} {task:10s}: {kept}/{total} valid iterations")


def build_pareto_candidates(raw_dir: Path, out_path: Path) -> None:
    sources = [
        ("mofflow2_sf", "mofflow2_sf_max_co2_candidates.jsonl"),
        ("promof_pass3", "promof_pass3_max_co2_candidates.jsonl"),
    ]
    counts = []
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "eval_idx", "formation_energy_ev_atom", "co2_working_capacity_mmol_g"])
        for method, fname in sources:
            rows = _load_jsonl(_resolve_file(raw_dir, fname))
            kept = 0
            for idx, r in enumerate(rows, start=1):
                if not r.get("uma_valid", True):
                    continue
                fe = r.get("formation_energy")
                co2 = r.get("property_value")
                if fe is None or co2 is None:
                    continue
                fe_f, co2_f = float(fe), float(co2)
                if not (math.isfinite(fe_f) and math.isfinite(co2_f) and co2_f > 0.0):
                    continue
                eval_idx = int(r.get("eval_idx", idx))
                writer.writerow([method, eval_idx, f"{fe_f:.6f}", f"{co2_f:.6f}"])
                kept += 1
            counts.append((method, kept, len(rows)))

    print(f"[Saved] {out_path}")
    for method, kept, total in counts:
        print(f"  {method:14s}: {kept}/{total} valid candidates")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Rebuild PRO-MOF plotting CSVs from sanitized 10k raw logs in results/raw/."
    )
    parser.add_argument("--raw_dir", type=str, default=str(repo_root / "results" / "raw"))
    parser.add_argument("--out_dir", type=str, default=str(repo_root / "results"))
    parser.add_argument(
        "--energy_bounds",
        type=float,
        nargs=2,
        default=[-1.2, 1.0],
        metavar=("E_MIN", "E_MAX"),
        help="Uniform physical UMA-S formation energy range (eV/atom) for formation_energies.csv.",
    )
    parser.add_argument(
        "--last_n",
        type=int,
        default=0,
        help="Optional final evaluation window per task (0 = use all valid 10k candidates across all 3 tasks).",
    )
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    e_bounds = (float(args.energy_bounds[0]), float(args.energy_bounds[1]))

    build_formation_energies(raw_dir, out_dir / "formation_energies.csv", e_bounds, args.last_n)
    build_training_dynamics(raw_dir, out_dir / "training_dynamics.csv")
    build_pareto_candidates(raw_dir, out_dir / "pareto_candidates.csv")


if __name__ == "__main__":
    main()
