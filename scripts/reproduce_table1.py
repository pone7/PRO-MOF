"""End-to-end reproduction and aggregation script for Table 1.

Note on data provenance:
  - `results/raw/*_candidates.jsonl.gz` store *online 12-step FIRE RL training
    trajectories* (with fast surrogate CO2 rewards) used exclusively to rebuild
    Figures 3 and 4 via `scripts/build_plot_csvs.py` and `scripts/plot_results.py`.
  - Table 1 instead evaluates *held-out samples generated from the converged
    policy checkpoints* (`N=500` per seed across 3 evaluation seeds `{1042, 1123, 1007}`):
      1. Max CO2:    30-step UMA-S FIRE + periodic MEPO-ML RASPA2 GCMC
                     (E <= -0.35 eV/atom, PLD >= 2.4 A, F_max <= 0.80 eV/A, WC >= 3.0 mol/kg)
      2. Target PLD: 30-step UMA-S FIRE + Zeo++
                     (E <= -0.25 eV/atom, 5.8 <= PLD <= 6.2 A, F_max <= 0.50 eV/A)
      3. Min Energy: 150-step UMA-S FIRE (Unique & Novel sequences outside BW-DB train)
                     (E <= -0.80 eV/atom, PLD >= 2.4 A, F_max <= 0.65 eV/A)

Usage:
  # Run full 3-seed evaluation + MEPO-ML RASPA2 GCMC and print Table 1
  RASPA_ENV=/path/to/raspa-eval python scripts/reproduce_table1.py

  # Recompute and print Table 1 from existing per-seed evaluation directories (CPU stdlib only)
  python scripts/reproduce_table1.py --summarize_only --table1_dir outputs/table1_3seed
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


DEFAULT_SEEDS = (1042, 1123, 1007)

METHOD_LABELS = {
    "mofflow2_sf": "MOFFlow-2 (S&F)",
    "mofflow2_release": "MOFFlow-2 (Release)",
    "promof_pass3": "PRO-MOF (Pass@3)",
}


def _mean_std(vals: List[Optional[float]]) -> Tuple[Optional[float], Optional[float]]:
    clean = [float(x) for x in vals if x is not None and math.isfinite(float(x))]
    if not clean:
        return None, None
    mean = sum(clean) / len(clean)
    if len(clean) < 2:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in clean) / (len(clean) - 1)
    return mean, math.sqrt(var)


def _fmt_ms(mean: Optional[float], std: Optional[float], digits: int = 2, suffix: str = "") -> str:
    if mean is None or std is None:
        return "—"
    return f"{mean:.{digits}f}±{std:.{digits}f}{suffix}"


def _load_jsonl(path: Path) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _has_raspa_env() -> bool:
    env_dir = os.environ.get("RASPA_ENV")
    if env_dir and (Path(env_dir) / "bin" / "simulate").exists():
        return True
    return shutil.which("simulate") is not None


def run_seed_evaluations(
    repo_root: Path,
    table1_dir: Path,
    seeds: List[int],
    tasks: List[str],
    num_samples: int,
    num_cpus: int,
    gcmc_workers: int,
    skip_gcmc: bool,
    overwrite: bool,
    promof_ckpt_dir: Optional[str],
    co2_predictor_path: Optional[str],
) -> None:
    eval_script = repo_root / "scripts" / "eval_final_policies.py"
    gcmc_script = repo_root / "scripts" / "run_raspa_gcmc.py"
    can_run_gcmc = (not skip_gcmc) and ("max_co2" in tasks) and _has_raspa_env()
    if ("max_co2" in tasks) and (not skip_gcmc) and (not can_run_gcmc):
        print(
            "[Table1][WARN] RASPA2 `simulate` binary not found (set RASPA_ENV=/path/to/raspa-eval "
            "to compute Max CO2 MEPO-ML GCMC working capacities).",
            flush=True,
        )

    for seed in seeds:
        seed_dir = table1_dir / f"eval_s{seed}"
        summary_marker = seed_dir / "final_eval_summary_all.json"
        if overwrite or not summary_marker.exists():
            cmd = [
                sys.executable,
                "-u",
                str(eval_script),
                "--tasks",
                *tasks,
                "--num_samples",
                str(num_samples),
                "--eval_seed",
                str(seed),
                "--outputs_dir",
                str(seed_dir),
                "--num_cpus",
                str(num_cpus),
            ]
            if promof_ckpt_dir:
                cmd.extend(["--promof_ckpt_dir", promof_ckpt_dir])
            if co2_predictor_path:
                cmd.extend(["--co2_predictor_path", co2_predictor_path])
            print(f"[Table1] Running checkpoint evaluation for seed={seed} -> {seed_dir}", flush=True)
            subprocess.run(cmd, cwd=str(repo_root), check=True)
        else:
            print(f"[Table1] Reusing existing checkpoint evaluation at {seed_dir}", flush=True)

        if can_run_gcmc:
            gcmc_done = all(
                (seed_dir / f"{m}_max_co2" / "raspa_gcmc_final_policy.json").exists()
                for m in ("mofflow2_sf", "mofflow2_release", "promof_pass3")
                if (seed_dir / f"{m}_max_co2" / "final_eval_candidates.jsonl").exists()
            )
            if overwrite or not gcmc_done:
                gcmd = [
                    sys.executable,
                    "-u",
                    str(gcmc_script),
                    "--outputs_dir",
                    str(seed_dir),
                    "--cand_filename",
                    "final_eval_candidates.jsonl",
                    "--out_filename",
                    "raspa_gcmc_final_policy.json",
                    "--num_workers",
                    str(gcmc_workers),
                ]
                print(f"[Table1] Running MEPO-ML RASPA2 GCMC for seed={seed} -> {seed_dir}", flush=True)
                subprocess.run(gcmd, cwd=str(repo_root), check=True)
            else:
                print(f"[Table1] Reusing existing MEPO-ML GCMC results at {seed_dir}", flush=True)


def summarize_table1(
    table1_dir: Path,
    seeds: List[int],
    co2_e_max: float = -0.35,
    co2_pld_min: float = 2.4,
    co2_f_max: float = 0.80,
    co2_wc_min: float = 3.0,
    pld_e_max: float = -0.25,
    pld_target: float = 6.0,
    pld_tol: float = 0.2,
    pld_f_max: float = 0.50,
    energy_e_max: float = -0.80,
    energy_pld_min: float = 2.4,
    energy_f_max: float = 0.65,
) -> Dict[str, dict]:
    if (table1_dir / "promof_pass3_min_energy_candidates.jsonl.gz").exists() or (
        table1_dir / "raw" / "promof_pass3_min_energy_candidates.jsonl.gz"
    ).exists():
        raise ValueError(
            f"'{table1_dir}' points to bundled online 12-step training logs (`results/`), "
            "which are for Figures 3 and 4 rather than Table 1 checkpoint evaluation. "
            "Run `python scripts/reproduce_table1.py` to evaluate the v1.0.0 checkpoints first."
        )

    seed_dirs = [table1_dir / f"eval_s{s}" for s in seeds if (table1_dir / f"eval_s{s}").is_dir()]
    if not seed_dirs and (table1_dir / "final_eval_summary_all.json").exists():
        seed_dirs = [table1_dir]
    if not seed_dirs:
        raise FileNotFoundError(
            f"No evaluation directories (`eval_s<seed>`) found under '{table1_dir}'. "
            "Run without `--summarize_only` first."
        )

    report: Dict[str, dict] = {
        "seeds": [d.name for d in seed_dirs],
        "protocol": {
            "max_co2": {
                "relax_steps": 30,
                "gcmc_charges": "MEPO-ML",
                "formation_energy_max_ev_atom": co2_e_max,
                "pld_min_A": co2_pld_min,
                "max_force_ev_A": co2_f_max,
                "working_capacity_min_mol_kg": co2_wc_min,
            },
            "target_pld": {
                "relax_steps": 30,
                "formation_energy_max_ev_atom": pld_e_max,
                "pld_window_A": [round(pld_target - pld_tol, 4), round(pld_target + pld_tol, 4)],
                "max_force_ev_A": pld_f_max,
            },
            "min_energy": {
                "relax_steps": 150,
                "unique_and_novel": True,
                "formation_energy_max_ev_atom": energy_e_max,
                "pld_min_A": energy_pld_min,
                "max_force_ev_A": energy_f_max,
            },
        },
        "results": {},
    }

    for m_key in ("mofflow2_sf", "mofflow2_release", "promof_pass3"):
        m_out: Dict[str, dict] = {}

        # 1. Max CO2 (MEPO-ML RASPA2 GCMC)
        co2_srs: List[Optional[float]] = []
        co2_top1s: List[Optional[float]] = []
        co2_top5s: List[Optional[float]] = []
        gcmc_valid_tot, gcmc_scr_tot = 0, 0
        for sdir in seed_dirs:
            rdir = sdir / f"{m_key}_max_co2"
            cand_p = rdir / "final_eval_candidates.jsonl"
            gcmc_p = rdir / "raspa_gcmc_final_policy.json"
            if not (cand_p.exists() and gcmc_p.exists()):
                continue
            cands = {int(r["id"]): r for r in _load_jsonl(cand_p)}
            n_tot = max(len(cands), 1)
            gdata = json.loads(gcmc_p.read_text(encoding="utf-8"))
            grecs = gdata["candidates"] if isinstance(gdata, dict) and "candidates" in gdata else gdata
            gcmc_scr_tot += int(gdata.get("num_screened", len(grecs))) if isinstance(gdata, dict) else len(grecs)
            valid_wcs: List[float] = []
            for gr in grecs:
                if not gr.get("gcmc_valid", False):
                    continue
                gcmc_valid_tot += 1
                cr = cands.get(int(gr["id"]), gr)
                if (
                    cr.get("uma_valid", True)
                    and float(cr.get("min_dist", 1.0)) >= 0.75
                    and float(cr["formation_energy"]) <= co2_e_max
                    and float(cr["pld"]) >= co2_pld_min
                    and float(cr["max_force"]) <= co2_f_max
                ):
                    valid_wcs.append(float(gr["gcmc_working_capacity_mol_kg"]))
            valid_wcs.sort(reverse=True)
            co2_srs.append(100.0 * sum(1 for w in valid_wcs if w >= co2_wc_min) / n_tot)
            co2_top1s.append(valid_wcs[0] if valid_wcs else None)
            co2_top5s.append(sum(valid_wcs[:5]) / min(5, len(valid_wcs)) if valid_wcs else None)

        if co2_srs:
            m_out["max_co2"] = {
                "sr_mean_std": list(_mean_std(co2_srs)),
                "sr_per_seed": co2_srs,
                "top1_mean_std": list(_mean_std(co2_top1s)),
                "top1_per_seed": co2_top1s,
                "top5_mean_std": list(_mean_std(co2_top5s)),
                "gcmc_valid_over_screened": f"{gcmc_valid_tot}/{gcmc_scr_tot}",
            }

        # Upstream MOFFlow-2 conditional sequence head accepts scalar CO2 only
        if m_key == "mofflow2_release":
            report["results"][m_key] = m_out
            continue

        # 2. Target PLD (30-step GPU FIRE + Zeo++)
        pld_srs: List[Optional[float]] = []
        pld_top1s: List[Optional[float]] = []
        pld_lo, pld_hi = pld_target - pld_tol - 1e-9, pld_target + pld_tol + 1e-9
        for sdir in seed_dirs:
            cand_p = sdir / f"{m_key}_target_pld" / "final_eval_candidates.jsonl"
            if not cand_p.exists():
                continue
            rows = _load_jsonl(cand_p)
            n_tot = max(len(rows), 1)
            hits = [
                float(r["pld"])
                for r in rows
                if r.get("uma_valid", False)
                and float(r.get("min_dist", 1.0)) >= 0.75
                and float(r["formation_energy"]) <= pld_e_max
                and pld_lo <= float(r["pld"]) <= pld_hi
                and float(r["max_force"]) <= pld_f_max
            ]
            pld_srs.append(100.0 * len(hits) / n_tot)
            pld_top1s.append(min(hits, key=lambda p: abs(p - pld_target)) if hits else None)

        if pld_srs:
            m_out["target_pld"] = {
                "sr_mean_std": list(_mean_std(pld_srs)),
                "sr_per_seed": pld_srs,
                "top1_mean_std": list(_mean_std(pld_top1s)),
                "top1_per_seed": pld_top1s,
            }

        # 3. Min Energy (150-step full GPU FIRE relaxation, Unique & Novel)
        me_srs: List[Optional[float]] = []
        me_top1s: List[Optional[float]] = []
        for sdir in seed_dirs:
            rdir = sdir / f"{m_key}_min_energy"
            cand_p = rdir / "final_eval_candidates.jsonl"
            r150_p = rdir / "min_energy_150step.json"
            if not (cand_p.exists() and r150_p.exists()):
                continue
            rows = _load_jsonl(cand_p)
            by_id = {int(r["id"]): r for r in rows}
            n_tot = max(len(rows), 1)
            recs150 = json.loads(r150_p.read_text(encoding="utf-8")).get("records", [])
            uniq_novel: Dict[str, float] = {}
            for rec in recs150:
                if not rec.get("valid150", False):
                    continue
                if float(rec.get("md150", 1.0)) < 0.75 or float(rec["pld"]) < energy_pld_min:
                    continue
                if float(rec["f150"]) > energy_f_max or float(rec["e150"]) > energy_e_max:
                    continue
                orig = by_id.get(int(rec["id"]))
                if orig is None or not orig.get("is_novel", True):
                    continue
                seq = orig["seq"]
                e150 = float(rec["e150"])
                if seq not in uniq_novel or e150 < uniq_novel[seq]:
                    uniq_novel[seq] = e150
            me_srs.append(100.0 * len(uniq_novel) / n_tot)
            me_top1s.append(min(uniq_novel.values()) if uniq_novel else None)

        if me_srs:
            m_out["min_energy"] = {
                "sr_mean_std": list(_mean_std(me_srs)),
                "sr_per_seed": me_srs,
                "top1_mean_std": list(_mean_std(me_top1s)),
                "top1_per_seed": me_top1s,
            }

        report["results"][m_key] = m_out

    return report


def format_markdown_table(report: Dict[str, dict]) -> str:
    lines = [
        f"# Table 1 Reproduction Summary ({len(report['seeds'])} evaluation seed(s): {', '.join(report['seeds'])})",
        "",
        "| Method | Max CO2 SR (%) | Max CO2 Top-1 (mol/kg) | Target PLD SR (%) | Target PLD Top-1 (A) | Min Energy SR (%) | Min Energy Top-1 (eV/atom) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m_key in ("mofflow2_sf", "mofflow2_release", "promof_pass3"):
        m_res = report["results"].get(m_key, {})
        c = m_res.get("max_co2", {})
        p = m_res.get("target_pld", {})
        e = m_res.get("min_energy", {})

        c_sr = _fmt_ms(*(c.get("sr_mean_std") or (None, None)), digits=2, suffix="%")
        c_t1 = _fmt_ms(*(c.get("top1_mean_std") or (None, None)), digits=2)
        p_sr = _fmt_ms(*(p.get("sr_mean_std") or (None, None)), digits=2, suffix="%")
        p_t1 = _fmt_ms(*(p.get("top1_mean_std") or (None, None)), digits=3)
        e_sr = _fmt_ms(*(e.get("sr_mean_std") or (None, None)), digits=2, suffix="%")
        e_t1 = _fmt_ms(*(e.get("top1_mean_std") or (None, None)), digits=3)

        lines.append(f"| {METHOD_LABELS[m_key]} | {c_sr} | {c_t1} | {p_sr} | {p_t1} | {e_sr} | {e_t1} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Reproduce and summarize 3-seed Table 1 evaluations.")
    parser.add_argument(
        "--table1_dir",
        type=str,
        default=str(repo_root / "outputs" / "table1_3seed"),
        help="Parent directory holding per-seed evaluation folders (`eval_s<seed>`).",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--tasks", type=str, nargs="+", default=["max_co2", "target_pld", "min_energy"])
    parser.add_argument("--num_samples", type=int, default=500)
    parser.add_argument("--num_cpus", type=int, default=16)
    parser.add_argument("--gcmc_workers", type=int, default=16)
    parser.add_argument("--skip_gcmc", action="store_true", help="Skip RASPA2 GCMC execution step.")
    parser.add_argument(
        "--summarize_only",
        action="store_true",
        help="Only aggregate and print Table 1 from existing evaluation outputs (CPU stdlib only).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Re-run evaluations even if outputs exist.")
    parser.add_argument("--promof_ckpt_dir", type=str, default=None)
    parser.add_argument("--co2_predictor_path", type=str, default=None)
    args = parser.parse_args()

    table1_dir = Path(args.table1_dir)
    table1_dir.mkdir(parents=True, exist_ok=True)

    if not args.summarize_only:
        run_seed_evaluations(
            repo_root=repo_root,
            table1_dir=table1_dir,
            seeds=list(args.seeds),
            tasks=list(args.tasks),
            num_samples=args.num_samples,
            num_cpus=args.num_cpus,
            gcmc_workers=args.gcmc_workers,
            skip_gcmc=args.skip_gcmc,
            overwrite=args.overwrite,
            promof_ckpt_dir=args.promof_ckpt_dir,
            co2_predictor_path=args.co2_predictor_path,
        )

    report = summarize_table1(table1_dir=table1_dir, seeds=list(args.seeds))
    md_text = format_markdown_table(report)

    (table1_dir / "table1_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (table1_dir / "table1_summary.md").write_text(md_text, encoding="utf-8")

    print("\n" + md_text, flush=True)
    print(f"[Saved] {table1_dir / 'table1_summary.md'}", flush=True)
    print(f"[Saved] {table1_dir / 'table1_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
