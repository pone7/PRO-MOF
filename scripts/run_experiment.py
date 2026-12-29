"""Unified CLI runner for all PRO-MOF experiments, ablations, and baselines."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pro_mof.baselines.ga_uma import run_ga_uma_baseline
from pro_mof.baselines.mofflow2_sf import run_mofflow2_baseline
from pro_mof.config import HGRPOConfig, PathsConfig
from pro_mof.env.co2_evaluator import CO2WorkingCapacityPredictor
from pro_mof.rl.hgrpo_trainer import PROMOFTrainer


def main():
    default_paths = PathsConfig()
    parser = argparse.ArgumentParser(description="Run PRO-MOF or baseline experiments.")
    parser.add_argument(
        "--method",
        type=str,
        required=True,
        choices=["promof_pass3", "promof_pass1", "promof_no_uma", "promof_no_anneal", "promof_no_rl", "mofflow2_sf", "mofflow2_release", "ga_uma"],
    )
    parser.add_argument("--task", type=str, required=True, choices=["max_co2", "target_pld", "min_energy"])
    parser.add_argument("--budget", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--group_size", type=int, default=16)
    parser.add_argument("--chem_batch_size", type=int, default=8)
    parser.add_argument("--uma_relax_steps", type=int, default=12)
    parser.add_argument("--uma_task", type=str, default="odac")
    parser.add_argument("--warmup_iters", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--chem_lr", type=float, default=None)
    parser.add_argument("--kl_beta", type=float, default=0.04)
    parser.add_argument("--sde_noise_a", type=float, default=0.5)
    parser.add_argument("--pass_k_binary_weight", type=float, default=0.0)
    parser.add_argument("--use_conditional_seq", type=str, default="auto", choices=["auto", "true", "false"])
    parser.add_argument("--target_cond_value", type=float, default=4.0)
    parser.add_argument("--stability_threshold", type=float, default=-0.165)
    parser.add_argument("--co2_stability_threshold", type=float, default=-0.30)
    parser.add_argument("--min_energy_threshold", type=float, default=-0.65)
    parser.add_argument("--co2_threshold", type=float, default=3.5)
    parser.add_argument(
        "--co2_predictor_path",
        type=str,
        default=str(Path(default_paths.output_dir) / "reference_assets" / "co2_predictor.pkl"),
    )
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--num_cpus", type=int, default=20)
    args = parser.parse_args()

    if args.use_conditional_seq == "auto":
        use_cond = args.task == "max_co2"
    else:
        use_cond = args.use_conditional_seq == "true"

    # Symmetric task-calibrated defaults matching scripts/run_experiments.sh when not overridden on CLI
    default_warmup = 2500 if args.task == "max_co2" else 2000
    default_lr = 1e-5 if args.task == "max_co2" else 5e-6
    default_chem_lr = 5e-5 if args.task == "max_co2" else 1e-4

    cfg = HGRPOConfig(
        task=args.task,
        seed=args.seed,
        total_uma_budget=args.budget,
        group_size=args.group_size,
        chem_batch_size=args.chem_batch_size,
        uma_relax_steps=args.uma_relax_steps,
        uma_task=args.uma_task,
        warmup_iters=default_warmup if args.warmup_iters is None else args.warmup_iters,
        lr=default_lr if args.lr is None else args.lr,
        chem_lr=default_chem_lr if args.chem_lr is None else args.chem_lr,
        kl_beta=args.kl_beta,
        chem_kl_beta=args.kl_beta,
        sde_noise_a=args.sde_noise_a,
        pass_k_binary_weight=args.pass_k_binary_weight,
        stability_energy_threshold=args.stability_threshold,
        co2_stability_threshold=args.co2_stability_threshold,
        min_energy_success_threshold=args.min_energy_threshold,
        co2_success_threshold=args.co2_threshold,
        use_conditional_seq=use_cond,
        target_cond_value=args.target_cond_value,
        num_cpu_workers=args.num_cpus,
        run_name=args.run_name,
    )

    co2_pred = None
    if args.task == "max_co2":
        if not Path(args.co2_predictor_path).exists():
            raise FileNotFoundError(
                f"CO2 predictor not found at '{args.co2_predictor_path}'. "
                "Download promof_co2_predictor.tar.gz or run scripts/train_co2_surrogate.py first."
            )
        co2_pred = CO2WorkingCapacityPredictor(args.co2_predictor_path)
        print(f"[CLI] Loaded CO2 predictor ({co2_pred.metrics})", flush=True)

    if args.method == "mofflow2_sf":
        summary = run_mofflow2_baseline(cfg, mode="sf", co2_predictor=co2_pred)
    elif args.method == "mofflow2_release":
        summary = run_mofflow2_baseline(cfg, mode="release", co2_predictor=co2_pred)
    elif args.method == "ga_uma":
        summary = run_ga_uma_baseline(cfg, co2_predictor=co2_pred)
    else:
        if args.method == "promof_pass3":
            cfg.pass_k = 3
            cfg.use_uma = True
        elif args.method == "promof_pass1":
            cfg.pass_k = 1
            cfg.use_uma = True
        elif args.method == "promof_no_uma":
            cfg.pass_k = 3
            cfg.use_uma = False
        elif args.method == "promof_no_anneal":
            cfg.pass_k = 3
            cfg.use_uma = True
            cfg.warmup_iters = 1
        elif args.method == "promof_no_rl":
            cfg.pass_k = 3
            cfg.use_uma = True
            cfg.warmup_iters = 10**9

        trainer = PROMOFTrainer(cfg, co2_predictor=co2_pred)
        summary = trainer.train()

    print("=== FINAL SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
