"""Evaluate MOFFlow-2 (S&F) or MOFFlow-2 (Release) ONCE and score across all 3 tasks.

Because Sample & Filter generates task-agnostic samples from the pretrained generator
and performs post-hoc screening with UMA + Zeo++ + CO2, computing ONE 10,000-sample
UMA/Zeo++/CO2 evaluation pool simultaneously yields exact results for all three tasks
without redundant GPU computation.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pro_mof.config import HGRPOConfig, PathsConfig
from pro_mof.env.builder import MOFSequenceBuilder
from pro_mof.env.co2_evaluator import CO2WorkingCapacityPredictor
from pro_mof.env.mof_metrics import (
    compute_tanimoto_diversity,
    load_train_sequence_set,
    normalize_seq_key,
)
from pro_mof.env.rewards import compute_task_rewards
from pro_mof.env.uma_evaluator import UMAEvaluator
from pro_mof.env.zeo_evaluator import ZeoEvaluator
from pro_mof.models.chem_policy import HighLevelChemPolicy
from pro_mof.models.geom_sde import MOFFlowSDESampler
from pro_mof.models.loader import load_pretrained_chem_model, load_pretrained_geom_model


def main():
    default_paths = PathsConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["sf", "release"])
    parser.add_argument("--budget", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--uma_batch_size", type=int, default=32)
    parser.add_argument("--eval_steps", type=int, default=20)
    parser.add_argument("--uma_relax_steps", type=int, default=12)
    parser.add_argument("--uma_task", type=str, default="odac")
    parser.add_argument("--stability_threshold", type=float, default=-0.165)
    parser.add_argument("--co2_stability_threshold", type=float, default=-0.30)
    parser.add_argument("--min_energy_threshold", type=float, default=-0.544)
    parser.add_argument("--co2_threshold", type=float, default=3.0)
    parser.add_argument("--target_cond_value", type=float, default=4.0)
    parser.add_argument("--max_saved_cifs", type=int, default=600)
    parser.add_argument(
        "--co2_predictor_path",
        type=str,
        default=str(Path(default_paths.output_dir) / "reference_assets" / "co2_predictor.pkl"),
    )
    parser.add_argument("--num_cpus", type=int, default=20)
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    base_cfg = HGRPOConfig(
        task="max_co2",
        seed=args.seed,
        total_uma_budget=args.budget,
        uma_relax_steps=args.uma_relax_steps,
        uma_task=args.uma_task,
        stability_energy_threshold=args.stability_threshold,
        co2_stability_threshold=args.co2_stability_threshold,
        min_energy_success_threshold=args.min_energy_threshold,
        co2_success_threshold=args.co2_threshold,
        use_conditional_seq=(args.mode == "release"),
        target_cond_value=args.target_cond_value,
        num_cpu_workers=args.num_cpus,
    )
    pred_sha256 = (
        hashlib.sha256(Path(args.co2_predictor_path).read_bytes()).hexdigest()
        if Path(args.co2_predictor_path).exists()
        else ""
    )

    conditional = args.mode == "release"
    geom_model, _, geom_cfg = load_pretrained_geom_model(base_cfg.paths, device=dev, load_ref=False)
    chem_module, _, tokenizer, _ = load_pretrained_chem_model(
        base_cfg.paths, device=dev, conditional=conditional, load_ref=False
    )
    geom_model.eval()
    chem_module.eval()

    chem_policy = HighLevelChemPolicy(chem_module, None, tokenizer)
    sampler = MOFFlowSDESampler(geom_cfg, noise_a=0.0)
    builder = MOFSequenceBuilder(
        base_cfg.paths.mofflow2_repo, base_cfg.paths.metal_lib_path, base_cfg.max_bbs, base_cfg.max_atoms
    )
    uma = UMAEvaluator(
        base_cfg.paths.uma_ckpt_path,
        base_cfg.paths.form_elem_refs_path,
        task_name=args.uma_task,
        device=str(dev),
        use_uma=True,
        batch_size=args.uma_batch_size,
    )
    zeo = ZeoEvaluator(base_cfg.paths.zeo_bin, num_workers=args.num_cpus, sa_samples=300)
    co2_pred = CO2WorkingCapacityPredictor(args.co2_predictor_path)
    train_seqs = load_train_sequence_set(base_cfg.paths.train_seqs_path)

    # Prepare 3 task output dirs
    tasks = ["max_co2", "target_pld", "min_energy"]
    task_cfgs = {}
    task_dirs = {}
    task_cands: Dict[str, List[dict]] = {t: [] for t in tasks}
    task_files = {}
    task_saved_cifs: Dict[str, int] = {t: 0 for t in tasks}
    for t in tasks:
        tc = copy.deepcopy(base_cfg)
        tc.task = t
        task_cfgs[t] = tc
        d = Path(base_cfg.paths.output_dir) / f"mofflow2_{args.mode}_{t}_b{args.budget}_s{args.seed}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "cifs").mkdir(exist_ok=True)
        with open(d / "config.json", "w") as cf:
            json.dump(tc.__dict__, cf, indent=2, default=str)
        task_dirs[t] = d
        task_files[t] = open(d / "candidates.jsonl", "w")
    task_best_val: Dict[str, float] = {"max_co2": -1e9, "target_pld": 1e9, "min_energy": 1e9}

    evals_used = 0
    time_sampling = 0.0
    time_uma = 0.0
    time_zeo = 0.0

    print(f"[Shared MOFFlow-2 ({args.mode})] budget={args.budget}, bs={args.batch_size}, relax={args.uma_relax_steps}", flush=True)

    try:
        while evals_used < args.budget:
            rem = args.budget - evals_used
            cur_bs = min(args.batch_size, rem)

            t0 = time.perf_counter()
            cond_vals = (
                torch.full((cur_bs, 1), base_cfg.target_cond_value, dtype=torch.float32, device=dev)
                + 0.3 * torch.randn(cur_bs, 1, device=dev)
                if conditional
                else None
            )
            rollout = chem_policy.sample(
                batch_size=cur_bs,
                device=dev,
                max_len=base_cfg.seq_max_len,
                temperature=base_cfg.seq_temperature,
                cond_values=cond_vals,
            )
            valid_data, valid_seqs = [], []
            for j, seq in enumerate(rollout.sequences):
                md = builder.sequence_to_mof_data(seq, data_idx=j)
                if md is not None:
                    valid_data.append(md)
                    valid_seqs.append(seq)
            if not valid_data:
                time_sampling += time.perf_counter() - t0
                continue

            batch = builder.collate(valid_data).to(dev)
            coords, lattices, _ = sampler.sample(
                batch=batch,
                model=geom_model,
                num_timesteps=args.eval_steps,
                stochastic=False,
                min_t=base_cfg.min_t,
                record_trajectory=False,
                use_bf16=base_cfg.use_bf16,
            )
            structs = builder.tensors_to_structures(coords, batch.atom_types, lattices, batch.num_atoms)
            del batch, coords, lattices
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            time_sampling += time.perf_counter() - t0

            t1 = time.perf_counter()
            uma_res = uma.evaluate_batch(structs, relax_steps=args.uma_relax_steps, fmax=base_cfg.uma_fmax)
            time_uma += time.perf_counter() - t1
            evals_used += len(structs)

            t2 = time.perf_counter()
            rel_structs = [u.relaxed_structure if u.valid else None for u in uma_res]
            zeo_res = zeo.evaluate_batch(rel_structs, compute_full=True)
            co2_vals = co2_pred.predict_batch(rel_structs, zeo_res, valid_seqs)
            time_zeo += time.perf_counter() - t2

            for t in tasks:
                r_outs = compute_task_rewards(task_cfgs[t], uma_res, zeo_res, co2_vals, anneal_weight=1.0)
                for seq, u, z, o in zip(valid_seqs, uma_res, zeo_res, r_outs):
                    cid = len(task_cands[t])
                    rec = {
                        "id": cid,
                        "eval_idx": cid + 1,
                        "seq": normalize_seq_key(seq),
                        "is_novel": normalize_seq_key(seq) not in train_seqs,
                        "uma_valid": bool(u.valid),
                        "formation_energy": float(o.formation_energy),
                        "energy_per_atom": float(u.energy_per_atom_ev),
                        "max_force": float(u.max_force),
                        "min_dist": float(u.min_dist),
                        "pld": float(z.pld) if z.valid else 0.0,
                        "lcd": float(z.lcd) if z.valid else 0.0,
                        "gravimetric_sa": float(z.gravimetric_sa) if z.valid else 0.0,
                        "void_fraction": float(z.void_fraction) if z.valid else 0.0,
                        "density": float(z.density) if z.valid else 0.0,
                        "topology_sig": z.topology_sig if z.valid else "",
                        "property_value": float(o.property_value),
                        "reward": float(o.total_reward),
                        "is_stable": bool(o.is_stable),
                        "is_on_target": bool(o.is_on_target),
                        "is_success": bool(o.is_success),
                    }
                    is_new_best = False
                    if o.is_success:
                        if t == "max_co2" and o.property_value > task_best_val[t]:
                            task_best_val[t] = o.property_value
                            is_new_best = True
                        elif t == "min_energy" and o.formation_energy < task_best_val[t]:
                            task_best_val[t] = o.formation_energy
                            is_new_best = True
                        elif t == "target_pld" and abs(o.property_value - base_cfg.target_pld) < task_best_val[t]:
                            task_best_val[t] = abs(o.property_value - base_cfg.target_pld)
                            is_new_best = True
                    if o.is_success and u.relaxed_structure is not None and (task_saved_cifs[t] < args.max_saved_cifs or is_new_best):
                        p = task_dirs[t] / "cifs" / f"mof_{cid:06d}.cif"
                        builder.write_cif(u.relaxed_structure, p)
                        rec["cif_path"] = str(p)
                        task_saved_cifs[t] += 1
                    task_cands[t].append(rec)
                    task_files[t].write(json.dumps(rec) + "\n")

            if evals_used % 512 < len(valid_seqs) or evals_used >= args.budget:
                msg = " | ".join(
                    f"{t}:{100.0 * sum(1 for c in task_cands[t] if c['is_success']) / max(len(task_cands[t]), 1):.2f}%"
                    for t in tasks
                )
                print(
                    f"[MOFFlow-2-{args.mode} {evals_used:5d}/{args.budget}] {msg} | "
                    f"t_uma={time_uma:.0f}s t_samp={time_sampling:.0f}s t_zeo={time_zeo:.0f}s",
                    flush=True,
                )
    finally:
        for f in task_files.values():
            f.close()

    for t in tasks:
        cands = task_cands[t]
        succs = [c for c in cands if c["is_success"]]
        stables = [c for c in cands if c["is_stable"]]
        if t == "max_co2":
            top1 = max((c["property_value"] for c in succs), default=0.0)
        elif t == "target_pld":
            top1 = (
                min(succs, key=lambda c: abs(c["property_value"] - base_cfg.target_pld))["property_value"]
                if succs
                else 0.0
            )
        else:
            top1 = min((c["formation_energy"] for c in succs), default=0.0)

        summary = {
            "method": f"MOFFlow-2 ({args.mode})",
            "task": t,
            "seed": args.seed,
            "total_evaluated": len(cands),
            "num_stable": len(stables),
            "stable_rate_pct": 100.0 * len(stables) / max(len(cands), 1),
            "num_success": len(succs),
            "success_rate_pct": 100.0 * len(succs) / max(len(cands), 1),
            "top1_property": float(top1),
            "diversity_success": compute_tanimoto_diversity([c["seq"] for c in succs]),
            "diversity_stable_top1000": compute_tanimoto_diversity([c["seq"] for c in stables[:1000]]),
            "unique_bb_combinations_stable": len({c["seq"] for c in stables}),
            "co2_predictor_sha256": pred_sha256,
            "target_cond_value": float(base_cfg.target_cond_value) if conditional else None,
            "time_sampling_s": time_sampling,
            "time_uma_s": time_uma,
            "time_zeo_s": time_zeo,
            "total_wall_s": time_sampling + time_uma + time_zeo,
        }
        with open(task_dirs[t] / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print(f"=== SUMMARY {t} ===\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
