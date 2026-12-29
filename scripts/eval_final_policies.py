"""Unified final-policy evaluator across trained PRO-MOF checkpoints and MOFFlow-2 baselines."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from pymatgen.core import Structure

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


def evaluate_policy(
    label: str,
    out_dir: Union[Path, Dict[str, Path]],
    tasks: List[str],
    chem_module: torch.nn.Module,
    geom_model: torch.nn.Module,
    tokenizer,
    geom_cfg,
    base_cfg: HGRPOConfig,
    task_thresholds: Dict[str, Tuple[float, Optional[float]]],
    builder: MOFSequenceBuilder,
    uma: UMAEvaluator,
    zeo: ZeoEvaluator,
    co2_pred: Optional[CO2WorkingCapacityPredictor],
    train_seqs: set,
    pred_sha256: str,
    conditional: bool,
    target_cond_value: float,
    num_samples: int,
    batch_size: int,
    eval_steps: int,
    uma_relax_steps: int,
    eval_seed: int,
    device: torch.device,
) -> Dict[str, dict]:
    random.seed(eval_seed)
    torch.manual_seed(eval_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(eval_seed)
    np.random.seed(eval_seed)

    chem_module.eval()
    geom_model.eval()
    chem_policy = HighLevelChemPolicy(chem_module, None, tokenizer)
    sampler = MOFFlowSDESampler(geom_cfg, noise_a=0.0)

    # Prepare per-task output dirs (if single task, write directly into out_dir; if shared baseline, map by task)
    task_dirs: Dict[str, Path] = {}
    task_cfgs: Dict[str, HGRPOConfig] = {}
    task_cands: Dict[str, List[dict]] = {t: [] for t in tasks}
    task_files = {}
    for t in tasks:
        tc = copy.deepcopy(base_cfg)
        tc.task = t
        stab_e, max_f = task_thresholds[t]
        if t == "max_co2":
            tc.co2_stability_threshold = stab_e
        else:
            tc.stability_energy_threshold = stab_e
        tc.max_force_threshold = max_f
        task_cfgs[t] = tc
        td = out_dir[t] if isinstance(out_dir, dict) else Path(str(out_dir).replace("{task}", t))
        td.mkdir(parents=True, exist_ok=True)
        (td / "final_cifs").mkdir(exist_ok=True)
        task_dirs[t] = td
        task_files[t] = open(td / "final_eval_candidates.jsonl", "w")

    n_done = 0
    t0_all = time.perf_counter()
    print(
        f"[FinalEval] {label} | tasks={tasks} | N={num_samples} | cond={conditional} "
        f"(val={target_cond_value}) | ode_steps={eval_steps} | relax={uma_relax_steps}",
        flush=True,
    )

    try:
        while n_done < num_samples:
            cur_bs = min(batch_size, num_samples - n_done)
            cond_vals = (
                torch.full((cur_bs, 1), target_cond_value, dtype=torch.float32, device=device)
                + 0.3 * torch.randn(cur_bs, 1, device=device)
                if conditional
                else None
            )
            with torch.no_grad():
                rollout = chem_policy.sample(
                    batch_size=cur_bs,
                    device=device,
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
                continue

            batch = builder.collate(valid_data).to(device)
            with torch.no_grad():
                coords, lattices, _ = sampler.sample(
                    batch=batch,
                    model=geom_model,
                    num_timesteps=eval_steps,
                    stochastic=False,
                    min_t=base_cfg.min_t,
                    record_trajectory=False,
                    use_bf16=base_cfg.use_bf16,
                )
            structs = builder.tensors_to_structures(coords, batch.atom_types, lattices, batch.num_atoms)
            del batch, coords, lattices
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            uma_res = uma.evaluate_batch(structs, relax_steps=uma_relax_steps, fmax=base_cfg.uma_fmax)
            rel_structs = [u.relaxed_structure if u.valid else None for u in uma_res]
            need_full = "max_co2" in tasks
            zeo_res = zeo.evaluate_batch(rel_structs, compute_full=need_full)
            co2_vals = co2_pred.predict_batch(rel_structs, zeo_res, valid_seqs) if (need_full and co2_pred is not None) else None
            n_done += len(structs)

            for t in tasks:
                r_outs = compute_task_rewards(
                    task_cfgs[t], uma_res, zeo_res, co2_vals if t == "max_co2" else None, anneal_weight=1.0
                )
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
                    if o.is_stable and u.relaxed_structure is not None:
                        p = task_dirs[t] / "final_cifs" / f"mof_{cid:06d}.cif"
                        builder.write_cif(u.relaxed_structure, p)
                        rec["cif_path"] = str(p)
                    task_cands[t].append(rec)
                    task_files[t].write(json.dumps(rec) + "\n")
    finally:
        for f in task_files.values():
            f.close()

    wall_s = float(time.perf_counter() - t0_all)
    summaries: Dict[str, dict] = {}
    for t in tasks:
        tc = task_cfgs[t]
        cands = task_cands[t]
        stables = [c for c in cands if c["is_stable"]]
        succs = [
            c
            for c in cands
            if c["is_success"] and float(c.get("min_dist", 1.0)) >= 0.75 and (t != "min_energy" or float(c.get("pld", 0.0)) >= 2.4)
        ]
        fmax_stables = [c["max_force"] for c in stables if np.isfinite(c["max_force"])]
        if t == "max_co2":
            top1 = float(max(c["property_value"] for c in succs)) if succs else None
        elif t == "target_pld":
            top1 = (
                float(min(succs, key=lambda c: abs(c["property_value"] - tc.target_pld))["property_value"])
                if succs
                else None
            )
        else:
            top1 = float(min(c["formation_energy"] for c in succs)) if succs else None

        stab_th_val = float(tc.co2_stability_threshold if t == "max_co2" else tc.stability_energy_threshold)
        summ = {
            "label": label,
            "task": t,
            "eval_seed": eval_seed,
            "eval_steps": eval_steps,
            "uma_relax_steps": uma_relax_steps,
            "conditional": conditional,
            "target_cond_value": target_cond_value if conditional else None,
            "thresholds": {
                "formation_energy_threshold": stab_th_val,
                "max_force_threshold": (
                    float(tc.max_force_threshold)
                    if (tc.max_force_threshold is not None and tc.max_force_threshold > 0)
                    else None
                ),
                "co2_success_threshold": float(tc.co2_success_threshold) if t == "max_co2" else None,
                "target_pld": float(tc.target_pld) if t == "target_pld" else None,
                "target_pld_tol": float(tc.target_pld_tol) if t == "target_pld" else None,
                "min_energy_success_threshold": float(tc.min_energy_success_threshold) if t == "min_energy" else None,
                "min_pld": 2.4 if t in ("max_co2", "min_energy") else None,
            },
            "co2_predictor_sha256": pred_sha256,
            "total_evaluated": len(cands),
            "num_stable": len(stables),
            "stable_rate_pct": 100.0 * len(stables) / max(len(cands), 1),
            "num_success": len(succs),
            "success_rate_pct": 100.0 * len(succs) / max(len(cands), 1),
            "top1_property": top1,
            "diversity_success": compute_tanimoto_diversity([c["seq"] for c in succs]),
            "diversity_stable": compute_tanimoto_diversity([c["seq"] for c in stables]),
            "unique_seqs_stable": len({c["seq"] for c in stables}),
            "median_fmax_stable_ev_A": float(np.median(fmax_stables)) if fmax_stables else 0.0,
            "wall_s": wall_s,
        }
        (task_dirs[t] / "final_eval_summary.json").write_text(json.dumps(summ, indent=2))
        summaries[t] = summ
        top1_s = f"{top1:.4f}" if top1 is not None else "None"
        print(
            f"[FinalEval DONE] {label} ({t}): SR={summ['success_rate_pct']:.2f}% | "
            f"Stab={summ['stable_rate_pct']:.1f}% | Top-1={top1_s} | "
            f"Div={summ['diversity_success']:.3f} | UniqSeq={summ['unique_seqs_stable']} | "
            f"med_fmax={summ['median_fmax_stable_ev_A']:.2f} eV/A | wall={wall_s:.1f}s",
            flush=True,
        )
    return summaries


def main():
    default_paths = PathsConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs_dir", type=str, default=default_paths.output_dir)
    parser.add_argument("--tasks", type=str, nargs="+", default=["max_co2", "target_pld", "min_energy"])
    parser.add_argument("--num_samples", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--eval_steps", type=int, default=20)
    parser.add_argument("--uma_relax_steps", type=int, default=30)
    parser.add_argument("--min_energy_full_relax_steps", type=int, default=150)
    parser.add_argument("--eval_seed", type=int, default=1042)
    parser.add_argument("--target_cond_value", type=float, default=4.0)
    parser.add_argument("--sf_co2_cond_value", type=float, default=3.5)
    # Strict Table 1 evaluation thresholds:
    #   - max_co2:    E <= -0.35, PLD >= 2.4, WC >= 3.0, F <= 0.80
    #   - target_pld: E <= -0.25, 5.8 <= PLD <= 6.2, F <= 0.50
    #   - min_energy: 150-step GPU FIRE (Unique & Novel), E <= -0.80, PLD >= 2.4, F <= 0.65
    #                 (30-step pre-screen saves all CIFs with E <= -0.45 for full relaxation)
    parser.add_argument("--co2_stability_threshold", type=float, default=-0.35)
    parser.add_argument("--co2_threshold", type=float, default=3.0)
    parser.add_argument("--co2_max_force", type=float, default=0.80)
    parser.add_argument("--pld_stability_threshold", type=float, default=-0.25)
    parser.add_argument("--pld_max_force", type=float, default=0.50)
    parser.add_argument("--min_energy_prescreen_threshold", type=float, default=-0.45)
    parser.add_argument("--min_energy_threshold", type=float, default=-0.80)
    parser.add_argument("--min_energy_max_force", type=float, default=0.65)
    parser.add_argument("--stability_threshold", type=float, default=None)
    parser.add_argument("--max_force_threshold", type=float, default=None)
    parser.add_argument(
        "--co2_predictor_path",
        type=str,
        default=str(Path(default_paths.output_dir) / "reference_assets" / "co2_predictor.pkl"),
    )
    parser.add_argument("--num_cpus", type=int, default=20)
    parser.add_argument("--only_methods", type=str, nargs="*", default=None)
    parser.add_argument("--budget_filter", type=int, default=None, help="Prefer run dirs matching _b<budget>")
    parser.add_argument("--seed_filter", type=int, default=None, help="Prefer run dirs ending with _s<seed>")
    parser.add_argument(
        "--promof_ckpt_dir",
        type=str,
        default=None,
        help="Optional directory containing <task>/{chem_policy,geom_policy}.pt (defaults to checkpoints/promof).",
    )
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = Path(args.outputs_dir)

    def _force_opt(task_val: float) -> Optional[float]:
        v = task_val if args.max_force_threshold is None else float(args.max_force_threshold)
        return float(v) if v > 0 else None

    task_thresholds: Dict[str, Tuple[float, Optional[float]]] = {
        "max_co2": (
            float(args.co2_stability_threshold),
            _force_opt(args.co2_max_force),
        ),
        "target_pld": (
            float(args.pld_stability_threshold if args.stability_threshold is None else args.stability_threshold),
            _force_opt(args.pld_max_force),
        ),
        "min_energy": (
            float(args.min_energy_prescreen_threshold if args.stability_threshold is None else args.stability_threshold),
            _force_opt(args.min_energy_max_force),
        ),
    }
    base_cfg = HGRPOConfig(
        task="max_co2",
        uma_relax_steps=args.uma_relax_steps,
        uma_task="odac",
        stability_energy_threshold=float(args.pld_stability_threshold if args.stability_threshold is None else args.stability_threshold),
        co2_stability_threshold=args.co2_stability_threshold,
        min_energy_success_threshold=args.min_energy_threshold,
        co2_success_threshold=args.co2_threshold,
        max_force_threshold=_force_opt(args.co2_max_force),
        target_cond_value=args.target_cond_value,
        num_cpu_workers=args.num_cpus,
    )
    need_co2 = "max_co2" in args.tasks
    pred_path = Path(args.co2_predictor_path)
    if need_co2:
        if not pred_path.exists():
            raise FileNotFoundError(
                f"CO2 predictor not found at {pred_path}. "
                "Train it first via `python scripts/train_co2_surrogate.py`."
            )
        pred_sha256 = hashlib.sha256(pred_path.read_bytes()).hexdigest()
        co2_pred = CO2WorkingCapacityPredictor(str(pred_path))
        print(f"[FinalEval] Loaded CO2 predictor sha256={pred_sha256[:16]}... ({co2_pred.metrics})", flush=True)
    else:
        pred_sha256 = ""
        co2_pred = None

    geom_model, _, geom_cfg = load_pretrained_geom_model(base_cfg.paths, device=dev, load_ref=False)
    chem_uncond, _, tok_uncond, _ = load_pretrained_chem_model(base_cfg.paths, device=dev, conditional=False, load_ref=False)
    chem_cond, _, tok_cond, _ = load_pretrained_chem_model(base_cfg.paths, device=dev, conditional=True, load_ref=False)

    # Save pristine pretrained state dicts so we can cleanly restore before each load
    geom_base_sd = {k: v.detach().cpu().clone() for k, v in geom_model.state_dict().items()}
    chem_uncond_base_sd = {k: v.detach().cpu().clone() for k, v in chem_uncond.state_dict().items()}
    chem_cond_base_sd = {k: v.detach().cpu().clone() for k, v in chem_cond.state_dict().items()}

    builder = MOFSequenceBuilder(
        base_cfg.paths.mofflow2_repo, base_cfg.paths.metal_lib_path, base_cfg.max_bbs, base_cfg.max_atoms
    )
    uma = UMAEvaluator(
        base_cfg.paths.uma_ckpt_path,
        base_cfg.paths.form_elem_refs_path,
        task_name="odac",
        device=str(dev),
        use_uma=True,
        batch_size=32,
    )
    zeo = ZeoEvaluator(base_cfg.paths.zeo_bin, num_workers=args.num_cpus, sa_samples=300)
    train_seqs = load_train_sequence_set(base_cfg.paths.train_seqs_path)

    want = set(args.only_methods) if args.only_methods else {"mofflow2_sf", "mofflow2_release", "promof_pass1", "promof_pass3"}
    all_summaries = {}

    def _sha256_file(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""

    def _resolve_baseline_dirs(prefix: str) -> Dict[str, Path]:
        resolved: Dict[str, Path] = {}
        for t in args.tasks:
            pat = f"{prefix}_{t}"
            if args.budget_filter is not None and args.seed_filter is not None:
                resolved[t] = out_root / f"{pat}_b{args.budget_filter}_s{args.seed_filter}"
                continue
            if args.budget_filter is not None:
                matches = sorted(d for d in out_root.glob(f"{pat}_b{args.budget_filter}_s*") if d.is_dir())
                resolved[t] = matches[-1] if matches else (out_root / f"{pat}_b{args.budget_filter}")
                continue
            if args.seed_filter is not None:
                matches = sorted(d for d in out_root.glob(f"{pat}_b*_s{args.seed_filter}") if d.is_dir())
                resolved[t] = matches[-1] if matches else (out_root / f"{pat}_s{args.seed_filter}")
                continue
            matches = sorted(d for d in out_root.glob(f"{pat}_b*") if d.is_dir())
            resolved[t] = matches[-1] if matches else (out_root / pat)
        return resolved

    # 1. MOFFlow-2 (S&F) - pretrained baseline (conditional c=3.5 on max_co2, unconditional otherwise)
    if "mofflow2_sf" in want:
        sf_dirs = _resolve_baseline_dirs("mofflow2_sf")
        all_summaries["mofflow2_sf"] = {}
        sf_cond_tasks = [t for t in args.tasks if t == "max_co2" and args.sf_co2_cond_value > 0]
        sf_uncond_tasks = [t for t in args.tasks if t not in sf_cond_tasks]
        if sf_cond_tasks:
            geom_model.load_state_dict(geom_base_sd)
            chem_cond.load_state_dict(chem_cond_base_sd)
            all_summaries["mofflow2_sf"].update(
                evaluate_policy(
                    label="MOFFlow-2 (S&F)",
                    out_dir={t: sf_dirs[t] for t in sf_cond_tasks},
                    tasks=sf_cond_tasks,
                    chem_module=chem_cond,
                    geom_model=geom_model,
                    tokenizer=tok_cond,
                    geom_cfg=geom_cfg,
                    base_cfg=base_cfg,
                    task_thresholds=task_thresholds,
                    builder=builder,
                    uma=uma,
                    zeo=zeo,
                    co2_pred=co2_pred,
                    train_seqs=train_seqs,
                    pred_sha256=pred_sha256,
                    conditional=True,
                    target_cond_value=args.sf_co2_cond_value,
                    num_samples=args.num_samples,
                    batch_size=args.batch_size,
                    eval_steps=args.eval_steps,
                    uma_relax_steps=args.uma_relax_steps,
                    eval_seed=args.eval_seed,
                    device=dev,
                )
            )
        if sf_uncond_tasks:
            geom_model.load_state_dict(geom_base_sd)
            chem_uncond.load_state_dict(chem_uncond_base_sd)
            all_summaries["mofflow2_sf"].update(
                evaluate_policy(
                    label="MOFFlow-2 (S&F)",
                    out_dir={t: sf_dirs[t] for t in sf_uncond_tasks},
                    tasks=sf_uncond_tasks,
                    chem_module=chem_uncond,
                    geom_model=geom_model,
                    tokenizer=tok_uncond,
                    geom_cfg=geom_cfg,
                    base_cfg=base_cfg,
                    task_thresholds=task_thresholds,
                    builder=builder,
                    uma=uma,
                    zeo=zeo,
                    co2_pred=co2_pred,
                    train_seqs=train_seqs,
                    pred_sha256=pred_sha256,
                    conditional=False,
                    target_cond_value=args.target_cond_value,
                    num_samples=args.num_samples,
                    batch_size=args.batch_size,
                    eval_steps=args.eval_steps,
                    uma_relax_steps=args.uma_relax_steps,
                    eval_seed=args.eval_seed,
                    device=dev,
                )
            )

    # 2. MOFFlow-2 (Release) - conditional pretrained on max_co2 only;
    # upstream MOFFlow-2 conditional head is CO2-only, so non-CO2 tasks use unconditional head.
    if "mofflow2_release" in want:
        rel_dirs = _resolve_baseline_dirs("mofflow2_release")
        all_summaries["mofflow2_release"] = {}
        cond_tasks = [t for t in args.tasks if t == "max_co2"]
        uncond_tasks = [t for t in args.tasks if t != "max_co2"]
        if cond_tasks:
            geom_model.load_state_dict(geom_base_sd)
            chem_cond.load_state_dict(chem_cond_base_sd)
            all_summaries["mofflow2_release"].update(
                evaluate_policy(
                    label="MOFFlow-2 (Release)",
                    out_dir={t: rel_dirs[t] for t in cond_tasks},
                    tasks=cond_tasks,
                    chem_module=chem_cond,
                    geom_model=geom_model,
                    tokenizer=tok_cond,
                    geom_cfg=geom_cfg,
                    base_cfg=base_cfg,
                    task_thresholds=task_thresholds,
                    builder=builder,
                    uma=uma,
                    zeo=zeo,
                    co2_pred=co2_pred,
                    train_seqs=train_seqs,
                    pred_sha256=pred_sha256,
                    conditional=True,
                    target_cond_value=args.target_cond_value,
                    num_samples=args.num_samples,
                    batch_size=args.batch_size,
                    eval_steps=args.eval_steps,
                    uma_relax_steps=args.uma_relax_steps,
                    eval_seed=args.eval_seed,
                    device=dev,
                )
            )
        if uncond_tasks:
            print(
                f"[FinalEval] MOFFlow-2 (Release) uses unconditional seq head for non-CO2 tasks {uncond_tasks} "
                "(upstream seq_module_conditional only accepts scalar CO2 conditioning).",
                flush=True,
            )
            geom_model.load_state_dict(geom_base_sd)
            chem_uncond.load_state_dict(chem_uncond_base_sd)
            all_summaries["mofflow2_release"].update(
                evaluate_policy(
                    label="MOFFlow-2 (Release)",
                    out_dir={t: rel_dirs[t] for t in uncond_tasks},
                    tasks=uncond_tasks,
                    chem_module=chem_uncond,
                    geom_model=geom_model,
                    tokenizer=tok_uncond,
                    geom_cfg=geom_cfg,
                    base_cfg=base_cfg,
                    task_thresholds=task_thresholds,
                    builder=builder,
                    uma=uma,
                    zeo=zeo,
                    co2_pred=co2_pred,
                    train_seqs=train_seqs,
                    pred_sha256=pred_sha256,
                    conditional=False,
                    target_cond_value=args.target_cond_value,
                    num_samples=args.num_samples,
                    batch_size=args.batch_size,
                    eval_steps=args.eval_steps,
                    uma_relax_steps=args.uma_relax_steps,
                    eval_seed=args.eval_seed,
                    device=dev,
                )
            )

    # 3. Trained PRO-MOF RL checkpoints (Pass@1 and Pass@3)
    released_root = (
        Path(args.promof_ckpt_dir)
        if args.promof_ckpt_dir
        else (Path(base_cfg.paths.project_root) / "checkpoints" / "promof")
    )
    selected_min_energy_dirs: Dict[str, Path] = {}
    for m_key, m_label in [("promof_pass1", "PRO-MOF (Pass@1)"), ("promof_pass3", "PRO-MOF (Pass@3)")]:
        if m_key not in want:
            continue
        all_summaries[m_key] = {}
        for t in args.tasks:
            ckpt_dir = None
            run_dir = out_root / f"{m_key}_{t}"
            # Check output run directories first (preferring --budget_filter / --seed_filter), then released checkpoints/promof/<task>/
            if args.budget_filter is not None and args.seed_filter is not None:
                candidates = sorted(out_root.glob(f"{m_key}_{t}_b{args.budget_filter}_s{args.seed_filter}"))
            elif args.seed_filter is not None:
                candidates = sorted(out_root.glob(f"{m_key}_{t}_b*_s{args.seed_filter}"))
            elif args.budget_filter is not None:
                candidates = sorted(out_root.glob(f"{m_key}_{t}_b{args.budget_filter}_s*")) + sorted(
                    out_root.glob(f"{m_key}_{t}_b{args.budget_filter}")
                )
            else:
                candidates = sorted(out_root.glob(f"{m_key}_{t}*"))
            for cand in reversed(candidates):
                cdir = cand / "checkpoints"
                if (cdir / "geom_policy.pt").exists() and (cdir / "chem_policy.pt").exists():
                    run_dir = cand
                    ckpt_dir = cdir
                    break
            if ckpt_dir is None and args.seed_filter is None and args.budget_filter is None and m_key == "promof_pass3":
                rel_dir = released_root / t
                if (rel_dir / "geom_policy.pt").exists() and (rel_dir / "chem_policy.pt").exists():
                    ckpt_dir = rel_dir
                    print(f"[FinalEval] Loading released checkpoint for {m_key} ({t}): {ckpt_dir}", flush=True)
            if ckpt_dir is None:
                print(f"[FinalEval][SKIP] Missing checkpoints for {m_key} ({t})", flush=True)
                continue
            geom_sha = _sha256_file(ckpt_dir / "geom_policy.pt")
            chem_sha = _sha256_file(ckpt_dir / "chem_policy.pt")
            cfg_file = run_dir / "config.json"
            run_cfg = json.loads(cfg_file.read_text()) if cfg_file.exists() else {}
            is_cond = bool(run_cfg.get("use_conditional_seq", t == "max_co2"))
            t_cond = float(run_cfg.get("target_cond_value", args.target_cond_value))

            geom_model.load_state_dict(torch.load(ckpt_dir / "geom_policy.pt", map_location=dev, weights_only=True))
            if is_cond:
                chem_cond.load_state_dict(torch.load(ckpt_dir / "chem_policy.pt", map_location=dev, weights_only=True))
                c_mod, c_tok = chem_cond, tok_cond
            else:
                chem_uncond.load_state_dict(torch.load(ckpt_dir / "chem_policy.pt", map_location=dev, weights_only=True))
                c_mod, c_tok = chem_uncond, tok_uncond

            res = evaluate_policy(
                label=m_label,
                out_dir=run_dir,
                tasks=[t],
                chem_module=c_mod,
                geom_model=geom_model,
                tokenizer=c_tok,
                geom_cfg=geom_cfg,
                base_cfg=base_cfg,
                task_thresholds=task_thresholds,
                builder=builder,
                uma=uma,
                zeo=zeo,
                co2_pred=co2_pred,
                train_seqs=train_seqs,
                pred_sha256=pred_sha256,
                conditional=is_cond,
                target_cond_value=t_cond,
                num_samples=args.num_samples,
                batch_size=args.batch_size,
                eval_steps=args.eval_steps,
                uma_relax_steps=args.uma_relax_steps,
                eval_seed=args.eval_seed,
                device=dev,
            )
            res[t]["checkpoint_geom_sha256"] = geom_sha
            res[t]["checkpoint_chem_sha256"] = chem_sha
            (run_dir / "final_eval_summary.json").write_text(json.dumps(res[t], indent=2))
            all_summaries[m_key][t] = res[t]
            if t == "min_energy":
                selected_min_energy_dirs[m_key] = run_dir

    if "min_energy" in args.tasks and args.min_energy_full_relax_steps > args.uma_relax_steps:
        extra_steps = int(args.min_energy_full_relax_steps - args.uma_relax_steps)
        for m_key in ("mofflow2_sf", "promof_pass1", "promof_pass3"):
            if m_key not in all_summaries or "min_energy" not in all_summaries[m_key]:
                continue
            if m_key in selected_min_energy_dirs:
                me_dir = selected_min_energy_dirs[m_key]
            else:
                me_dirs = _resolve_baseline_dirs(m_key) if m_key == "mofflow2_sf" else {}
                me_dir = me_dirs.get("min_energy", out_root / f"{m_key}_min_energy")
            if not (me_dir / "final_eval_candidates.jsonl").exists():
                matches = sorted(out_root.glob(f"{m_key}_min_energy*"))
                for cand in reversed(matches):
                    if (cand / "final_eval_candidates.jsonl").exists():
                        me_dir = cand
                        break
            cand_p = me_dir / "final_eval_candidates.jsonl"
            if not cand_p.exists():
                continue
            rows = [json.loads(l) for l in cand_p.read_text(encoding="utf-8").splitlines() if l.strip()]
            rows_by_id = {int(r["id"]): r for r in rows}
            prescreen_e = float(args.min_energy_prescreen_threshold)
            selected = []
            for r in rows:
                if not r.get("uma_valid", False):
                    continue
                if float(r.get("formation_energy", 9.0)) > prescreen_e or float(r.get("pld", 0.0)) < 2.4:
                    continue
                cp = Path(r["cif_path"]) if r.get("cif_path") else (me_dir / "final_cifs" / f"mof_{int(r['id']):06d}.cif")
                if cp.exists():
                    selected.append((r, cp))
            t0_r = time.perf_counter()
            structs150 = [Structure.from_file(str(cp)) for _, cp in selected]
            ures150 = uma.evaluate_batch(structs150, relax_steps=extra_steps, fmax=base_cfg.uma_fmax) if structs150 else []
            recs150 = [
                {
                    "id": int(r["id"]),
                    "valid150": bool(u.valid),
                    "e30": float(r["formation_energy"]),
                    "f30": float(r["max_force"]),
                    "e150": float(u.formation_energy_ev_atom),
                    "f150": float(u.max_force),
                    "pld": float(r.get("pld", 0.0)),
                    "md150": float(u.min_dist),
                }
                for (r, _), u in zip(selected, ures150)
            ]
            me_f_th = _force_opt(args.min_energy_max_force)
            me_e_th = float(args.min_energy_threshold)
            uniq_novel_hits: Dict[str, float] = {}
            for rec in recs150:
                if not rec["valid150"] or rec["md150"] < 0.75 or rec["pld"] < 2.4:
                    continue
                if me_f_th is not None and rec["f150"] > me_f_th:
                    continue
                if rec["e150"] > me_e_th:
                    continue
                orig = rows_by_id[int(rec["id"])]
                if not orig.get("is_novel", True):
                    continue
                seq_key = orig["seq"]
                if seq_key not in uniq_novel_hits or rec["e150"] < uniq_novel_hits[seq_key]:
                    uniq_novel_hits[seq_key] = rec["e150"]

            sr150_pct = 100.0 * len(uniq_novel_hits) / max(len(rows), 1)
            top1_150 = float(min(uniq_novel_hits.values())) if uniq_novel_hits else None
            div_150 = compute_tanimoto_diversity(list(uniq_novel_hits.keys()))
            payload150 = {
                "run_name": me_dir.name,
                "initial_relax_steps": int(args.uma_relax_steps),
                "additional_relax_steps": extra_steps,
                "total_relax_steps": int(args.min_energy_full_relax_steps),
                "strict_thresholds": {
                    "min_energy_success_threshold": me_e_th,
                    "min_pld": 2.4,
                    "max_force_threshold": me_f_th,
                    "unique_and_novel": True,
                },
                "n_total": len(rows),
                "n_relaxed": len(recs150),
                "num_success": len(uniq_novel_hits),
                "success_rate_pct": sr150_pct,
                "top1_property": top1_150,
                "diversity_success": div_150,
                "wall_s": round(time.perf_counter() - t0_r, 2),
                "records": recs150,
            }
            (me_dir / "min_energy_150step.json").write_text(json.dumps(payload150, indent=2) + "\n", encoding="utf-8")

            me_summ = all_summaries[m_key]["min_energy"]
            me_summ["uma_relax_steps"] = int(args.min_energy_full_relax_steps)
            me_summ["thresholds"] = {
                "formation_energy_threshold": me_e_th,
                "max_force_threshold": me_f_th,
                "co2_success_threshold": None,
                "target_pld": None,
                "target_pld_tol": None,
                "min_energy_success_threshold": me_e_th,
                "min_pld": 2.4,
                "unique_and_novel": True,
            }
            me_summ["num_success"] = len(uniq_novel_hits)
            me_summ["success_rate_pct"] = sr150_pct
            me_summ["top1_property"] = top1_150
            me_summ["diversity_success"] = div_150
            (me_dir / "final_eval_summary.json").write_text(json.dumps(me_summ, indent=2))
            top1_150_s = f"{top1_150:.4f}" if top1_150 is not None else "None"
            print(
                f"[FinalEval 150-step] {me_dir.name}: relaxed={len(recs150)}/{len(rows)} | "
                f"SR={sr150_pct:.2f}% | Top-1={top1_150_s} eV/atom (Unique&Novel, E<={me_e_th}, F<={me_f_th}) "
                f"in {payload150['wall_s']}s -> {me_dir / 'min_energy_150step.json'}",
                flush=True,
            )

    (out_root / "final_eval_summary_all.json").write_text(json.dumps(all_summaries, indent=2))
    print(f"[FinalEval] Saved unified final-policy summary to {out_root / 'final_eval_summary_all.json'}", flush=True)


if __name__ == "__main__":
    main()
