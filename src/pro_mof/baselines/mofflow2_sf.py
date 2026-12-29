"""MOFFlow-2 (S&F) and MOFFlow-2 (Release) baselines under identical UMA evaluation budget."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from pro_mof.config import HGRPOConfig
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


def run_mofflow2_baseline(
    cfg: HGRPOConfig,
    mode: str = "sf",  # "sf" (unconditional Sample & Filter) or "release" (conditional)
    co2_predictor: Optional[CO2WorkingCapacityPredictor] = None,
    device: str = "cuda",
    batch_size: int = 32,
) -> Dict[str, object]:
    """Sample MOFs from pretrained MOFFlow-2 (50-step ODE) and filter with UMA-S."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    conditional = mode == "release"
    run_name = cfg.run_name or f"baseline_mofflow2_{mode}_{cfg.task}_s{cfg.seed}"
    out_dir = Path(cfg.paths.output_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cifs").mkdir(exist_ok=True)

    print(f"[Baseline] MOFFlow-2 ({mode}) task={cfg.task} budget={cfg.total_uma_budget}", flush=True)

    geom_model, _, geom_cfg = load_pretrained_geom_model(cfg.paths, device=dev, load_ref=False)
    chem_module, _, tokenizer, _ = load_pretrained_chem_model(
        cfg.paths, device=dev, conditional=conditional, load_ref=False
    )
    geom_model.eval()
    chem_module.eval()

    chem_policy = HighLevelChemPolicy(chem_module, None, tokenizer)
    sampler = MOFFlowSDESampler(geom_cfg, noise_a=0.0)  # Pure deterministic ODE
    builder = MOFSequenceBuilder(
        cfg.paths.mofflow2_repo, cfg.paths.metal_lib_path, cfg.max_bbs, cfg.max_atoms
    )
    uma = UMAEvaluator(
        cfg.paths.uma_ckpt_path,
        cfg.paths.form_elem_refs_path,
        task_name=cfg.uma_task,
        device=str(dev),
        use_uma=True,
        batch_size=max(16, batch_size),
    )
    zeo = ZeoEvaluator(cfg.paths.zeo_bin, num_workers=cfg.num_cpu_workers)
    train_seqs = load_train_sequence_set(cfg.paths.train_seqs_path)

    evals_used = 0
    time_sampling = 0.0
    time_uma = 0.0
    time_zeo = 0.0
    all_cands: List[dict] = []
    cand_path = out_dir / "candidates.jsonl"
    saved_cifs = 0

    with open(cand_path, "w") as cf:
        while evals_used < cfg.total_uma_budget:
            rem = cfg.total_uma_budget - evals_used
            cur_bs = min(batch_size, rem)

            t0 = time.perf_counter()
            cond_vals = None
            if conditional:
                cond_vals = torch.full((cur_bs, 1), cfg.target_cond_value, dtype=torch.float32, device=dev)
            rollout = chem_policy.sample(
                batch_size=cur_bs,
                device=dev,
                max_len=cfg.seq_max_len,
                temperature=cfg.seq_temperature,
                cond_values=cond_vals,
            )

            valid_data = []
            valid_seqs = []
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
                num_timesteps=cfg.eval_steps,
                stochastic=False,
                min_t=cfg.min_t,
                record_trajectory=False,
                use_bf16=cfg.use_bf16,
            )
            structs = builder.tensors_to_structures(coords, batch.atom_types, lattices, batch.num_atoms)
            time_sampling += time.perf_counter() - t0

            t1 = time.perf_counter()
            uma_res = uma.evaluate_batch(structs, relax_steps=cfg.uma_relax_steps, fmax=cfg.uma_fmax)
            time_uma += time.perf_counter() - t1
            evals_used += len(structs)

            t2 = time.perf_counter()
            rel_structs = [u.relaxed_structure if u.valid else None for u in uma_res]
            zeo_res = zeo.evaluate_batch(rel_structs, compute_full=(cfg.task == "max_co2"))
            co2_preds = (
                co2_predictor.predict_batch(rel_structs, zeo_res, valid_seqs)
                if (cfg.task == "max_co2" and co2_predictor is not None)
                else None
            )
            time_zeo += time.perf_counter() - t2

            r_outs = compute_task_rewards(cfg, uma_res, zeo_res, co2_preds, anneal_weight=1.0)
            for seq, u, z, o in zip(valid_seqs, uma_res, zeo_res, r_outs):
                cid = len(all_cands)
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
                if o.is_success and u.relaxed_structure is not None and saved_cifs < 200:
                    p = out_dir / "cifs" / f"mof_{cid:06d}.cif"
                    builder.write_cif(u.relaxed_structure, p)
                    rec["cif_path"] = str(p)
                    saved_cifs += 1
                all_cands.append(rec)
                cf.write(json.dumps(rec) + "\n")

            if len(all_cands) % 256 < len(valid_seqs) or evals_used >= cfg.total_uma_budget:
                sr = 100.0 * sum(1 for c in all_cands if c["is_success"]) / max(len(all_cands), 1)
                print(
                    f"[MOFFlow-2-{mode} | {evals_used}/{cfg.total_uma_budget}] "
                    f"succ={sr:.2f}% t_uma={time_uma:.0f}s t_samp={time_sampling:.0f}s",
                    flush=True,
                )

    succs = [c for c in all_cands if c["is_success"]]
    stables = [c for c in all_cands if c["is_stable"]]
    if cfg.task == "max_co2":
        top1 = max((c["property_value"] for c in succs), default=0.0)
    elif cfg.task == "target_pld":
        top1 = (
            min(succs, key=lambda c: abs(c["property_value"] - cfg.target_pld))["property_value"]
            if succs
            else 0.0
        )
    else:
        top1 = min((c["formation_energy"] for c in succs), default=0.0)

    summary = {
        "method": f"MOFFlow-2 ({mode})",
        "task": cfg.task,
        "seed": cfg.seed,
        "total_evaluated": len(all_cands),
        "num_stable": len(stables),
        "stable_rate_pct": 100.0 * len(stables) / max(len(all_cands), 1),
        "num_success": len(succs),
        "success_rate_pct": 100.0 * len(succs) / max(len(all_cands), 1),
        "top1_property": float(top1),
        "diversity_success": compute_tanimoto_diversity([c["seq"] for c in succs]),
        "diversity_stable_top1000": compute_tanimoto_diversity([c["seq"] for c in stables[:1000]]),
        "unique_bb_combinations_stable": len({c["seq"] for c in stables}),
        "time_sampling_s": time_sampling,
        "time_uma_s": time_uma,
        "time_zeo_s": time_zeo,
        "total_wall_s": time_sampling + time_uma + time_zeo,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary
