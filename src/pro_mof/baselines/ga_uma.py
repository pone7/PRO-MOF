"""GA+UMA baseline: Evolutionary Genetic Algorithm over MOF building blocks with UMA fitness."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
from pro_mof.models.geom_sde import MOFFlowSDESampler
from pro_mof.models.loader import load_pretrained_geom_model


def _split_seq_bbs(norm_seq: str) -> Tuple[List[str], List[str]]:
    if "<SEP>" not in norm_seq:
        return [], []
    m_part, o_part = norm_seq.split("<SEP>", 1)
    metals = [s for s in m_part.split(".") if s]
    organics = [s for s in o_part.split(".") if s]
    return metals, organics


def _join_seq_bbs(metals: List[str], organics: List[str]) -> str:
    return "<BOS>" + ".".join(metals) + "<SEP>" + ".".join(organics) + "<EOS>"


def run_ga_uma_baseline(
    cfg: HGRPOConfig,
    co2_predictor: Optional[CO2WorkingCapacityPredictor] = None,
    device: str = "cuda",
    pop_size: int = 128,
    elite_frac: float = 0.25,
    mutation_rate: float = 0.35,
    eval_batch_size: int = 64,
) -> Dict[str, object]:
    """Genetic Algorithm evolving MOF building-block combinations with UMA-S fitness."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    run_name = cfg.run_name or f"baseline_ga_uma_{cfg.task}_s{cfg.seed}"
    out_dir = Path(cfg.paths.output_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cifs").mkdir(exist_ok=True)

    print(f"[Baseline] GA+UMA task={cfg.task} pop={pop_size} budget={cfg.total_uma_budget}", flush=True)

    geom_model, _, geom_cfg = load_pretrained_geom_model(cfg.paths, device=dev, load_ref=False)
    geom_model.eval()
    sampler = MOFFlowSDESampler(geom_cfg, noise_a=0.0)
    builder = MOFSequenceBuilder(
        cfg.paths.mofflow2_repo, cfg.paths.metal_lib_path, cfg.max_bbs, cfg.max_atoms
    )
    uma = UMAEvaluator(
        cfg.paths.uma_ckpt_path,
        cfg.paths.form_elem_refs_path,
        task_name=cfg.uma_task,
        device=str(dev),
        use_uma=True,
        batch_size=32,
    )
    zeo = ZeoEvaluator(cfg.paths.zeo_bin, num_workers=cfg.num_cpu_workers)
    train_seqs = load_train_sequence_set(cfg.paths.train_seqs_path)

    # Extract building block pools from training sequences (for valid GA crossover & mutation)
    train_list = sorted(train_seqs)
    metal_pool: List[str] = []
    organic_pool: List[str] = []
    metal_seen, org_seen = set(), set()
    for s in train_list:
        ms, os_ = _split_seq_bbs(s)
        for m in ms:
            if m not in metal_seen:
                metal_seen.add(m)
                metal_pool.append(m)
        for o in os_:
            if o not in org_seen:
                org_seen.add(o)
                organic_pool.append(o)

    # Initialize diverse population from training sequences (with light mutation for novelty)
    def mutate(seq_str: str) -> str:
        ms, os_ = _split_seq_bbs(normalize_seq_key(seq_str))
        if not ms or not os_:
            return random.choice(train_list)
        ms = list(ms)
        os_ = list(os_)
        op = random.random()
        if op < 0.45:
            # Replace one organic linker
            idx = random.randrange(len(os_))
            os_[idx] = random.choice(organic_pool)
        elif op < 0.70:
            # Replace one metal cluster
            idx = random.randrange(len(ms))
            ms[idx] = random.choice(metal_pool)
        elif op < 0.85 and len(ms) + len(os_) < cfg.max_bbs:
            # Add an organic linker
            os_.append(random.choice(organic_pool))
        elif len(os_) > 1:
            # Remove one organic linker
            os_.pop(random.randrange(len(os_)))
        return _join_seq_bbs(ms, os_)

    def crossover(seq_a: str, seq_b: str) -> str:
        ma, oa = _split_seq_bbs(normalize_seq_key(seq_a))
        mb, ob = _split_seq_bbs(normalize_seq_key(seq_b))
        if not ma or not mb or not oa or not ob:
            return mutate(seq_a)
        # Mix metal nodes from one parent and organic linkers from both
        metals = list(ma) if random.random() < 0.5 else list(mb)
        split_a = max(1, len(oa) // 2)
        split_b = max(1, len(ob) // 2)
        organics = oa[:split_a] + ob[split_b:]
        if not organics:
            organics = list(oa)
        max_org = max(1, cfg.max_bbs - len(metals))
        organics = organics[:max_org]
        return _join_seq_bbs(metals, organics)

    population = [mutate("<BOS>" + random.choice(train_list) + "<EOS>") for _ in range(pop_size)]

    evals_used = 0
    generation = 0
    time_sampling = 0.0
    time_uma = 0.0
    time_zeo = 0.0
    all_cands: List[dict] = []
    cand_path = out_dir / "candidates.jsonl"
    saved_cifs = 0

    with open(cand_path, "w") as cf:
        while evals_used < cfg.total_uma_budget:
            generation += 1
            rem = cfg.total_uma_budget - evals_used
            cur_pop = population[:rem]
            pop_fitness: List[Tuple[float, str]] = []

            for s_idx in range(0, len(cur_pop), eval_batch_size):
                chunk = cur_pop[s_idx : s_idx + eval_batch_size]
                t0 = time.perf_counter()
                valid_data, valid_seqs = [], []
                for j, seq in enumerate(chunk):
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
                    num_timesteps=cfg.train_steps,
                    stochastic=False,
                    min_t=cfg.min_t,
                    record_trajectory=False,
                    use_bf16=cfg.use_bf16,
                )
                structs = builder.tensors_to_structures(coords, batch.atom_types, lattices, batch.num_atoms)
                del batch, coords, lattices
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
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
                    pop_fitness.append((o.total_reward, seq))
                    cid = len(all_cands)
                    rec = {
                        "id": cid,
                        "gen": generation,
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

            # Evolve next generation via tournament selection + crossover + mutation
            pop_fitness.sort(key=lambda x: x[0], reverse=True)
            n_elite = max(4, int(len(pop_fitness) * elite_frac))
            elites = [s for _, s in pop_fitness[:n_elite]] if pop_fitness else [
                "<BOS>" + random.choice(train_list) + "<EOS>" for _ in range(8)
            ]
            next_pop = list(elites[: max(2, n_elite // 2)])
            while len(next_pop) < pop_size:
                p1, p2 = random.sample(elites, min(2, len(elites))) if len(elites) >= 2 else (elites[0], elites[0])
                child = crossover(p1, p2)
                if random.random() < mutation_rate:
                    child = mutate(child)
                next_pop.append(child)
            population = next_pop

            sr = 100.0 * sum(1 for c in all_cands if c["is_success"]) / max(len(all_cands), 1)
            print(
                f"[GA+UMA gen {generation:03d} | {evals_used}/{cfg.total_uma_budget}] "
                f"succ={sr:.2f}% best_r={pop_fitness[0][0] if pop_fitness else 0:.3f} t_uma={time_uma:.0f}s",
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
        "method": "GA+UMA",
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
