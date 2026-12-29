"""Algorithm 1: PRO-MOF Hierarchical Reinforcement Learning (H-GRPO) Trainer.

Jointly optimizes:
  - High-Level Policy pi_theta^{chem} ("The Chemist", autoregressive SMILES Transformer)
  - Low-Level Policy pi_phi^{geom} ("The Structural Engineer", SDE Flow Matching model)

using closed-loop UMA-S physical rewards, Pass@K GRPO advantage estimation,
hierarchical credit assignment R_chem,j = max(R_{j,1}, ..., R_{j,k}),
reward annealing w_anneal(i) = min(1, i / I_warmup), and KL regularization.
"""

from __future__ import annotations

import json
import math
import random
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
from pro_mof.env.rewards import compute_annealing_weight, compute_task_rewards
from pro_mof.env.uma_evaluator import UMAEvaluator
from pro_mof.env.zeo_evaluator import ZeoEvaluator
from pro_mof.models.chem_policy import HighLevelChemPolicy
from pro_mof.models.geom_sde import MOFFlowSDESampler, SDEStepRecord
from pro_mof.models.loader import load_pretrained_chem_model, load_pretrained_geom_model
from pro_mof.rl.advantage import compute_high_level_reward, compute_pass_at_k_advantages


class PROMOFTrainer:
    """End-to-end Hierarchical GRPO trainer implementing Algorithm 1 of PRO-MOF."""

    def __init__(
        self,
        cfg: HGRPOConfig,
        co2_predictor: Optional[CO2WorkingCapacityPredictor] = None,
        device: str = "cuda",
    ):
        self.cfg = cfg
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Reproducibility
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.seed)

        if cfg.run_name:
            run_name = cfg.run_name
        else:
            suffix = ""
            if not cfg.use_uma:
                suffix = "_no_uma"
            elif cfg.warmup_iters == 1:
                suffix = "_no_anneal"
            elif cfg.warmup_iters >= 10**8:
                suffix = "_no_rl"
            run_name = f"promof_pass{cfg.pass_k}{suffix}_{cfg.task}_b{cfg.total_uma_budget}_s{cfg.seed}"
        self.out_dir = Path(cfg.paths.output_dir) / run_name
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "cifs").mkdir(exist_ok=True)
        (self.out_dir / "checkpoints").mkdir(exist_ok=True)

        # Save config
        with open(self.out_dir / "config.json", "w") as f:
            json.dump(cfg.__dict__, f, indent=2, default=str)

        print(f"[PRO-MOF] Initializing run '{run_name}' on {self.device}", flush=True)

        # 1. Load pretrained policies & frozen reference copies (Algorithm 1 lines 1-2)
        self.geom_model, self.geom_ref, self.geom_cfg = load_pretrained_geom_model(
            cfg.paths, device=self.device, load_ref=True
        )
        self.chem_module, self.chem_ref, self.tokenizer, self.chem_cfg = load_pretrained_chem_model(
            cfg.paths,
            device=self.device,
            conditional=cfg.use_conditional_seq,
            load_ref=True,
        )

        self.chem_policy = HighLevelChemPolicy(self.chem_module, self.chem_ref, self.tokenizer)
        self.sde_sampler = MOFFlowSDESampler(
            self.geom_cfg,
            noise_a=cfg.sde_noise_a,
            rot_noise_scale=cfg.rot_noise_scale,
            torsion_noise_scale=cfg.torsion_noise_scale,
            lattice_noise_scale=cfg.lattice_noise_scale,
        )

        # Optimizers (Table 3: AdamW, lr=1e-5)
        self.opt_chem = torch.optim.AdamW(
            self.chem_module.parameters(), lr=cfg.chem_lr, weight_decay=cfg.weight_decay
        )
        self.opt_geom = torch.optim.AdamW(
            self.geom_model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )

        # 2. Environment components
        self.builder = MOFSequenceBuilder(
            mofflow2_repo=cfg.paths.mofflow2_repo,
            metal_lib_path=cfg.paths.metal_lib_path,
            max_bbs=cfg.max_bbs,
            max_atoms=cfg.max_atoms,
        )
        self.uma = UMAEvaluator(
            uma_ckpt_path=cfg.paths.uma_ckpt_path,
            form_elem_refs_path=cfg.paths.form_elem_refs_path,
            task_name=cfg.uma_task,
            device=str(self.device),
            use_uma=cfg.use_uma,
            batch_size=32,
        )
        self.zeo = ZeoEvaluator(
            zeo_bin=cfg.paths.zeo_bin,
            num_workers=cfg.num_cpu_workers,
        )
        self.co2_predictor = co2_predictor
        self.train_seqs = load_train_sequence_set(cfg.paths.train_seqs_path)

        # Tracking metrics & wall-clock breakdown
        self.evals_used = 0
        self.iteration = 0
        self.time_sampling = 0.0
        self.time_uma = 0.0
        self.time_zeo_co2 = 0.0
        self.time_rl_update = 0.0

        self.all_candidates: List[dict] = []
        self.history: List[dict] = []
        self.top_saved = 0
        self.late_saved = 0

    def _get_annealing_weight(self) -> float:
        counter = self.evals_used if self.cfg.warmup_unit == "evals" else self.iteration
        # At iteration 1, ensure small positive weight when warmup_iters == 1 (w/o annealing)
        if self.cfg.warmup_iters == 1:
            return 1.0
        return compute_annealing_weight(max(counter, 1), self.cfg.warmup_iters)

    def _save_candidate_cif(self, struct, cand_id: int) -> str:
        cif_path = self.out_dir / "cifs" / f"mof_{cand_id:06d}.cif"
        self.builder.write_cif(struct, cif_path)
        return str(cif_path)

    @staticmethod
    def _slice_step_record(
        rec: SDEStepRecord,
        s0: int,
        s1: int,
        n_atoms: int,
        n_bbs: int,
        n_rot: int,
    ) -> SDEStepRecord:
        return SDEStepRecord(
            step_idx=rec.step_idx,
            t_1=rec.t_1,
            t_2=rec.t_2,
            coords_t=rec.coords_t[s0 * n_atoms : s1 * n_atoms],
            lattice_t=rec.lattice_t[s0:s1],
            next_trans_nm=rec.next_trans_nm[s0 * n_bbs : s1 * n_bbs],
            next_lattice_std=rec.next_lattice_std[s0:s1],
            delta_rotvec=rec.delta_rotvec[s0 * n_bbs : s1 * n_bbs],
            delta_torsion=(
                rec.delta_torsion[s0 * n_rot : s1 * n_rot]
                if n_rot > 0
                else rec.delta_torsion
            ),
            old_log_prob=rec.old_log_prob[s0:s1],
            is_stochastic=rec.is_stochastic,
        )

    def _update_geom_policy(
        self,
        group_mof_datas: list,
        group_trajs: list,
        group_advantages: List[torch.Tensor],
        max_steps_per_group: int = 2,
    ) -> Dict[str, float]:
        """Update low-level geometric policy pi_phi^{geom} via Flow-GRPO clipped objective + KL.

        Accumulates exact gradients across mini-batches of k structures and all chemical groups,
        performing one synchronized optimizer step per outer iteration. Keeps dropout disabled
        (eval mode with autograd enabled) so rollout, current, and reference policies match.
        """
        self.geom_model.eval()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        stats_acc = {"geom_loss": [], "geom_pg_loss": [], "geom_kl_loss": [], "geom_clip_frac": []}
        oom_skips = 0
        valid_groups = [
            (m, r, a)
            for m, r, a in zip(group_mof_datas, group_trajs, group_advantages)
            if r and a.abs().max().item() >= 1e-8
        ]
        if not valid_groups:
            return {k: 0.0 for k in stats_acc}

        num_groups = len(valid_groups)
        for _ in range(self.cfg.num_inner_epochs):
            self.opt_geom.zero_grad(set_to_none=True)
            total_loss_val = 0.0

            for mof_data, records, adv in valid_groups:
                k_total = int(adv.shape[0])
                adv_full = torch.clamp(adv.to(self.device), -self.cfg.adv_clip_max, self.cfg.adv_clip_max)
                n_atoms = int(mof_data.num_atoms)
                n_bbs = int(mof_data.num_bbs)
                n_rot = int(mof_data.num_rotable_bonds)

                # Dynamic mini-batch size to bound GPU memory during FlowModel backward pass
                mini_k = 2 if n_atoms > 140 else min(4, k_total)

                # Unbiased Flow-GRPO-Fast subsampling of stochastic SDE timesteps
                if 0 < max_steps_per_group < len(records):
                    chosen_idx = sorted(np.random.choice(len(records), size=max_steps_per_group, replace=False).tolist())
                    sel_records = [records[idx] for idx in chosen_idx]
                else:
                    sel_records = records

                n_steps = len(sel_records)
                base_denom = float(num_groups * n_steps)

                # Cache mini-batch template by chunk size
                template_cache: Dict[int, object] = {}

                for s0 in range(0, k_total, mini_k):
                    s1 = min(s0 + mini_k, k_total)
                    chunk_len = s1 - s0
                    if chunk_len not in template_cache:
                        template_cache[chunk_len] = self.builder.replicate_for_group(mof_data, k=chunk_len).to(self.device)
                    batch_mini = template_cache[chunk_len]
                    adv_mini = adv_full[s0:s1]
                    weight = (chunk_len / float(k_total)) / base_denom

                    for rec in sel_records:
                        rec_mini = self._slice_step_record(rec, s0, s1, n_atoms, n_bbs, n_rot)
                        try:
                            cur_lp, kl = self.sde_sampler.evaluate_step_logprob_and_kl(
                                batch_template=batch_mini,
                                step_record=rec_mini,
                                model=self.geom_model,
                                ref_model=self.geom_ref,
                                num_timesteps=self.cfg.train_steps,
                                min_t=self.cfg.min_t,
                                use_bf16=self.cfg.use_bf16,
                            )
                            old_lp = rec_mini.old_log_prob.to(self.device)
                            log_ratio = torch.clamp(cur_lp - old_lp, -15.0, 15.0)
                            ratio = torch.exp(log_ratio)

                            unclipped = -adv_mini * ratio
                            clipped = -adv_mini * torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps)
                            pg_loss = torch.mean(torch.maximum(unclipped, clipped))
                            kl_loss = torch.mean(torch.clamp(kl, max=20.0))
                            step_loss = (pg_loss + self.cfg.kl_beta * kl_loss) * weight

                            if torch.isfinite(step_loss):
                                step_loss.backward()
                                total_loss_val += float(step_loss.item())
                                stats_acc["geom_pg_loss"].append(float(pg_loss.item()))
                                stats_acc["geom_kl_loss"].append(float(kl_loss.item()))
                                stats_acc["geom_clip_frac"].append(
                                    float(((ratio - 1.0).abs() > self.cfg.clip_eps).float().mean().item())
                                )
                            del cur_lp, kl, pg_loss, kl_loss, step_loss
                        except torch.cuda.OutOfMemoryError:
                            oom_skips += 1
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            print(f"[PRO-MOF][WARN] CUDA OOM skipped geom mini-batch (total_skips={oom_skips})", flush=True)
                            continue

                template_cache.clear()

            grad_norm = torch.nn.utils.clip_grad_norm_(self.geom_model.parameters(), self.cfg.max_grad_norm)
            if torch.isfinite(grad_norm):
                self.opt_geom.step()
            else:
                self.opt_geom.zero_grad(set_to_none=True)
                print(f"[PRO-MOF][WARN] Skipped non-finite geom grad_norm={grad_norm}", flush=True)
            stats_acc["geom_loss"].append(total_loss_val)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        out_stats = {k: (float(np.mean(v)) if v else 0.0) for k, v in stats_acc.items()}
        out_stats["geom_oom_skips"] = float(oom_skips)
        return out_stats

    def train(self) -> Dict[str, object]:
        """Run the full PRO-MOF H-GRPO optimization loop up to `cfg.total_uma_budget`."""
        cfg = self.cfg
        log_path = self.out_dir / "train_log.jsonl"
        cand_path = self.out_dir / "candidates.jsonl"
        # Reset logs on fresh training start so restarted runs never duplicate rows
        log_path.write_text("")
        cand_path.write_text("")

        print(
            f"[PRO-MOF] Starting H-GRPO: task={cfg.task}, pass_k={cfg.pass_k}, "
            f"group_size={cfg.group_size}, budget={cfg.total_uma_budget}, "
            f"use_uma={cfg.use_uma}, warmup={cfg.warmup_iters}",
            flush=True,
        )

        best_prop = -1e9 if cfg.task == "max_co2" else (1e9 if cfg.task == "min_energy" else 1e9)
        best_pld_val = 0.0

        while self.evals_used < cfg.total_uma_budget:
            self.iteration += 1
            w_anneal = self._get_annealing_weight()

            # Check how many groups fit in remaining budget
            remaining = cfg.total_uma_budget - self.evals_used
            max_groups = max(1, remaining // cfg.group_size)
            cur_chem_batch = min(cfg.chem_batch_size, max_groups)
            k_cur = min(cfg.group_size, remaining)

            # ===== 1. High-Level Policy Rollout =====
            t0 = time.perf_counter()
            cond_vals = None
            if cfg.use_conditional_seq:
                # Sample target properties around high-performance target
                cond_vals = torch.full(
                    (cur_chem_batch, 1), cfg.target_cond_value, dtype=torch.float32, device=self.device
                ) + 0.3 * torch.randn(cur_chem_batch, 1, device=self.device)

            chem_rollout = self.chem_policy.sample(
                batch_size=cur_chem_batch,
                device=self.device,
                max_len=cfg.seq_max_len,
                temperature=cfg.seq_temperature,
                top_p=cfg.chem_top_p,
                cond_values=cond_vals,
            )

            # ===== 2. Low-Level SDE Rollouts for each valid sequence =====
            chem_rewards = torch.full((cur_chem_batch,), -2.5, dtype=torch.float32, device=self.device)
            group_batches = []
            group_trajs = []
            group_advantages = []

            iter_rewards: List[float] = []
            iter_energies: List[float] = []
            iter_props: List[float] = []
            iter_successes: List[int] = []
            iter_stables: List[int] = []
            iter_seqs: List[str] = []

            self.geom_model.eval()
            pending_eval_items = []  # (seq_idx, seq_str, batch_template, traj, structs)

            for j, seq_str in enumerate(chem_rollout.sequences):
                mof_data = self.builder.sequence_to_mof_data(seq_str, data_idx=j)
                if mof_data is None:
                    continue

                batch_k = self.builder.replicate_for_group(mof_data, k=k_cur)
                coords, lattices, traj = self.sde_sampler.sample(
                    batch=batch_k.to(self.device),
                    model=self.geom_model,
                    num_timesteps=cfg.train_steps,
                    stochastic=True,
                    min_t=cfg.min_t,
                    record_trajectory=True,
                    use_bf16=cfg.use_bf16,
                )
                structs = self.builder.tensors_to_structures(
                    coords, batch_k.atom_types, lattices, batch_k.num_atoms
                )
                del batch_k, coords, lattices
                pending_eval_items.append((j, seq_str, mof_data, traj, structs))

            self.time_sampling += time.perf_counter() - t0

            # ===== 3. Batched UMA + Zeo++ + CO2 Reward Evaluation =====
            if pending_eval_items:
                flat_structs = []
                flat_seqs = []
                offsets = []
                for j, seq_str, batch_k, traj, structs in pending_eval_items:
                    offsets.append((len(flat_structs), len(structs)))
                    flat_structs.extend(structs)
                    flat_seqs.extend([seq_str] * len(structs))

                t_uma0 = time.perf_counter()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                uma_results = self.uma.evaluate_batch(
                    flat_structs, relax_steps=cfg.uma_relax_steps, fmax=cfg.uma_fmax
                )
                self.time_uma += time.perf_counter() - t_uma0
                self.evals_used += len(flat_structs)

                # Run Zeo++ on relaxed structures (needed for Target PLD, Max CO2, and porosity)
                t_zeo0 = time.perf_counter()
                rel_structs = [u.relaxed_structure if u.valid else None for u in uma_results]
                need_full_zeo = cfg.task == "max_co2"
                zeo_results = self.zeo.evaluate_batch(rel_structs, compute_full=need_full_zeo)

                co2_preds = None
                if cfg.task == "max_co2" and self.co2_predictor is not None:
                    co2_preds = self.co2_predictor.predict_batch(rel_structs, zeo_results, flat_seqs)
                self.time_zeo_co2 += time.perf_counter() - t_zeo0

                reward_outs = compute_task_rewards(
                    cfg=cfg,
                    uma_results=uma_results,
                    zeo_results=zeo_results,
                    co2_preds=co2_preds,
                    anneal_weight=w_anneal,
                )

                # Unpack per chemical sequence group & compute Pass@K advantages
                with open(cand_path, "a") as cf:
                    for item_idx, (j, seq_str, batch_k, traj, _structs) in enumerate(pending_eval_items):
                        s0, count = offsets[item_idx]
                        grp_outs = reward_outs[s0 : s0 + count]
                        grp_uma = uma_results[s0 : s0 + count]
                        grp_zeo = zeo_results[s0 : s0 + count]

                        grp_r_eff = torch.tensor(
                            [o.effective_reward for o in grp_outs], dtype=torch.float32, device=self.device
                        )
                        grp_r_raw = torch.tensor(
                            [o.total_reward for o in grp_outs], dtype=torch.float32, device=self.device
                        )
                        grp_succ = torch.tensor(
                            [1.0 if o.is_success else 0.0 for o in grp_outs], dtype=torch.float32, device=self.device
                        )

                        # Pass@K advantage for low-level policy (Eq. 4 / Chen et al. 2025)
                        # Note: if w_anneal == 0 (w/o RL reward ablation), advantages are identically 0.
                        if w_anneal <= 0.0:
                            adv_geom = torch.zeros_like(grp_r_eff)
                            chem_rewards[j] = 0.0
                        else:
                            # Apply annealing scaling to advantage magnitude smoothly
                            raw_adv = compute_pass_at_k_advantages(
                                grp_r_raw,
                                k=cfg.pass_k,
                                binary_success=grp_succ if (cfg.pass_k_binary_weight > 0.0 and grp_succ.sum().item() > 0) else None,
                                binary_weight=cfg.pass_k_binary_weight if cfg.pass_k > 1 else 0.0,
                            )
                            adv_geom = w_anneal * raw_adv
                            # Hierarchical credit assignment (Algorithm 1 line 12): R_chem,j = max(R_{j,1..k})
                            chem_rewards[j] = compute_high_level_reward(grp_r_eff, mode="max", k=cfg.pass_k)

                        group_batches.append(batch_k)
                        group_trajs.append(traj)
                        group_advantages.append(adv_geom)

                        # Log candidate records
                        for l in range(count):
                            o = grp_outs[l]
                            u = grp_uma[l]
                            z = grp_zeo[l]
                            cand_id = len(self.all_candidates)
                            rec = {
                                "id": cand_id,
                                "iter": self.iteration,
                                "eval_idx": self.evals_used - len(flat_structs) + s0 + l + 1,
                                "seq": normalize_seq_key(seq_str),
                                "is_novel": normalize_seq_key(seq_str) not in self.train_seqs,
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
                            # Always save CIF for new best-property winners AND up to 500 early successes
                            is_new_best = False
                            if o.is_success:
                                if cfg.task == "max_co2" and o.property_value > best_prop:
                                    best_prop = o.property_value
                                    is_new_best = True
                                elif cfg.task == "min_energy" and o.formation_energy < best_prop:
                                    best_prop = o.formation_energy
                                    is_new_best = True
                                elif cfg.task == "target_pld":
                                    err = abs(o.property_value - cfg.target_pld)
                                    if err < best_prop:
                                        best_prop = err
                                        best_pld_val = o.property_value
                                        is_new_best = True

                            in_late_stage = self.evals_used >= int(0.7 * cfg.total_uma_budget)
                            should_save_cif = (
                                o.is_success
                                and u.relaxed_structure is not None
                                and (
                                    self.top_saved < 500
                                    or is_new_best
                                    or (in_late_stage and self.late_saved < 500)
                                )
                            )
                            if should_save_cif:
                                rec["cif_path"] = self._save_candidate_cif(u.relaxed_structure, cand_id)
                                if in_late_stage and self.top_saved >= 500 and not is_new_best:
                                    self.late_saved += 1
                                else:
                                    self.top_saved += 1

                            self.all_candidates.append(rec)
                            cf.write(json.dumps(rec) + "\n")

                            iter_rewards.append(o.total_reward)
                            if u.valid:
                                iter_energies.append(o.formation_energy)
                            iter_props.append(o.property_value)
                            iter_successes.append(int(o.is_success))
                            iter_stables.append(int(o.is_stable))
                            iter_seqs.append(seq_str)

            # ===== 4. Policy Updates (Algorithm 1 lines 15-18) =====
            t_rl0 = time.perf_counter()
            chem_stats = {"chem_loss": 0.0, "chem_kl_loss": 0.0}
            geom_stats = {"geom_loss": 0.0, "geom_kl_loss": 0.0}

            if w_anneal > 0.0 and pending_eval_items:
                # 4a. High-level chemical policy update with Pass@K advantage
                if cur_chem_batch >= 2 and chem_rewards.std().item() > 1e-8:
                    adv_chem = w_anneal * compute_pass_at_k_advantages(
                        chem_rewards, k=min(cfg.pass_k, cur_chem_batch)
                    )
                    self.opt_chem.zero_grad(set_to_none=True)
                    chem_loss, chem_stats = self.chem_policy.compute_grpo_loss(
                        rollout=chem_rollout,
                        advantages=adv_chem,
                        clip_eps=cfg.clip_eps,
                        kl_beta=cfg.chem_kl_beta,
                        temperature=cfg.seq_temperature,
                        adv_clip_max=cfg.adv_clip_max,
                    )
                    if torch.isfinite(chem_loss):
                        chem_loss.backward()
                        c_norm = torch.nn.utils.clip_grad_norm_(self.chem_module.parameters(), cfg.max_grad_norm)
                        if torch.isfinite(c_norm):
                            self.opt_chem.step()
                        else:
                            self.opt_chem.zero_grad(set_to_none=True)
                            print(f"[PRO-MOF][WARN] Skipped non-finite chem grad_norm={c_norm}", flush=True)

                # 4b. Low-level geometric policy update
                geom_stats = self._update_geom_policy(group_batches, group_trajs, group_advantages)

            self.time_rl_update += time.perf_counter() - t_rl0

            # ===== 5. Iteration Logging =====
            div = compute_tanimoto_diversity(iter_seqs) if len(iter_seqs) >= 2 else 0.0
            succ_rate = float(np.mean(iter_successes)) if iter_successes else 0.0
            cum_succ_rate = float(np.mean([c["is_success"] for c in self.all_candidates])) if self.all_candidates else 0.0

            log_row = {
                "iter": self.iteration,
                "evals_used": self.evals_used,
                "w_anneal": float(w_anneal),
                "mean_reward": float(np.mean(iter_rewards)) if iter_rewards else 0.0,
                "max_reward": float(np.max(iter_rewards)) if iter_rewards else 0.0,
                "mean_energy": float(np.mean(iter_energies)) if iter_energies else 0.0,
                "iter_success_rate": succ_rate,
                "cum_success_rate": cum_succ_rate,
                "stable_rate": float(np.mean(iter_stables)) if iter_stables else 0.0,
                "diversity": float(div),
                "valid_seqs": len(pending_eval_items),
                "total_seqs": cur_chem_batch,
                "best_prop": float(best_pld_val if cfg.task == "target_pld" else best_prop),
                **chem_stats,
                **geom_stats,
                "time_sampling_s": self.time_sampling,
                "time_uma_s": self.time_uma,
                "time_zeo_co2_s": self.time_zeo_co2,
                "time_rl_update_s": self.time_rl_update,
            }
            self.history.append(log_row)
            with open(log_path, "a") as lf:
                lf.write(json.dumps(log_row) + "\n")

            if self.iteration % 1 == 0 or self.evals_used >= cfg.total_uma_budget:
                print(
                    f"[iter {self.iteration:03d} | evals {self.evals_used:5d}/{cfg.total_uma_budget}] "
                    f"w={w_anneal:.2f} R={log_row['mean_reward']:.3f} E={log_row['mean_energy']:.3f} "
                    f"succ={succ_rate*100:.1f}% (cum {cum_succ_rate*100:.1f}%) "
                    f"div={div:.3f} kl={log_row['geom_kl_loss']:.4f} best={log_row['best_prop']:.3f} "
                    f"t_uma={self.time_uma:.0f}s t_samp={self.time_sampling:.0f}s t_rl={self.time_rl_update:.0f}s",
                    flush=True,
                )

            # Periodic checkpointing
            if self.iteration % 25 == 0 or self.evals_used >= cfg.total_uma_budget:
                self.save_checkpoints()

        # For w/o UMA ablation (Table 2), evaluate the learned policy's generated structures
        # under the TRUE UMA-S physical model so Success Rate & Stability are apples-to-apples!
        if not cfg.use_uma:
            self._evaluate_policy_with_true_uma(num_eval=min(2000, cfg.total_uma_budget))

        summary = self.summarize()
        with open(self.out_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        return summary

    @torch.no_grad()
    def _evaluate_policy_with_true_uma(self, num_eval: int = 2000) -> None:
        """Re-evaluate final policy samples using real UMA-S for fair Table 2 ablation."""
        cfg = self.cfg
        print(f"[PRO-MOF w/o UMA] Running true UMA-S ({cfg.uma_task}) verification on {num_eval} generated MOFs...", flush=True)
        true_uma = UMAEvaluator(
            uma_ckpt_path=cfg.paths.uma_ckpt_path,
            form_elem_refs_path=cfg.paths.form_elem_refs_path,
            task_name=cfg.uma_task,
            device=str(self.device),
            use_uma=True,
            batch_size=32,
        )
        self.geom_model.eval()
        self.chem_module.eval()

        verified_cands: List[dict] = []
        cand_path = self.out_dir / "candidates_true_uma.jsonl"
        bs = 64
        with open(cand_path, "w") as cf:
            while len(verified_cands) < num_eval:
                cur_bs = min(bs, num_eval - len(verified_cands))
                rollout = self.chem_policy.sample(
                    batch_size=cur_bs,
                    device=self.device,
                    max_len=cfg.seq_max_len,
                    temperature=cfg.seq_temperature,
                )
                valid_data, valid_seqs = [], []
                for j, seq in enumerate(rollout.sequences):
                    md = self.builder.sequence_to_mof_data(seq, data_idx=j)
                    if md is not None:
                        valid_data.append(md)
                        valid_seqs.append(seq)
                if not valid_data:
                    continue
                batch = self.builder.collate(valid_data).to(self.device)
                coords, lattices, _ = self.sde_sampler.sample(
                    batch=batch,
                    model=self.geom_model,
                    num_timesteps=cfg.eval_steps,
                    stochastic=False,
                    min_t=cfg.min_t,
                    record_trajectory=False,
                    use_bf16=cfg.use_bf16,
                )
                structs = self.builder.tensors_to_structures(coords, batch.atom_types, lattices, batch.num_atoms)
                del batch, coords, lattices
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                uma_res = true_uma.evaluate_batch(structs, relax_steps=cfg.uma_relax_steps, fmax=cfg.uma_fmax)
                rel_structs = [u.relaxed_structure if u.valid else None for u in uma_res]
                zeo_res = self.zeo.evaluate_batch(rel_structs, compute_full=(cfg.task == "max_co2"))
                co2_preds = (
                    self.co2_predictor.predict_batch(rel_structs, zeo_res, valid_seqs)
                    if (cfg.task == "max_co2" and self.co2_predictor is not None)
                    else None
                )
                r_outs = compute_task_rewards(cfg, uma_res, zeo_res, co2_preds, anneal_weight=1.0)
                for seq, u, z, o in zip(valid_seqs, uma_res, zeo_res, r_outs):
                    rec = {
                        "id": len(verified_cands),
                        "eval_idx": len(verified_cands) + 1,
                        "seq": normalize_seq_key(seq),
                        "is_novel": normalize_seq_key(seq) not in self.train_seqs,
                        "uma_valid": bool(u.valid),
                        "formation_energy": float(o.formation_energy),
                        "energy_per_atom": float(u.energy_per_atom_ev),
                        "max_force": float(u.max_force),
                        "min_dist": float(u.min_dist),
                        "pld": float(z.pld) if z.valid else 0.0,
                        "lcd": float(z.lcd) if z.valid else 0.0,
                        "topology_sig": z.topology_sig if z.valid else "",
                        "property_value": float(o.property_value),
                        "reward": float(o.total_reward),
                        "is_stable": bool(o.is_stable),
                        "is_on_target": bool(o.is_on_target),
                        "is_success": bool(o.is_success),
                    }
                    verified_cands.append(rec)
                    cf.write(json.dumps(rec) + "\n")
        self.all_candidates = verified_cands

    def save_checkpoints(self) -> None:
        torch.save(self.geom_model.state_dict(), self.out_dir / "checkpoints" / "geom_policy.pt")
        torch.save(self.chem_module.state_dict(), self.out_dir / "checkpoints" / "chem_policy.pt")

    def summarize(self) -> Dict[str, object]:
        cands = self.all_candidates
        n = len(cands)
        succs = [c for c in cands if c["is_success"]]
        stables = [c for c in cands if c["is_stable"]]

        if self.cfg.task == "max_co2":
            top_val = max((c["property_value"] for c in succs), default=0.0)
            top10 = sorted([c["property_value"] for c in succs], reverse=True)[:10]
        elif self.cfg.task == "target_pld":
            if succs:
                best_c = min(succs, key=lambda c: abs(c["property_value"] - self.cfg.target_pld))
                top_val = best_c["property_value"]
                top10 = [c["property_value"] for c in sorted(succs, key=lambda c: abs(c["property_value"] - self.cfg.target_pld))[:10]]
            else:
                top_val = 0.0
                top10 = []
        else:  # min_energy
            top_val = min((c["formation_energy"] for c in succs), default=0.0)
            top10 = sorted([c["formation_energy"] for c in succs])[:10]

        succ_seqs = [c["seq"] for c in succs]
        div_succ = compute_tanimoto_diversity(succ_seqs) if len(succ_seqs) >= 2 else 0.0
        div_all = compute_tanimoto_diversity([c["seq"] for c in stables[:1000]]) if len(stables) >= 2 else 0.0

        return {
            "task": self.cfg.task,
            "pass_k": self.cfg.pass_k,
            "use_uma": self.cfg.use_uma,
            "warmup_iters": self.cfg.warmup_iters,
            "seed": self.cfg.seed,
            "total_evaluated": n,
            "num_stable": len(stables),
            "stable_rate_pct": 100.0 * len(stables) / max(n, 1),
            "num_success": len(succs),
            "success_rate_pct": 100.0 * len(succs) / max(n, 1),
            "top1_property": float(top_val),
            "top10_mean": float(np.mean(top10)) if top10 else 0.0,
            "diversity_success": float(div_succ),
            "diversity_stable_top1000": float(div_all),
            "unique_bb_combinations_stable": len({c["seq"] for c in stables}),
            "novel_rate_stable_pct": 100.0 * sum(1 for c in stables if c["is_novel"]) / max(len(stables), 1),
            "time_sampling_s": self.time_sampling,
            "time_uma_s": self.time_uma,
            "time_zeo_co2_s": self.time_zeo_co2,
            "time_rl_update_s": self.time_rl_update,
            "total_wall_s": self.time_sampling + self.time_uma + self.time_zeo_co2 + self.time_rl_update,
        }
