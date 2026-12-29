"""End-to-end GPU smoke test for PRO-MOF components."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pro_mof.config import HGRPOConfig, PathsConfig
from pro_mof.env.builder import MOFSequenceBuilder
from pro_mof.env.uma_evaluator import UMAEvaluator, load_formation_refs
from pro_mof.env.zeo_evaluator import ZeoEvaluator
from pro_mof.models.chem_policy import HighLevelChemPolicy
from pro_mof.models.geom_sde import MOFFlowSDESampler
from pro_mof.models.loader import load_pretrained_chem_model, load_pretrained_geom_model
from pro_mof.rl.advantage import compute_pass_at_k_advantages


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== SMOKE TEST on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}) ===", flush=True)
    paths = PathsConfig()

    # 1. Inspect formation energy reference file
    refs_omat = load_formation_refs(paths.form_elem_refs_path, task_name="omat")
    refs_odac = load_formation_refs(paths.form_elem_refs_path, task_name="odac")
    print(f"[1] form_elem_refs loaded: omat={len(refs_omat)} elems, odac={len(refs_odac)} elems", flush=True)
    if refs_omat:
        sample_z = {z: refs_omat[z] for z in [1, 6, 7, 8, 29, 30] if z in refs_omat}
        print(f"    sample omat refs: {sample_z}", flush=True)

    # 2. Load pretrained MOFFlow-2 seq & flow models
    t0 = time.perf_counter()
    geom_model, geom_ref, geom_cfg = load_pretrained_geom_model(paths, device=device, load_ref=True)
    chem_mod, chem_ref, tok, chem_cfg = load_pretrained_chem_model(paths, device=device, conditional=False, load_ref=True)
    print(f"[2] Loaded MOFFlow-2 models in {time.perf_counter()-t0:.1f}s (vocab={tok.vocab_size})", flush=True)

    # 3. Sample 8 chemical sequences & parse to 3D MOFData
    chem_pol = HighLevelChemPolicy(chem_mod, chem_ref, tok)
    rollout = chem_pol.sample(batch_size=8, device=device, max_len=256, temperature=1.0)
    builder = MOFSequenceBuilder(paths.mofflow2_repo, paths.metal_lib_path)
    valid_mofs = []
    for s in rollout.sequences:
        md = builder.sequence_to_mof_data(s)
        if md is not None:
            valid_mofs.append((s, md))
    print(f"[3] High-level policy sampled 8 seqs -> {len(valid_mofs)} valid 3D MOFData objects", flush=True)
    assert len(valid_mofs) >= 1, f"No valid sequences parsed! Seqs: {rollout.sequences[:3]}"

    # 4. Run 10-step SDE rollout for a group of k=16 structures & verify gradient flow!
    sde = MOFFlowSDESampler(geom_cfg, noise_a=0.5)
    seq0, md0 = valid_mofs[0]
    batch16 = builder.replicate_for_group(md0, k=16).to(device)

    t1 = time.perf_counter()
    coords, lattices, traj = sde.sample(batch16, geom_model, num_timesteps=10, stochastic=True, record_trajectory=True)
    t_sde = time.perf_counter() - t1
    structs = builder.tensors_to_structures(coords, batch16.atom_types, lattices, batch16.num_atoms)
    n_non_none = sum(1 for s in structs if s is not None)
    print(f"[4] 10-step SDE k=16 took {t_sde:.2f}s ({len(traj)} stochastic steps, {n_non_none}/16 structures built)", flush=True)

    # Verify differentiable log-prob & KL gradient flow through geom_model
    geom_model.train()
    lp, kl = sde.evaluate_step_logprob_and_kl(batch16, traj[0], geom_model, geom_ref, num_timesteps=10)
    assert torch.isfinite(lp).all() and torch.isfinite(kl).all(), f"Non-finite lp/kl: {lp}, {kl}"
    diff_lp = (lp - traj[0].old_log_prob.to(device)).abs().max().item()
    print(f"    Step-0 log_prob consistency max|cur - old| = {diff_lp:.6f}, mean KL = {kl.mean().item():.6f}", flush=True)
    loss_test = (-lp.mean() + 0.02 * kl.mean())
    loss_test.backward()
    grad_norm = sum(p.grad.norm().item() ** 2 for p in geom_model.parameters() if p.grad is not None) ** 0.5
    print(f"    Geom backward OK! grad_norm={grad_norm:.4f}", flush=True)
    geom_model.zero_grad(set_to_none=True)

    # Verify chem policy GRPO backward
    adv_c = compute_pass_at_k_advantages(torch.randn(8, device=device), k=3)
    c_loss, c_stats = chem_pol.compute_grpo_loss(rollout, adv_c)
    c_loss.backward()
    print(f"    Chem backward OK! stats={c_stats}", flush=True)
    chem_mod.zero_grad(set_to_none=True)

    # 5. Benchmark Batched UMA-S evaluation + relaxation (both omat and odac)
    for task_name in ["omat", "odac"]:
        t2 = time.perf_counter()
        uma = UMAEvaluator(paths.uma_ckpt_path, paths.form_elem_refs_path, task_name=task_name, device=str(device), batch_size=16)
        res = uma.evaluate_batch(structs, relax_steps=20, fmax=0.1)
        dt = time.perf_counter() - t2
        valid_e = [r.formation_energy_ev_atom for r in res if r.valid]
        raw_e = [r.energy_per_atom_ev for r in res if r.valid]
        print(
            f"[5] UMA-S ({task_name}) 20-step batched FIRE on 16 MOFs: {dt:.2f}s ({dt/16:.2f}s/MOF) | "
            f"valid={len(valid_e)}/16 | E_form={np.mean(valid_e) if valid_e else float('nan'):.3f} eV/atom "
            f"(raw={np.mean(raw_e) if raw_e else float('nan'):.3f})",
            flush=True,
        )

    # 6. Benchmark parallel Zeo++
    t3 = time.perf_counter()
    zeo = ZeoEvaluator(paths.zeo_bin, num_workers=16)
    z_res = zeo.evaluate_batch([r.relaxed_structure if r.valid else None for r in res], compute_full=True)
    plds = [z.pld for z in z_res if z.valid]
    print(f"[6] Zeo++ full on 16 MOFs: {time.perf_counter()-t3:.2f}s | valid={len(plds)}/16 | PLDs={[round(x,2) for x in plds[:5]]}", flush=True)

    print("=== ALL SMOKE TESTS PASSED ===", flush=True)


if __name__ == "__main__":
    main()
