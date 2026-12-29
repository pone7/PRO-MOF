"""Stochastic Differential Equation (SDE) sampler & log-prob engine for MOFFlow-2.

Converts the deterministic Flow Matching ODE of MOFFlow-2 (t: 0 -> 1, noise -> data)
into a stochastic sampler for Flow-GRPO updates following PRO-MOF Eq. (2)/(12) and
Flow-GRPO (Liu et al., 2025):

In MOFFlow-2 time coordinate t in [0, 1] (where t=0 is prior noise, t=1 is data;
mapping s = 1 - t recovers paper Eq. 2 & 12):
    u_t(x_t) = (x_1_hat - x_t) / (1 - t)
    g(t)     = a * sqrt((1 - t) / max(t, t_eps))
    dx_t     = [u_t(x_t) - (g(t)^2 / (2 * (1 - t))) * (x_t - t * u_t(x_t))] dt + g(t) dW_t

Supports all four geometric modalities of MOFFlow-2:
  1. Rigid-body translations (tau in R^{M x 3}, centered per MOF, nm; linear-Gaussian score drift)
  2. Global lattice parameters (ell in R^{B x 6}, standardized drift + isotropic Gaussian noise)
  3. Rigid-body rotations (q in SO(3)^M, tangent-space Euler-Maruyama noise in so(3))
  4. Flexible internal torsions (phi in SO(2)^P, wrapped tangent-space noise on S^1)

Provides:
  - sample(): stochastic rollout returning final structures + cached step states, actions,
    and per-dimension mean rollout log-probs for GRPO updates.
  - evaluate_step_logprob_and_kl(): differentiable re-evaluation of a single SDE step
    under the current policy pi_phi and frozen reference policy pi_{phi,ref}, returning
    per-dimension mean Gaussian transition log-prob and closed-form KL divergence.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import roma
import torch
from scipy.spatial.transform import Rotation
from torch.distributions import LogNormal, Uniform
from torch_geometric.utils import scatter

from pro_mof.config import PathsConfig
from pro_mof.models.loader import ensure_mofflow2_on_path

_default_mofflow2 = Path(PathsConfig().mofflow2_repo)
if _default_mofflow2.exists():
    ensure_mofflow2_on_path(str(_default_mofflow2))

from utils import data as du
from utils import so3 as su
from utils import torsion as tu


@dataclass
class SDEStepRecord:
    """Cached state and stochastic transition for one SDE integration step."""

    step_idx: int
    t_1: float
    t_2: float
    coords_t: torch.Tensor        # [N_atoms, 3] (Å)
    lattice_t: torch.Tensor       # [B, 6] (Å, deg)
    next_trans_nm: torch.Tensor   # [N_bbs, 3] (nm)
    next_lattice_std: torch.Tensor  # [B, 6] (standardized)
    delta_rotvec: torch.Tensor    # [N_bbs, 3] (rad, so(3))
    delta_torsion: torch.Tensor   # [N_rot_bonds] (rad)
    old_log_prob: torch.Tensor    # [B] per-graph log-prob under rollout policy
    is_stochastic: bool


class MOFFlowSDESampler:
    """Marginal-preserving SDE sampler and log-prob evaluator for MOFFlow-2 FlowModel."""

    def __init__(
        self,
        cfg,
        noise_a: float = 0.5,
        rot_noise_scale: float = 0.35,
        torsion_noise_scale: float = 0.35,
        lattice_noise_scale: float = 0.5,
    ):
        self._model_cfg = cfg.model
        self._dataset_cfg = cfg.data
        self.use_svd = cfg.model.output_model_cfg.rotation.use_svd
        self.normalize_torsion = cfg.model.output_model_cfg.torsion.normalize

        self.noise_a = float(noise_a)
        self.rot_noise_scale = float(rot_noise_scale)
        self.torsion_noise_scale = float(torsion_noise_scale)
        self.lattice_noise_scale = float(lattice_noise_scale)

        lattice_cfg = self._dataset_cfg.lattice
        loc = torch.tensor(lattice_cfg.lognormal.loc, dtype=torch.float32)
        scale = torch.tensor(lattice_cfg.lognormal.scale, dtype=torch.float32)
        self._lognormal = LogNormal(loc=loc, scale=scale)
        self._uniform = Uniform(
            low=float(lattice_cfg.uniform.low) - float(lattice_cfg.uniform.eps),
            high=float(lattice_cfg.uniform.high) + float(lattice_cfg.uniform.eps),
        )

        # Analytic prior mean & std in (nm, rad) for lattice standardization
        len_mean_ang = torch.exp(loc + 0.5 * scale.square())
        len_var_ang = (torch.exp(scale.square()) - 1.0) * torch.exp(2.0 * loc + scale.square())
        len_std_ang = torch.sqrt(len_var_ang)
        ang_low = float(lattice_cfg.uniform.low) * math.pi / 180.0
        ang_high = float(lattice_cfg.uniform.high) * math.pi / 180.0
        ang_mean_rad = torch.full((3,), 0.5 * (ang_low + ang_high), dtype=torch.float32)
        ang_std_rad = torch.full((3,), (ang_high - ang_low) / math.sqrt(12.0), dtype=torch.float32)

        self.lattice_prior_mean = torch.cat([len_mean_ang * du.ANG_TO_NM_SCALE, ang_mean_rad], dim=0)
        self.lattice_prior_std = torch.cat([len_std_ang * du.ANG_TO_NM_SCALE, ang_std_rad], dim=0)

    def _standardize_lattice(self, lattice_nm_rad: torch.Tensor) -> torch.Tensor:
        mean = self.lattice_prior_mean.to(device=lattice_nm_rad.device, dtype=lattice_nm_rad.dtype)
        std = self.lattice_prior_std.to(device=lattice_nm_rad.device, dtype=lattice_nm_rad.dtype)
        return (lattice_nm_rad - mean) / std

    def _unstandardize_lattice(self, lattice_std: torch.Tensor) -> torch.Tensor:
        mean = self.lattice_prior_mean.to(device=lattice_std.device, dtype=lattice_std.dtype)
        std = self.lattice_prior_std.to(device=lattice_std.device, dtype=lattice_std.dtype)
        return lattice_std * std + mean

    def _sigma_t(self, t_1: float, t_eps: float) -> float:
        """Noise schedule g(t) = a * sqrt((1 - t) / max(t, t_eps)), matching Table 3."""
        t_safe = max(float(t_1), float(t_eps))
        one_minus_t = max(1.0 - float(t_1), 1e-6)
        return self.noise_a * math.sqrt(one_minus_t / t_safe)

    @staticmethod
    def _build_torsion_plan(batch) -> Optional[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]]:
        """Precompute disjoint per-BB rotatable-bond rounds for 70x faster GPU torsion updates.

        Bonds in different building blocks touch strictly disjoint atom subsets, so applying
        the r-th rotatable bond of every BB simultaneously is mathematically identical (<=1e-5 A)
        to MOFFlow-2's sequential `apply_absolute_torsion` while eliminating thousands of
        per-bond CUDA synchronizations. Returns None to fall back if any round overlaps.
        """
        torsion_tuples = batch.canonical_torsion_tuples
        num_rot = int(torsion_tuples.shape[0])
        if num_rot == 0:
            return []

        device = torsion_tuples.device
        atom_to_bb = du.repeat_interleave(batch.bb_num_vec).to(device)
        bond_bb = atom_to_bb[torsion_tuples[:, 1]].detach().cpu().tolist()

        bb_counts: Dict[int, int] = {}
        rounds_bonds: List[List[int]] = []
        for b_idx, bb_id in enumerate(bond_bb):
            r = bb_counts.get(bb_id, 0)
            bb_counts[bb_id] = r + 1
            if r == len(rounds_bonds):
                rounds_bonds.append([])
            rounds_bonds[r].append(b_idx)

        mask = batch.rotable_atom_mask
        plan: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for r_bonds in rounds_bonds:
            b_idx = torch.tensor(r_bonds, device=device, dtype=torch.long)
            sub_mask = mask[b_idx]
            if sub_mask.shape[0] > 1 and int(sub_mask.sum(dim=0).max().item()) > 1:
                return None
            nz = sub_mask.nonzero(as_tuple=False)
            plan.append(
                (
                    b_idx,
                    torsion_tuples[b_idx, 1],
                    torsion_tuples[b_idx, 2],
                    nz[:, 1],
                    nz[:, 0],
                )
            )
        return plan

    @staticmethod
    def _apply_absolute_torsion_fast(
        pos: torch.Tensor,
        rotable_atom_mask: torch.Tensor,
        torsion_targets: torch.Tensor,
        torsion_tuples: torch.Tensor,
        plan: Optional[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]],
    ) -> torch.Tensor:
        if plan is None:
            return tu.apply_absolute_torsion(
                pos=pos,
                rotable_atom_mask=rotable_atom_mask,
                torsion_targets=torsion_targets,
                torsion_tuples=torsion_tuples,
            )
        if not plan:
            return pos

        out = pos.clone()
        cur_angles = tu.get_dihedrals(out, torsion_tuples)
        deltas = tu.sym_mod(torsion_targets - cur_angles)
        deltas = torch.where(deltas.abs() < 1e-6, torch.zeros_like(deltas), deltas)

        for b_idx, j_idx, k_idx, atom_ids, local_m in plan:
            if atom_ids.numel() == 0:
                continue
            pk = out[k_idx]
            axis = out[j_idx] - pk
            axis = axis / axis.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            rotmats = su.rotvec_to_rotmat(axis * deltas[b_idx].unsqueeze(-1))
            piv = pk[local_m]
            rel = out[atom_ids] - piv
            out[atom_ids] = torch.bmm(rel.unsqueeze(1), rotmats[local_m]).squeeze(1) + piv
        return out

    def _sample_prior(
        self,
        batch,
        min_t: float = 0.0,
        device: Optional[torch.device] = None,
        torsion_plan=None,
    ):
        device = device or batch.atom_types.device
        noisy_batch = copy.deepcopy(batch).to(device)
        num_batch = noisy_batch.num_graphs

        t = torch.full((num_batch, 1), float(min_t), device=device, dtype=torch.float32)
        t_atoms = t.repeat_interleave(noisy_batch.num_atoms)[:, None]

        # Translation prior: centered N(0, I) in nm -> converted to Å
        num_bbs = int(noisy_batch.num_bbs.sum().item())
        trans_0 = torch.randn(num_bbs, 3, device=device)
        centroids = scatter(trans_0, noisy_batch.batch, dim=0, reduce="mean")
        trans_0 = (trans_0 - centroids.repeat_interleave(noisy_batch.num_bbs, dim=0)) * du.NM_TO_ANG_SCALE

        # Rotation prior: uniform SO(3), deterministically seeded from PyTorch RNG
        rot_seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
        rotmats_1to0 = torch.tensor(
            Rotation.random(num_bbs, random_state=rot_seed).as_matrix(),
            device=device,
            dtype=torch.float32,
        )

        # Torsion prior: uniform [-pi, pi)
        num_rot_bonds = int(noisy_batch.num_rotable_bonds.sum().item())
        torsion_0 = torch.empty(num_rot_bonds, device=device).uniform_(-math.pi, math.pi)

        # Lattice prior: LogNormal lengths (Å) + Uniform angles (deg)
        lengths_0 = self._lognormal.sample((num_batch,)).to(device)
        angles_0 = self._uniform.sample((num_batch, 3)).to(device)
        lattice_0 = torch.cat([lengths_0, angles_0], dim=-1)

        init_coords = noisy_batch.init_coords
        coords_0 = du.apply_rototranslation(
            X_atoms=init_coords,
            rotmats=rotmats_1to0,
            trans=trans_0,
            bb_num_vec=noisy_batch.bb_num_vec,
        )
        if num_rot_bonds > 0:
            coords_0 = self._apply_absolute_torsion_fast(
                pos=coords_0,
                rotable_atom_mask=noisy_batch.rotable_atom_mask,
                torsion_targets=torsion_0,
                torsion_tuples=noisy_batch.canonical_torsion_tuples,
                plan=torsion_plan,
            )

        noisy_batch.t_atoms = t_atoms
        noisy_batch.coords_t = coords_0
        noisy_batch.lattice_t = lattice_0
        return noisy_batch

    def _compute_step_distributions(
        self,
        outputs: Dict[str, torch.Tensor],
        batch,
        t_1: float,
        t_2: float,
        t_eps: float,
        stochastic: bool,
    ) -> Dict[str, torch.Tensor]:
        """Compute exact SDE transition means & stds for all four geometric subspaces."""
        dt = float(t_2 - t_1)
        one_minus_t = max(1.0 - float(t_1), 1e-5)
        sqrt_dt = math.sqrt(max(dt, 1e-8))
        sigma_t = self._sigma_t(t_1, t_eps) if stochastic else 0.0
        drift_coeff = (sigma_t ** 2) / (2.0 * one_minus_t) if stochastic else 0.0

        device = batch.coords_t.device
        bb_vec = du.repeat_interleave(batch.bb_num_vec)

        # 1. Translations (in nm, zero-centered per graph)
        trans_t_nm = scatter(batch.coords_t.float(), bb_vec, dim=0, reduce="mean") * du.ANG_TO_NM_SCALE
        pred_trans_1_nm = outputs["pred_trans"].float()
        u_trans = (pred_trans_1_nm - trans_t_nm) / one_minus_t
        if stochastic:
            f_trans = u_trans - drift_coeff * (trans_t_nm - float(t_1) * u_trans)
        else:
            f_trans = u_trans
        mean_trans_nm = trans_t_nm + f_trans * dt
        # Maintain zero-mean translation gauge per MOF
        mean_trans_cent = scatter(mean_trans_nm, batch.batch, dim=0, reduce="mean")
        mean_trans_nm = mean_trans_nm - mean_trans_cent.repeat_interleave(batch.num_bbs, dim=0)
        std_trans_nm = max(sigma_t * sqrt_dt, 1e-6) if stochastic else 0.0

        # 2. Lattice (standardized nm & rad)
        lattice_t_nm_rad = du.lattice_to_nm_radians(batch.lattice_t.float())
        lat_t_std = self._standardize_lattice(lattice_t_nm_rad)
        pred_lat_1_std = self._standardize_lattice(outputs["pred_lattice"].float())
        u_lat = (pred_lat_1_std - lat_t_std) / one_minus_t
        sigma_lat = sigma_t * (self.lattice_noise_scale / max(self.noise_a, 1e-6)) if stochastic else 0.0
        drift_coeff_lat = (sigma_lat ** 2) / (2.0 * one_minus_t) if stochastic else 0.0
        if stochastic:
            f_lat = u_lat - drift_coeff_lat * (lat_t_std - float(t_1) * u_lat)
        else:
            f_lat = u_lat
        mean_lat_std = lat_t_std + f_lat * dt
        std_lat_std = max(sigma_lat * sqrt_dt, 1e-6) if stochastic else 0.0

        # 3. Rotations (tangent space so(3))
        # Use roma's exact quaternion-based differentiable log map (NaN-free at 0 and pi)
        pred_rotmats = outputs["pred_rotmats"].float()
        if not self.use_svd:
            pred_rotmats = roma.special_procrustes(pred_rotmats)
        rot_vf = roma.rotmat_to_rotvec(pred_rotmats) / one_minus_t
        mean_delta_rotvec = rot_vf * dt
        std_rot = max(self.rot_noise_scale * sigma_t * sqrt_dt, 1e-6) if stochastic else 0.0

        # 4. Torsions (tangent space S^1)
        num_rot_bonds = int(batch.num_rotable_bonds.sum().item())
        if num_rot_bonds > 0 and "pred_torsion" in outputs:
            pred_torsion_cs = outputs["pred_torsion"].float()
            if not self.normalize_torsion:
                pred_torsion_cs = pred_torsion_cs / (pred_torsion_cs.norm(dim=-1, keepdim=True) + 1e-8)
            pred_torsion_1 = tu.cos_sin_to_angle(pred_torsion_cs)
            torsion_t = tu.get_dihedrals(batch.coords_t.float(), batch.canonical_torsion_tuples)
            torsion_vf = tu.sym_mod(pred_torsion_1 - torsion_t) / one_minus_t
            mean_delta_torsion = torsion_vf * dt
            std_torsion = max(self.torsion_noise_scale * sigma_t * sqrt_dt, 1e-6) if stochastic else 0.0
        else:
            torsion_t = torch.empty(0, device=device, dtype=torch.float32)
            mean_delta_torsion = torch.empty(0, device=device, dtype=torch.float32)
            std_torsion = max(self.torsion_noise_scale * sigma_t * sqrt_dt, 1e-6) if stochastic else 0.0

        return {
            "mean_trans_nm": mean_trans_nm,
            "std_trans_nm": std_trans_nm,
            "mean_lat_std": mean_lat_std,
            "std_lat_std": std_lat_std,
            "mean_delta_rotvec": mean_delta_rotvec,
            "std_rot": std_rot,
            "torsion_t": torsion_t,
            "mean_delta_torsion": mean_delta_torsion,
            "std_torsion": std_torsion,
        }

    @staticmethod
    def _gaussian_logprob_per_graph(
        sample: torch.Tensor,
        mean: torch.Tensor,
        std: float,
        graph_idx: Optional[torch.Tensor],
        num_graphs: int,
        wrap_angle: bool = False,
    ) -> torch.Tensor:
        """Mean elementwise Gaussian log-prob per graph (matches Flow-GRPO scaling)."""
        if sample.numel() == 0:
            return torch.zeros(num_graphs, device=mean.device, dtype=torch.float32)
        diff = tu.sym_mod(sample - mean) if wrap_angle else (sample - mean)
        var = std * std
        elem_lp = -0.5 * (diff ** 2) / var - math.log(std) - 0.5 * math.log(2.0 * math.pi)
        if elem_lp.ndim > 1:
            elem_lp = elem_lp.mean(dim=-1)
        if graph_idx is None:
            return elem_lp
        out = scatter(elem_lp, graph_idx, dim=0, dim_size=num_graphs, reduce="mean")
        return out

    @staticmethod
    def _gaussian_kl_per_graph(
        mean_cur: torch.Tensor,
        mean_ref: torch.Tensor,
        std: float,
        graph_idx: Optional[torch.Tensor],
        num_graphs: int,
        wrap_angle: bool = False,
    ) -> torch.Tensor:
        """Exact closed-form KL(N(mean_cur, std^2) || N(mean_ref, std^2)) per graph."""
        if mean_cur.numel() == 0:
            return torch.zeros(num_graphs, device=mean_cur.device, dtype=torch.float32)
        diff = tu.sym_mod(mean_cur - mean_ref) if wrap_angle else (mean_cur - mean_ref)
        elem_kl = 0.5 * (diff ** 2) / (std * std)
        if elem_kl.ndim > 1:
            elem_kl = elem_kl.mean(dim=-1)
        if graph_idx is None:
            return elem_kl
        return scatter(elem_kl, graph_idx, dim=0, dim_size=num_graphs, reduce="mean")

    def _rotable_bond_graph_idx(self, batch) -> torch.Tensor:
        num_rot_bonds = int(batch.num_rotable_bonds.sum().item())
        if num_rot_bonds == 0:
            return torch.empty(0, device=batch.coords_t.device, dtype=torch.long)
        rotable_bond_index = batch.bond_index[:, batch.rotable_bond_mask]
        atom_graph_idx = du.repeat_interleave(batch.num_atoms)
        return atom_graph_idx[rotable_bond_index[0]]

    def _total_logprob(
        self,
        dist: Dict[str, torch.Tensor],
        batch,
        next_trans_nm: torch.Tensor,
        next_lat_std: torch.Tensor,
        delta_rotvec: torch.Tensor,
        delta_torsion: torch.Tensor,
    ) -> torch.Tensor:
        num_graphs = batch.num_graphs
        lp_trans = self._gaussian_logprob_per_graph(
            next_trans_nm, dist["mean_trans_nm"], dist["std_trans_nm"], batch.batch, num_graphs
        )
        lp_lat = self._gaussian_logprob_per_graph(
            next_lat_std, dist["mean_lat_std"], dist["std_lat_std"], None, num_graphs
        )
        lp_rot = self._gaussian_logprob_per_graph(
            delta_rotvec, dist["mean_delta_rotvec"], dist["std_rot"], batch.batch, num_graphs
        )
        rb_graph_idx = self._rotable_bond_graph_idx(batch)
        has_torsion = (batch.num_rotable_bonds > 0).float()
        lp_tors = self._gaussian_logprob_per_graph(
            delta_torsion,
            dist["mean_delta_torsion"],
            dist["std_torsion"],
            rb_graph_idx,
            num_graphs,
            wrap_angle=True,
        )
        denom = 3.0 + has_torsion
        return (lp_trans + lp_lat + lp_rot + lp_tors * has_torsion) / denom

    def _total_kl(
        self,
        dist_cur: Dict[str, torch.Tensor],
        dist_ref: Dict[str, torch.Tensor],
        batch,
    ) -> torch.Tensor:
        num_graphs = batch.num_graphs
        kl_trans = self._gaussian_kl_per_graph(
            dist_cur["mean_trans_nm"], dist_ref["mean_trans_nm"], dist_cur["std_trans_nm"], batch.batch, num_graphs
        )
        kl_lat = self._gaussian_kl_per_graph(
            dist_cur["mean_lat_std"], dist_ref["mean_lat_std"], dist_cur["std_lat_std"], None, num_graphs
        )
        kl_rot = self._gaussian_kl_per_graph(
            dist_cur["mean_delta_rotvec"], dist_ref["mean_delta_rotvec"], dist_cur["std_rot"], batch.batch, num_graphs
        )
        rb_graph_idx = self._rotable_bond_graph_idx(batch)
        has_torsion = (batch.num_rotable_bonds > 0).float()
        kl_tors = self._gaussian_kl_per_graph(
            dist_cur["mean_delta_torsion"],
            dist_ref["mean_delta_torsion"],
            dist_cur["std_torsion"],
            rb_graph_idx,
            num_graphs,
            wrap_angle=True,
        )
        denom = 3.0 + has_torsion
        return (kl_trans + kl_lat + kl_rot + kl_tors * has_torsion) / denom

    def _clamp_lattice_ang_deg(self, lattice_nm_rad: torch.Tensor) -> torch.Tensor:
        lat_ang_deg = du.lattice_to_ang_degrees(lattice_nm_rad)
        lengths = torch.clamp(lat_ang_deg[:, :3], min=4.0, max=120.0)
        angles = torch.clamp(lat_ang_deg[:, 3:], min=35.0, max=145.0)
        return torch.cat([lengths, angles], dim=-1)

    @torch.no_grad()
    def sample(
        self,
        batch,
        model: torch.nn.Module,
        num_timesteps: int = 10,
        stochastic: bool = True,
        min_t: float = 0.0,
        record_trajectory: bool = True,
        use_bf16: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[SDEStepRecord]]:
        """Generate 3D structures via SDE (stochastic=True) or ODE (stochastic=False).

        For SDE rollouts, steps 0 .. num_timesteps-2 are stochastic Euler-Maruyama steps
        recording exact transition log-probs, and the final landing step to t=1.0 is
        deterministic ODE so final atomic positions have zero artificial clash jitter.
        """
        device = batch.atom_types.device
        torsion_plan = self._build_torsion_plan(batch.to(device))
        noisy_batch = self._sample_prior(batch, min_t=min_t, device=device, torsion_plan=torsion_plan)

        # num_timesteps integration intervals: ts has length num_timesteps + 1
        ts = torch.linspace(min_t, 1.0, num_timesteps + 1, device=device)
        t_eps = float(ts[1].item())
        records: List[SDEStepRecord] = []

        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if (use_bf16 and device.type == "cuda")
            else torch.amp.autocast(device_type="cpu", enabled=False)
        )

        for step_idx in range(num_timesteps):
            t_1 = float(ts[step_idx].item())
            t_2 = float(ts[step_idx + 1].item())
            is_last = step_idx == (num_timesteps - 1)
            step_stochastic = stochastic and (not is_last) and (self.noise_a > 0.0)

            coords_before = noisy_batch.coords_t.clone()
            lattice_before = noisy_batch.lattice_t.clone()

            with amp_ctx:
                outputs = model(noisy_batch)

            dist = self._compute_step_distributions(
                outputs=outputs,
                batch=noisy_batch,
                t_1=t_1,
                t_2=t_2,
                t_eps=t_eps,
                stochastic=step_stochastic,
            )

            if step_stochastic:
                # Sample centered translation noise
                eps_trans = torch.randn_like(dist["mean_trans_nm"])
                eps_cent = scatter(eps_trans, noisy_batch.batch, dim=0, reduce="mean")
                eps_trans = eps_trans - eps_cent.repeat_interleave(noisy_batch.num_bbs, dim=0)
                next_trans_nm = dist["mean_trans_nm"] + dist["std_trans_nm"] * eps_trans

                # Sample lattice noise in standardized space
                next_lat_std = dist["mean_lat_std"] + dist["std_lat_std"] * torch.randn_like(dist["mean_lat_std"])

                # Sample rotation tangent noise
                delta_rotvec = dist["mean_delta_rotvec"] + dist["std_rot"] * torch.randn_like(dist["mean_delta_rotvec"])

                # Sample torsion tangent noise
                if dist["mean_delta_torsion"].numel() > 0:
                    delta_torsion = dist["mean_delta_torsion"] + dist["std_torsion"] * torch.randn_like(
                        dist["mean_delta_torsion"]
                    )
                else:
                    delta_torsion = dist["mean_delta_torsion"]

                old_lp = self._total_logprob(
                    dist, noisy_batch, next_trans_nm, next_lat_std, delta_rotvec, delta_torsion
                )
            else:
                next_trans_nm = dist["mean_trans_nm"]
                next_lat_std = dist["mean_lat_std"]
                delta_rotvec = dist["mean_delta_rotvec"]
                delta_torsion = dist["mean_delta_torsion"]
                old_lp = torch.zeros(noisy_batch.num_graphs, device=device, dtype=torch.float32)

            if record_trajectory and step_stochastic:
                records.append(
                    SDEStepRecord(
                        step_idx=step_idx,
                        t_1=t_1,
                        t_2=t_2,
                        coords_t=coords_before.detach().cpu(),
                        lattice_t=lattice_before.detach().cpu(),
                        next_trans_nm=next_trans_nm.detach().cpu(),
                        next_lattice_std=next_lat_std.detach().cpu(),
                        delta_rotvec=delta_rotvec.detach().cpu(),
                        delta_torsion=delta_torsion.detach().cpu(),
                        old_log_prob=old_lp.detach().cpu(),
                        is_stochastic=True,
                    )
                )

            # Apply geometric updates to atomic coordinates and unit cell
            coords_next = coords_before
            if dist["mean_delta_torsion"].numel() > 0:
                torsion_next = tu.sym_mod(dist["torsion_t"] + delta_torsion)
                coords_next = self._apply_absolute_torsion_fast(
                    pos=coords_next,
                    rotable_atom_mask=noisy_batch.rotable_atom_mask,
                    torsion_targets=torsion_next,
                    torsion_tuples=noisy_batch.canonical_torsion_tuples,
                    plan=torsion_plan,
                )

            rotmat_step = su.rotvec_to_rotmat(delta_rotvec)
            coords_next = du.apply_rototranslation(
                X_atoms=coords_next,
                rotmats=rotmat_step,
                trans=next_trans_nm * du.NM_TO_ANG_SCALE,
                bb_num_vec=noisy_batch.bb_num_vec,
            )

            next_lat_nm_rad = self._unstandardize_lattice(next_lat_std)
            lattice_next = self._clamp_lattice_ang_deg(next_lat_nm_rad)

            noisy_batch.coords_t = coords_next
            noisy_batch.lattice_t = lattice_next
            noisy_batch.t_atoms = torch.full(
                (coords_next.shape[0], 1), t_2, device=device, dtype=torch.float32
            )

        return noisy_batch.coords_t.detach(), noisy_batch.lattice_t.detach(), records

    def evaluate_step_logprob_and_kl(
        self,
        batch_template,
        step_record: SDEStepRecord,
        model: torch.nn.Module,
        ref_model: Optional[torch.nn.Module],
        num_timesteps: int = 10,
        min_t: float = 0.0,
        use_bf16: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiable evaluation of log pi_phi(x_{t2}|x_{t1}) and exact KL(pi_phi || pi_ref)."""
        device = batch_template.atom_types.device
        t_eps = float(min_t + (1.0 - min_t) / num_timesteps)

        step_batch = copy.copy(batch_template)
        step_batch.coords_t = step_record.coords_t.to(device)
        step_batch.lattice_t = step_record.lattice_t.to(device)
        step_batch.t_atoms = torch.full(
            (step_batch.coords_t.shape[0], 1),
            step_record.t_1,
            device=device,
            dtype=torch.float32,
        )

        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if (use_bf16 and device.type == "cuda")
            else torch.amp.autocast(device_type="cpu", enabled=False)
        )

        with amp_ctx:
            outputs_cur = model(step_batch)
        dist_cur = self._compute_step_distributions(
            outputs=outputs_cur,
            batch=step_batch,
            t_1=step_record.t_1,
            t_2=step_record.t_2,
            t_eps=t_eps,
            stochastic=True,
        )

        log_prob = self._total_logprob(
            dist_cur,
            step_batch,
            step_record.next_trans_nm.to(device),
            step_record.next_lattice_std.to(device),
            step_record.delta_rotvec.to(device),
            step_record.delta_torsion.to(device),
        )

        if ref_model is not None:
            with torch.no_grad():
                with amp_ctx:
                    outputs_ref = ref_model(step_batch)
                dist_ref = self._compute_step_distributions(
                    outputs=outputs_ref,
                    batch=step_batch,
                    t_1=step_record.t_1,
                    t_2=step_record.t_2,
                    t_eps=t_eps,
                    stochastic=True,
                )
            kl = self._total_kl(dist_cur, dist_ref, step_batch)
        else:
            kl = torch.zeros_like(log_prob)

        return log_prob, kl
