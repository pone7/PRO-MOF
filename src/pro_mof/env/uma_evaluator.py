"""High-throughput GPU UMA-S Universal Atomistic Model evaluator & relaxer.

Loads Meta FAIRChem UMA-S (`uma-s-1p1`) and `form_elem_refs.yaml` to compute:
  1. Single-point & relaxed total potential energy E_UMA(S)
  2. Formation energy per atom:
         E_form(S) = (E_UMA(S) - sum_i E_ref(Z_i)) / N
  3. Batched GPU FIRE structural relaxation with automatic fallback to ASE FIRE.
  4. Fast geometric proxy mode (`use_uma=False`) for ablations.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml
from ase import Atoms
from ase.data import atomic_numbers
from ase.optimize import FIRE
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor


@dataclass
class UMAResult:
    valid: bool
    raw_energy_ev: float
    energy_per_atom_ev: float
    formation_energy_ev_atom: float
    max_force: float
    min_dist: float
    relaxed_structure: Optional[Structure]
    eval_time_sec: float


def compute_min_interatomic_distance(struct: Structure) -> float:
    """Fast minimum periodic interatomic distance (Å) for pre-screening overlaps."""
    try:
        dmat = struct.distance_matrix
        if dmat.shape[0] <= 1:
            return 0.0
        np.fill_diagonal(dmat, np.inf)
        return float(np.min(dmat))
    except Exception:
        return 0.0


def load_formation_refs(yaml_path: str, task_name: str = "omat") -> Dict[int, float]:
    """Parse FAIRChem `form_elem_refs.yaml` into {atomic_number: ref_energy_eV}."""
    p = Path(yaml_path)
    if not p.exists():
        return {}
    with open(p, "r") as f:
        data = yaml.safe_load(f)

    # Handle FAIRChem form_elem_refs.yaml schema: {"mp-ids": ..., "refs": {"omat": {...}, "odac": {...}}}
    candidates = []
    if isinstance(data, dict):
        root = data["refs"] if ("refs" in data and isinstance(data["refs"], dict)) else data
        if task_name in root and isinstance(root[task_name], dict):
            candidates.append(root[task_name])
        elif not any(k in root for k in ("omat", "odac", "omc", "oc20", "oc25", "omol")):
            candidates.append(root)

    for cand in candidates:
        # Look for nested dicts like {"elem_refs": ...} or direct symbol/Z mapping
        if "elem_refs" in cand and isinstance(cand["elem_refs"], dict):
            cand = cand["elem_refs"]
        parsed: Dict[int, float] = {}
        for k, v in cand.items():
            if isinstance(v, (int, float)):
                if isinstance(k, int):
                    parsed[int(k)] = float(v)
                elif isinstance(k, str):
                    if k.isdigit():
                        parsed[int(k)] = float(v)
                    elif k in atomic_numbers:
                        parsed[int(atomic_numbers[k])] = float(v)
        if len(parsed) >= 20:
            return parsed

    # Fallback: list indexed by atomic number
    if isinstance(data, list) and len(data) >= 80:
        return {z: float(val) for z, val in enumerate(data) if isinstance(val, (int, float))}
    return {}


class UMAEvaluator:
    """GPU-accelerated UMA-S evaluator supporting batched relaxation and formation energies."""

    def __init__(
        self,
        uma_ckpt_path: str,
        form_elem_refs_path: str,
        task_name: str = "omat",
        device: str = "cuda",
        use_uma: bool = True,
        batch_size: int = 16,
        min_dist_cutoff: float = 0.55,
    ):
        self.task_name = task_name
        self.device = device
        self.use_uma = use_uma
        self.batch_size = batch_size
        self.min_dist_cutoff = min_dist_cutoff
        self.total_evals = 0
        self.total_uma_time = 0.0

        self.elem_refs: Dict[int, float] = load_formation_refs(form_elem_refs_path, task_name=task_name)
        self.predictor = None
        self._atomic_data_cls = None
        self._collater_fn = None

        if self.use_uma:
            if not self.elem_refs:
                raise RuntimeError(
                    f"Failed to load elemental reference energies for UMA task '{task_name}' "
                    f"from '{form_elem_refs_path}'. Run scripts/download_assets.sh first."
                )
            self._init_uma(uma_ckpt_path)

    def _init_uma(self, uma_ckpt_path: str) -> None:
        from fairchem.core import pretrained_mlip
        from fairchem.core.datasets.atomic_data import AtomicData, atomicdata_list_to_batch
        from fairchem.core.units.mlip_unit.api.inference import inference_settings_default

        if torch.cuda.is_available():
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        # Start from exact default settings (preserves internal_graph_gen_version=2!)
        # Enable TF32 TensorCores and disable activation checkpointing recompute.
        inf_settings = inference_settings_default()
        inf_settings.tf32 = True
        inf_settings.activation_checkpointing = False

        ckpt = Path(uma_ckpt_path)
        if ckpt.exists():
            self.predictor = pretrained_mlip.load_predict_unit(
                str(ckpt), inference_settings=inf_settings, device=self.device
            )
        else:
            self.predictor = pretrained_mlip.get_predict_unit(
                "uma-s-1p1", inference_settings=inf_settings, device=self.device
            )

        self._atomic_data_cls = AtomicData
        self._collater_fn = atomicdata_list_to_batch

    def _ref_energy_sum(self, numbers: np.ndarray) -> Optional[float]:
        if not self.elem_refs:
            return None
        total = 0.0
        for z in numbers:
            zi = int(z)
            if zi not in self.elem_refs:
                return None
            total += self.elem_refs[zi]
        return total

    def _compute_formation_energy(self, total_energy: float, numbers: np.ndarray) -> float:
        n = max(len(numbers), 1)
        ref_sum = self._ref_energy_sum(numbers)
        if ref_sum is None:
            missing = sorted({int(z) for z in numbers if int(z) not in self.elem_refs})
            raise KeyError(
                f"Missing elemental reference energy for atomic numbers {missing} "
                f"under UMA task '{self.task_name}'."
            )
        return (total_energy - ref_sum) / n

    def _proxy_evaluate(self, struct: Optional[Structure]) -> UMAResult:
        """Fast steric/geometric proxy reward used ONLY for w/o UMA ablation (Table 2)."""
        t0 = time.perf_counter()
        if struct is None or len(struct) == 0:
            return UMAResult(False, 1e4, 10.0, 5.0, 100.0, 0.0, None, time.perf_counter() - t0)
        dmat = struct.distance_matrix.copy()
        np.fill_diagonal(dmat, np.inf)
        min_d = float(np.min(dmat))
        # Soft Lennard-Jones-like steric overlap proxy (in eV/atom scale)
        clash = np.maximum(0.0, 1.0 - dmat) ** 2
        overlap_pen = float(np.sum(clash)) / max(len(struct), 1)
        # Density proxy (typical stable MOFs: 0.4 - 1.6 g/cm^3)
        density = float(struct.density)
        dens_pen = 0.3 * ((density - 0.9) ** 2)
        proxy_e = -0.3 + 2.0 * overlap_pen + dens_pen
        dt = time.perf_counter() - t0
        return UMAResult(
            valid=(min_d >= self.min_dist_cutoff),
            raw_energy_ev=proxy_e * len(struct),
            energy_per_atom_ev=proxy_e,
            formation_energy_ev_atom=proxy_e,
            max_force=0.0,
            min_dist=min_d,
            relaxed_structure=struct,
            eval_time_sec=dt,
        )

    def _predict_batch_energy_forces(self, atoms_list: List[Atoms]) -> Tuple[np.ndarray, List[np.ndarray]]:
        """Run ONE batched GPU forward+force pass of UMA-S with automatic OOM halving."""
        if not atoms_list:
            return np.empty(0, dtype=np.float64), []
        try:
            data_list = []
            for atoms in atoms_list:
                atoms.info.setdefault("charge", 0)
                atoms.info.setdefault("spin", 1)
                d = self._atomic_data_cls.from_ase(
                    atoms,
                    task_name=self.task_name,
                    r_edges=False,
                    radius=6.0,
                    max_neigh=300,
                )
                data_list.append(d)

            batch = self._collater_fn(data_list)
            preds = self.predictor.predict(batch)
            energies = preds["energy"].detach().cpu().numpy().reshape(-1).copy()
            forces_flat = preds["forces"].detach().cpu().numpy().copy()
            del preds, batch, data_list

            forces_list: List[np.ndarray] = []
            offset = 0
            for atoms in atoms_list:
                n = len(atoms)
                forces_list.append(forces_flat[offset : offset + n].copy())
                offset += n
            return energies, forces_list
        except torch.cuda.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if len(atoms_list) == 1:
                # Single pathological ultra-dense structure: mark non-finite cleanly
                n = len(atoms_list[0])
                return np.array([np.nan], dtype=np.float64), [np.full((n, 3), np.nan, dtype=np.float64)]
            mid = len(atoms_list) // 2
            e1, f1 = self._predict_batch_energy_forces(atoms_list[:mid])
            e2, f2 = self._predict_batch_energy_forces(atoms_list[mid:])
            return np.concatenate([e1, e2]), f1 + f2

    def _iter_atom_budget_chunks(self, indices: List[int], work: List[Atoms], max_atoms: int = 1800) -> List[List[int]]:
        """Pack active systems into GPU sub-batches bounded by BOTH MOF count and total atom count."""
        max_mofs = min(self.batch_size, 16)
        chunks: List[List[int]] = []
        cur: List[int] = []
        cur_atoms = 0
        for idx in indices:
            n_at = len(work[idx])
            if cur and (len(cur) >= max_mofs or cur_atoms + n_at > max_atoms):
                chunks.append(cur)
                cur = []
                cur_atoms = 0
            cur.append(idx)
            cur_atoms += n_at
        if cur:
            chunks.append(cur)
        return chunks

    def _batched_fire_relax(
        self,
        atoms_list: List[Atoms],
        max_steps: int = 20,
        fmax: float = 0.1,
        max_step_ang: float = 0.15,
    ) -> Tuple[List[Atoms], np.ndarray, np.ndarray]:
        """Batched GPU FIRE optimizer relaxing all structures in `atoms_list` simultaneously."""
        n_sys = len(atoms_list)
        work = [a.copy() for a in atoms_list]

        # Per-system FIRE state
        velocities = [np.zeros((len(a), 3), dtype=np.float64) for a in work]
        dt_arr = np.full(n_sys, 0.1, dtype=np.float64)
        alpha_arr = np.full(n_sys, 0.1, dtype=np.float64)
        n_pos = np.zeros(n_sys, dtype=np.int32)
        active = np.ones(n_sys, dtype=bool)

        energies = np.full(n_sys, np.nan, dtype=np.float64)
        max_forces = np.full(n_sys, np.inf, dtype=np.float64)

        dt_max = 1.0
        n_min = 5
        f_inc = 1.1
        f_dec = 0.5
        alpha_start = 0.1
        f_alpha = 0.99

        for step in range(max_steps + 1):
            active_idx = np.where(active)[0].tolist()
            if not active_idx:
                break

            # Evaluate in atom-budget-bounded GPU sub-batches
            cur_forces: Dict[int, np.ndarray] = {}
            for sub_idx in self._iter_atom_budget_chunks(active_idx, work, max_atoms=1800):
                sub_atoms = [work[i] for i in sub_idx]
                sub_e, sub_f = self._predict_batch_energy_forces(sub_atoms)
                for k, orig_i in enumerate(sub_idx):
                    energies[orig_i] = float(sub_e[k])
                    f_arr = sub_f[k]
                    cur_forces[orig_i] = f_arr
                    f_norm = float(np.max(np.linalg.norm(f_arr, axis=1))) if len(f_arr) > 0 else 0.0
                    max_forces[orig_i] = f_norm
                    if (not np.isfinite(energies[orig_i])) or (not np.isfinite(f_norm)) or (f_norm <= fmax):
                        active[orig_i] = False

            if step == max_steps:
                break

            # FIRE coordinate step on remaining active systems
            for i in active_idx:
                if not active[i]:
                    continue
                f = cur_forces[i]
                v = velocities[i]
                # Clip huge forces on unrelaxed OOD structures to prevent explosion
                f_norms = np.linalg.norm(f, axis=1, keepdims=True)
                f_safe = np.where(f_norms > 50.0, f * (50.0 / (f_norms + 1e-8)), f)

                vf = float(np.sum(v * f_safe))
                if vf > 0.0:
                    f_mag = math.sqrt(float(np.sum(f_safe * f_safe))) + 1e-12
                    v_mag = math.sqrt(float(np.sum(v * v)))
                    v = (1.0 - alpha_arr[i]) * v + alpha_arr[i] * (f_safe / f_mag) * v_mag
                    if n_pos[i] > n_min:
                        dt_arr[i] = min(dt_arr[i] * f_inc, dt_max)
                        alpha_arr[i] *= f_alpha
                    n_pos[i] += 1
                else:
                    v = np.zeros_like(v)
                    dt_arr[i] *= f_dec
                    alpha_arr[i] = alpha_start
                    n_pos[i] = 0

                v = v + dt_arr[i] * f_safe
                dr = dt_arr[i] * v
                dr_norms = np.linalg.norm(dr, axis=1, keepdims=True)
                max_dr = float(np.max(dr_norms)) if len(dr_norms) > 0 else 0.0
                if max_dr > max_step_ang:
                    dr = dr * (max_step_ang / (max_dr + 1e-12))

                pos = work[i].get_positions() + dr
                work[i].set_positions(pos)
                work[i].wrap()
                velocities[i] = v

        return work, energies, max_forces

    def evaluate_batch(
        self,
        structures: List[Optional[Structure]],
        relax_steps: int = 20,
        fmax: float = 0.1,
    ) -> List[UMAResult]:
        """Evaluate (and optionally relax) a batch of pymatgen Structures with UMA-S."""
        t_start = time.perf_counter()
        n = len(structures)
        results: List[Optional[UMAResult]] = [None] * n

        if not self.use_uma:
            return [self._proxy_evaluate(s) for s in structures]

        valid_indices: List[int] = []
        valid_atoms: List[Atoms] = []
        min_dists: Dict[int, float] = {}

        for idx, struct in enumerate(structures):
            if struct is None or len(struct) == 0:
                results[idx] = UMAResult(False, 1e4, 10.0, 5.0, 100.0, 0.0, None, 0.0)
                continue
            md = compute_min_interatomic_distance(struct)
            min_dists[idx] = md
            # Reject catastrophic overlaps (<0.20 Å) or collapsed ultra-dense cells (>4.5 g/cm^3;
            # real MOFs are 0.2-2.5 g/cm^3) before UMA radius-graph edge explosion.
            if md < 0.20 or struct.volume < 50.0 or struct.volume > 2e5 or float(struct.density) > 4.5:
                results[idx] = UMAResult(False, 1e4, 10.0, 5.0, 100.0, md, struct, 0.0)
                continue
            atoms = AseAtomsAdaptor.get_atoms(struct)
            atoms.set_pbc([True, True, True])
            valid_indices.append(idx)
            valid_atoms.append(atoms)

        if valid_atoms:
            try:
                if relax_steps > 0:
                    relaxed_atoms, energies, max_forces = self._batched_fire_relax(
                        valid_atoms, max_steps=relax_steps, fmax=fmax
                    )
                else:
                    relaxed_atoms = valid_atoms
                    energies_list, max_forces_list = [], []
                    for sub_idx in self._iter_atom_budget_chunks(list(range(len(valid_atoms))), valid_atoms, max_atoms=1800):
                        sub_e, sub_f = self._predict_batch_energy_forces([valid_atoms[i] for i in sub_idx])
                        energies_list.append(sub_e)
                        for fa in sub_f:
                            max_forces_list.append(float(np.max(np.linalg.norm(fa, axis=1))) if len(fa) > 0 else 0.0)
                    energies = np.concatenate(energies_list)
                    max_forces = np.array(max_forces_list)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                elapsed = time.perf_counter() - t_start
                self.total_uma_time += elapsed
                self.total_evals += len(valid_atoms)
                per_item_t = elapsed / max(len(valid_atoms), 1)

                for k, orig_idx in enumerate(valid_indices):
                    e_tot = float(energies[k])
                    mf = float(max_forces[k])
                    ra = relaxed_atoms[k]
                    nums = ra.get_atomic_numbers()
                    if not np.isfinite(e_tot) or not np.isfinite(mf):
                        results[orig_idx] = UMAResult(False, 1e4, 10.0, 5.0, 100.0, min_dists[orig_idx], None, per_item_t)
                        continue
                    rel_struct = AseAtomsAdaptor.get_structure(ra)
                    rel_md = compute_min_interatomic_distance(rel_struct)
                    e_atom = e_tot / max(len(nums), 1)
                    try:
                        e_form = self._compute_formation_energy(e_tot, nums)
                    except KeyError:
                        results[orig_idx] = UMAResult(False, e_tot, e_atom, 5.0, mf, rel_md, None, per_item_t)
                        continue
                    # Clamp extreme OOD formation energy spikes cleanly
                    e_form_clamped = float(np.clip(e_form, -8.0, 10.0))
                    is_ok = (rel_md >= self.min_dist_cutoff) and (e_form_clamped < 4.0)
                    results[orig_idx] = UMAResult(
                        valid=is_ok,
                        raw_energy_ev=e_tot,
                        energy_per_atom_ev=e_atom,
                        formation_energy_ev_atom=e_form_clamped,
                        max_force=mf,
                        min_dist=rel_md,
                        relaxed_structure=rel_struct,
                        eval_time_sec=per_item_t,
                    )
            except Exception as exc:
                # Fallback: evaluate individually with ASE FAIRChemCalculator
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                from fairchem.core import FAIRChemCalculator

                print(f"[UMAEvaluator] Batched predict failed ({exc}); falling back to per-structure ASE.", flush=True)
                for k, orig_idx in enumerate(valid_indices):
                    t0 = time.perf_counter()
                    try:
                        a = valid_atoms[k].copy()
                        a.info.setdefault("charge", 0)
                        a.info.setdefault("spin", 1)
                        a.calc = FAIRChemCalculator(self.predictor, task_name=self.task_name)
                        if relax_steps > 0:
                            opt = FIRE(a, logfile=None)
                            opt.run(fmax=fmax, steps=relax_steps)
                        e_tot = float(a.get_potential_energy())
                        f_arr = a.get_forces()
                        mf = float(np.max(np.linalg.norm(f_arr, axis=1)))
                        rel_struct = AseAtomsAdaptor.get_structure(a)
                        rel_md = compute_min_interatomic_distance(rel_struct)
                        nums = a.get_atomic_numbers()
                        e_form = float(np.clip(self._compute_formation_energy(e_tot, nums), -8.0, 10.0))
                        dt = time.perf_counter() - t0
                        self.total_uma_time += dt
                        self.total_evals += 1
                        results[orig_idx] = UMAResult(
                            valid=(rel_md >= self.min_dist_cutoff and e_form < 4.0),
                            raw_energy_ev=e_tot,
                            energy_per_atom_ev=e_tot / max(len(nums), 1),
                            formation_energy_ev_atom=e_form,
                            max_force=mf,
                            min_dist=rel_md,
                            relaxed_structure=rel_struct,
                            eval_time_sec=dt,
                        )
                    except Exception:
                        dt = time.perf_counter() - t0
                        results[orig_idx] = UMAResult(False, 1e4, 10.0, 5.0, 100.0, min_dists[orig_idx], None, dt)

        return [r for r in results]  # type: ignore
