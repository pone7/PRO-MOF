"""Configuration dataclasses for PRO-MOF training, evaluation, and baselines."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


def default_project_root() -> str:
    """Resolve the repository root dynamically via PRO_MOF_ROOT or package location."""
    env_root = os.environ.get("PRO_MOF_ROOT")
    if env_root:
        return str(Path(env_root).expanduser().resolve())
    return str(Path(__file__).resolve().parents[2])


@dataclass
class PathsConfig:
    project_root: str = field(default_factory=default_project_root)
    mofflow2_repo: Optional[str] = None
    mofdiff_repo: Optional[str] = None
    sp_ckpt_dir: Optional[str] = None
    seq_cond_ckpt_dir: Optional[str] = None
    seq_uncond_ckpt_dir: Optional[str] = None
    uma_ckpt_path: Optional[str] = None
    form_elem_refs_path: Optional[str] = None
    metal_lib_path: Optional[str] = None
    vocab_path: Optional[str] = None
    train_seqs_path: Optional[str] = None
    val_seqs_path: Optional[str] = None
    train_lmdb_path: Optional[str] = None
    val_lmdb_path: Optional[str] = None
    zeo_bin: str = "network"
    output_dir: Optional[str] = None

    def __post_init__(self) -> None:
        r = Path(self.project_root).expanduser().resolve()
        self.project_root = str(r)
        defaults = {
            "mofflow2_repo": str(r / "references" / "MOFFlow-2"),
            "mofdiff_repo": str(r / "references" / "mofdiff"),
            "sp_ckpt_dir": str(r / "checkpoints" / "mofflow2" / "gen" / "sp_module"),
            "seq_cond_ckpt_dir": str(r / "checkpoints" / "mofflow2" / "gen" / "seq_module_conditional"),
            "seq_uncond_ckpt_dir": str(r / "checkpoints" / "mofflow2" / "gen" / "seq_module_unconditional"),
            "uma_ckpt_path": str(r / "checkpoints" / "uma" / "checkpoints" / "uma-s-1p1.pt"),
            "form_elem_refs_path": str(r / "checkpoints" / "uma" / "references" / "form_elem_refs.yaml"),
            "metal_lib_path": str(r / "data" / "mofflow2" / "metals" / "metal_lib_train.pkl"),
            "vocab_path": str(r / "data" / "mofflow2" / "seqs" / "vocab.json"),
            "train_seqs_path": str(r / "data" / "mofflow2" / "seqs" / "mof_sequence_train.json"),
            "val_seqs_path": str(r / "data" / "mofflow2" / "seqs" / "mof_sequence_val.json"),
            "train_lmdb_path": str(r / "data" / "mofflow2" / "lmdb" / "gen" / "MetalOxo_final_train.lmdb"),
            "val_lmdb_path": str(r / "data" / "mofflow2" / "lmdb" / "gen" / "MetalOxo_final_val.lmdb"),
            "output_dir": str(r / "outputs"),
        }
        for attr, val in defaults.items():
            if getattr(self, attr) is None:
                setattr(self, attr, val)


@dataclass
class HGRPOConfig:
    """Hyperparameters for PRO-MOF H-GRPO training."""

    # Task: "max_co2", "target_pld", "min_energy"
    task: str = "target_pld"
    seed: int = 42

    # General RL (Table 3)
    lr: float = 1e-5
    chem_lr: float = 1e-5
    weight_decay: float = 0.0
    kl_beta: float = 0.02
    chem_kl_beta: float = 0.02
    warmup_iters: int = 5000  # I_warmup (measured in UMA evaluations or steps; see warmup_unit)
    warmup_unit: str = "evals"  # "evals" or "steps"
    gamma: float = 0.99
    pass_k: int = 3  # 3 for Pass@3, 1 for Pass@1
    pass_k_binary_weight: float = 0.0

    # H-GRPO (Table 3)
    group_size: int = 16  # k = 16 3D structures per chemical sequence
    chem_batch_size: int = 8  # B chemical sequences per outer RL step
    clip_eps: float = 0.2
    adv_clip_max: float = 5.0
    max_grad_norm: float = 1.0
    num_inner_epochs: int = 1
    geom_mini_batch_size: int = 8

    # SDE Sampling (Table 3)
    sde_noise_a: float = 0.5
    rot_noise_scale: float = 0.35
    torsion_noise_scale: float = 0.35
    lattice_noise_scale: float = 0.5
    train_steps: int = 10
    eval_steps: int = 50
    min_t: float = 0.0

    # High-level chemical policy sampling
    use_conditional_seq: bool = False
    target_cond_value: float = 4.0
    seq_temperature: float = 1.0
    chem_top_p: float = 1.0
    seq_max_len: int = 256
    max_bbs: int = 20
    max_atoms: int = 200

    # Reward weights (Eq. 3)
    w_stability: float = 1.0
    w_property: float = 1.0
    e_min: float = -1.2
    use_uma: bool = True
    uma_task: str = "odac"
    uma_relax_steps: int = 12
    uma_eval_relax_steps: int = 30
    uma_fmax: float = 0.1

    # Task-specific targets and success thresholds
    target_pld: float = 6.0
    target_pld_tol: float = 0.2
    stability_energy_threshold: float = -0.165
    co2_stability_threshold: float = -0.30
    co2_success_threshold: float = 3.0
    min_energy_success_threshold: float = -0.544
    max_force_threshold: Optional[float] = None  # Optional fmax convergence filter (eV/A) for evaluation

    # Budget
    total_uma_budget: int = 10000
    eval_interval_evals: int = 1000
    eval_num_samples: int = 200
    num_cpu_workers: int = 20
    use_bf16: bool = True

    paths: PathsConfig = field(default_factory=PathsConfig)
    run_name: Optional[str] = None
