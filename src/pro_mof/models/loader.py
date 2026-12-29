"""Loaders for pretrained MOFFlow-2 sequence and structure prediction checkpoints."""

from __future__ import annotations

import copy
import glob
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import torch
from omegaconf import OmegaConf

from pro_mof.config import PathsConfig


def ensure_mofflow2_on_path(mofflow2_repo: str) -> None:
    repo = str(Path(mofflow2_repo).resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)
    # Register `eval` resolver used by MOFFlow-2 Hydra configs
    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", lambda expr: eval(expr))


def _find_ckpt_file(ckpt_dir: str) -> Path:
    d = Path(ckpt_dir)
    if d.is_file():
        return d
    candidates = []
    for pat in ["*.ckpt", "*.pt", "**/*.ckpt", "**/*.pt"]:
        candidates.extend(sorted(d.glob(pat)))
    # Filter out non-checkpoint artifacts if any
    candidates = [c for c in candidates if c.is_file() and c.stat().st_size > 1_000_000]
    if not candidates:
        raise FileNotFoundError(f"No checkpoint (.ckpt/.pt) found inside {ckpt_dir}")
    # Prefer epoch/last checkpoint
    for c in candidates:
        if "last" in c.name or "epoch" in c.name or "ckpt" in c.name:
            return c
    return candidates[0]


def load_pretrained_geom_model(
    paths: PathsConfig,
    device: torch.device,
    load_ref: bool = True,
    ckpt_override: Optional[str] = None,
):
    """Load pretrained MOFFlow-2 structure prediction FlowModule (+ optional frozen ref)."""
    ensure_mofflow2_on_path(paths.mofflow2_repo)
    os.environ.setdefault("PROJECT_ROOT", paths.mofflow2_repo)

    from models.flow_module import FlowModule

    ckpt_dir = Path(paths.sp_ckpt_dir)
    cfg_path = ckpt_dir / "config.yaml"
    cfg = OmegaConf.load(cfg_path)
    OmegaConf.set_struct(cfg, False)

    ckpt_file = Path(ckpt_override) if ckpt_override else _find_ckpt_file(str(ckpt_dir))

    # Load weights robustly (supports both Lightning checkpoints and raw state_dicts)
    raw = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    module = FlowModule(cfg)
    if isinstance(raw, dict) and "state_dict" in raw:
        missing, unexpected = module.load_state_dict(raw["state_dict"], strict=False)
    elif isinstance(raw, dict) and "model" in raw:
        missing, unexpected = module.model.load_state_dict(raw["model"], strict=False)
    else:
        missing, unexpected = module.load_state_dict(raw, strict=False)

    if missing:
        print(f"[loader] FlowModule missing keys ({len(missing)}): {missing[:5]}", flush=True)
    if unexpected:
        print(f"[loader] FlowModule unexpected keys ({len(unexpected)}): {unexpected[:5]}", flush=True)

    module = module.to(device)
    model = module.model

    ref_model = None
    if load_ref:
        ref_model = copy.deepcopy(model).to(device)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    return model, ref_model, cfg


def load_pretrained_chem_model(
    paths: PathsConfig,
    device: torch.device,
    conditional: bool = False,
    load_ref: bool = True,
    ckpt_override: Optional[str] = None,
):
    """Load pretrained MOFFlow-2 MOFSequenceModule (+ optional frozen ref) and tokenizer."""
    ensure_mofflow2_on_path(paths.mofflow2_repo)
    os.environ.setdefault("PROJECT_ROOT", paths.mofflow2_repo)

    from data.tokenizer import SmilesTokenizer
    from models.seq_module import MOFSequenceModule

    tokenizer = SmilesTokenizer()
    tokenizer.load_vocab(paths.vocab_path)

    ckpt_dir = Path(paths.seq_cond_ckpt_dir if conditional else paths.seq_uncond_ckpt_dir)
    cfg_path = ckpt_dir / "config.yaml"
    cfg = OmegaConf.load(cfg_path)
    OmegaConf.set_struct(cfg, False)
    cfg.data.vocab_path = paths.vocab_path

    ckpt_file = Path(ckpt_override) if ckpt_override else _find_ckpt_file(str(ckpt_dir))
    raw = torch.load(ckpt_file, map_location="cpu", weights_only=False)

    module = MOFSequenceModule(cfg, tokenizer)
    if isinstance(raw, dict) and "state_dict" in raw:
        missing, unexpected = module.load_state_dict(raw["state_dict"], strict=False)
    else:
        missing, unexpected = module.load_state_dict(raw, strict=False)

    if missing:
        print(f"[loader] MOFSequenceModule missing keys ({len(missing)}): {missing[:5]}", flush=True)
    if unexpected:
        print(f"[loader] MOFSequenceModule unexpected keys ({len(unexpected)}): {unexpected[:5]}", flush=True)

    module = module.to(device)

    ref_module = None
    if load_ref:
        ref_module = copy.deepcopy(module).to(device)
        ref_module.eval()
        for p in ref_module.parameters():
            p.requires_grad_(False)

    return module, ref_module, tokenizer, cfg
