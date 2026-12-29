"""MOF validity, novelty, uniqueness, Tanimoto diversity, and topology diversity metrics.

Implements MOF validity, novelty, uniqueness, Tanimoto diversity, and structural metrics.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
try:
    from rdkit.Chem import rdFingerprintGenerator
    _MORGAN_GEN_CACHE = {}
except Exception:
    rdFingerprintGenerator = None
    _MORGAN_GEN_CACHE = {}

RDLogger.DisableLog("rdApp.*")


EXPECTED_MOFCHECKER_VALUES = {
    "has_carbon": True,
    "has_hydrogen": True,
    "has_atomic_overlaps": False,
    "has_overcoordinated_c": False,
    "has_overcoordinated_n": False,
    "has_overcoordinated_h": False,
    "has_undercoordinated_c": False,
    "has_undercoordinated_n": False,
    "has_undercoordinated_rare_earth": False,
    "has_metal": True,
    "has_lone_molecule": False,
    "has_high_charges": False,
    "is_porous": True,
    "has_suspicicious_terminal_oxo": False,
    "has_undercoordinated_alkali_alkaline": False,
    "has_geometrically_exposed_metal": False,
}


def normalize_seq_key(seq: str) -> str:
    return (
        seq.replace("<BOS>", "")
        .replace("<EOS>", "")
        .replace("<PAD>", "")
        .replace(" ", "")
        .strip()
    )


def load_train_sequence_set(train_seqs_path: str) -> Set[str]:
    p = Path(train_seqs_path)
    if not p.exists():
        raise FileNotFoundError(
            f"Training sequence file not found at '{train_seqs_path}'. "
            "Run scripts/download_assets.sh so novelty is computed against the real training set."
        )
    with open(p, "r") as f:
        raw = json.load(f)
    out = set()
    vals = raw.values() if isinstance(raw, dict) else raw
    for item in vals:
        s = item["seq"] if isinstance(item, dict) else str(item)
        out.add(normalize_seq_key(s))
    return out


def sequence_to_fingerprint(seq: str, radius: int = 2, n_bits: int = 1024):
    """Compute combined Morgan fingerprint for a MOF building-block SMILES sequence."""
    norm = normalize_seq_key(seq)
    if "<SEP>" not in norm:
        return None
    metal_part, org_part = norm.split("<SEP>", 1)
    # Build combined molecule from organic linkers + metal tokens for chemical fingerprint
    org_smis = [s for s in org_part.split(".") if s]
    combined = None
    for smi in org_smis:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        if rdFingerprintGenerator is not None:
            key = (radius, n_bits)
            if key not in _MORGAN_GEN_CACHE:
                _MORGAN_GEN_CACHE[key] = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
            fp = _MORGAN_GEN_CACHE[key].GetFingerprint(mol)
        else:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        combined = fp if combined is None else (combined | fp)
    # Fold metal cluster identity deterministically into fingerprint bits
    if combined is not None and metal_part:
        m_hash = int(hashlib.sha256(metal_part.encode("utf-8")).hexdigest(), 16) % n_bits
        combined.SetBit(m_hash)
    return combined


def compute_tanimoto_diversity(
    sequences: List[str],
    max_pairs_sample: int = 500,
    seed: int = 42,
) -> float:
    """Average pairwise Tanimoto distance (1 - TanimotoSimilarity) across MOFs.

    Directly implements Section 5.1 & Table 2 Diversity metric.
    """
    fps = [sequence_to_fingerprint(s) for s in sequences]
    fps = [fp for fp in fps if fp is not None]
    n = len(fps)
    if n < 2:
        return 0.0

    if n > max_pairs_sample:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_pairs_sample, replace=False)
        fps = [fps[i] for i in idx]
        n = len(fps)

    dist_sum = 0.0
    count = 0
    for i in range(n - 1):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :])
        dist_sum += sum(1.0 - s for s in sims)
        count += len(sims)
    return float(dist_sum / max(count, 1))


def _mofchecker_worker(cif_str: str) -> Tuple[bool, str]:
    if not cif_str:
        return False, "empty"
    warnings.filterwarnings("ignore")
    try:
        import pymatgen.analysis.local_env as _le
        if not hasattr(_le, "BrunnerNN_relative") and hasattr(_le, "BrunnerNNRelative"):
            _le.BrunnerNN_relative = _le.BrunnerNNRelative
        from mofchecker import MOFChecker

        struct = Structure.from_str(cif_str, fmt="cif")
        checker = MOFChecker(struct)
        desc = checker.get_mof_descriptors()
        for k, exp in EXPECTED_MOFCHECKER_VALUES.items():
            if desc.get(k) != exp:
                return False, k
        return True, "ok"
    except Exception as e:
        return False, str(e)[:80]


def evaluate_mofchecker_batch(
    structures: List[Optional[Structure]],
    num_workers: int = 32,
) -> List[Tuple[bool, str]]:
    cif_strs = []
    for s in structures:
        if s is None or len(s) == 0:
            cif_strs.append("")
        else:
            try:
                cif_strs.append(str(CifWriter(s)))
            except Exception:
                cif_strs.append("")
    if len(cif_strs) <= 2 or num_workers <= 1:
        return [_mofchecker_worker(c) for c in cif_strs]
    with ProcessPoolExecutor(max_workers=min(num_workers, len(cif_strs))) as ex:
        return list(ex.map(_mofchecker_worker, cif_strs))


def compute_topology_and_diversity_summary(
    records: List[dict],
    train_seqs: Set[str],
    train_topos: Optional[Set[str]] = None,
    top_n: int = 1000,
) -> Dict[str, float]:
    """Compute structural/Voronoi-porosity diversity summary over top-`top_n` stable candidates."""
    stable = [r for r in records if r.get("is_stable", False)]
    stable.sort(key=lambda x: x.get("reward", -1e9), reverse=True)
    selected = stable[:top_n]

    if not selected:
        return {
            "num_selected": 0,
            "tanimoto_diversity": 0.0,
            "unique_topologies": 0,
            "novel_topologies": 0,
            "unique_bb_combinations": 0,
            "pld_std": 0.0,
            "novelty_rate": 0.0,
            "uniqueness_rate": 0.0,
        }

    seqs = [r.get("seq", "") for r in selected]
    norm_seqs = [normalize_seq_key(s) for s in seqs if s]
    unique_bb = set(norm_seqs)
    novel_seqs = [s for s in norm_seqs if s not in train_seqs]

    topos = [r.get("topology_sig", "") for r in selected if r.get("topology_sig", "")]
    unique_topos = set(topos)
    if train_topos is not None:
        novel_topos = unique_topos - train_topos
    else:
        novel_topos = set()

    plds = [float(r["pld"]) for r in selected if r.get("pld") is not None and r["pld"] > 0]
    pld_std = float(np.std(plds)) if len(plds) > 1 else 0.0

    tanimoto = compute_tanimoto_diversity(seqs)

    return {
        "num_selected": len(selected),
        "tanimoto_diversity": tanimoto,
        "unique_topologies": len(unique_topos),
        "novel_topologies": len(novel_topos),
        "unique_bb_combinations": len(unique_bb),
        "pld_std": pld_std,
        "novelty_rate": float(len(novel_seqs) / max(len(norm_seqs), 1)),
        "uniqueness_rate": float(len(unique_bb) / max(len(norm_seqs), 1)),
    }
