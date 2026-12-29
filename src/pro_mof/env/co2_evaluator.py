"""CO2 working capacity evaluator (BW-DB calibrated physics+ML predictor + optional RASPA2 GCMC).

Provides:
  1. `CO2WorkingCapacityPredictor`: HistGradientBoostingRegressor ensemble trained on
     ground-truth BW-DB `working_capacity_vacuum_swing [mmol/g]` labels using Zeo++
     pore geometry + MOF chemical/composition/fingerprint descriptors. Fast (<1 ms/MOF)
     for closed-loop online RL with high validation R^2 against RASPA2 GCMC.
  2. `train_co2_predictor_from_mofflow2_data()` (via `scripts/train_co2_surrogate.py`): Builds
     and saves the calibrated model directly from MOFFlow-2's `MetalOxo_final_train.lmdb` &
     `mof_sequence_train.json`, reporting held-out validation R^2 and MAE on `MetalOxo_final_val.lmdb`.
  3. Classical UFF/TraPPE RASPA2 vacuum-swing GCMC verification is provided separately in
     `scripts/run_raspa_gcmc.py`.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from pymatgen.core import Structure
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, AllChem
try:
    from rdkit.Chem import rdFingerprintGenerator
    _CO2_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=32)
except Exception:
    _CO2_MORGAN_GEN = None

RDLogger.DisableLog("rdApp.*")

from pro_mof.env.zeo_evaluator import ZeoResult


# Key elements in BW-DB MOFs
_ELEM_LIST = [1, 6, 7, 8, 9, 15, 16, 17, 35, 53, 22, 23, 24, 25, 26, 27, 28, 29, 30, 40, 42, 48, 56, 57, 64]
_METAL_Z = {21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 39, 40, 41, 42, 44, 45, 46, 47, 48, 49, 56, 57, 58, 63, 64, 72, 73, 74, 78, 79, 80, 82, 83, 12, 13, 20, 31, 38}


def featurize_mof_for_co2(
    struct: Optional[Structure],
    zeo: Optional[ZeoResult],
    seq_str: Optional[str] = None,
) -> np.ndarray:
    """Build a fixed-length physics + chemistry descriptor vector for CO2 capacity prediction."""
    n_elem = len(_ELEM_LIST)
    # 10 geometric/Zeo++ features + n_elem atomic fractions + 8 chemistry/structural summary features + 32 hashed FP bits
    dim = 10 + n_elem + 8 + 32
    feat = np.zeros(dim, dtype=np.float32)
    if struct is None or len(struct) == 0:
        return feat

    # 1. Zeo++ pore features (indices 0..9)
    if zeo is not None and zeo.valid:
        feat[0] = float(zeo.pld)
        feat[1] = float(zeo.lcd)
        feat[2] = float(zeo.gravimetric_sa)
        feat[3] = float(zeo.volumetric_sa)
        feat[4] = float(zeo.density)
        feat[5] = float(zeo.void_fraction)
        feat[6] = float(zeo.accessible_volume) / max(float(zeo.unitcell_volume), 1.0)
        feat[7] = float(zeo.lcd - zeo.pld)
        feat[8] = float(zeo.pld / max(zeo.lcd, 1e-3))
        feat[9] = float(zeo.gravimetric_sa * zeo.void_fraction)
    else:
        feat[4] = float(struct.density)

    # 2. Atomic composition fractions
    z_list = [int(site.specie.Z) for site in struct.sites]
    n_atoms = max(len(z_list), 1)
    z_counts: Dict[int, int] = {}
    metal_count = 0
    polar_count = 0  # N, O, F, Cl, S
    for z in z_list:
        z_counts[z] = z_counts.get(z, 0) + 1
        if z in _METAL_Z:
            metal_count += 1
        if z in (7, 8, 9, 16, 17):
            polar_count += 1

    off = 10
    for idx, z in enumerate(_ELEM_LIST):
        feat[off + idx] = z_counts.get(z, 0) / n_atoms
    off += n_elem

    # 3. Structural & chemical summary
    vol = float(struct.volume)
    dens = float(struct.density)
    feat[off + 0] = n_atoms / max(vol, 1.0)  # atomic number density
    feat[off + 1] = metal_count / n_atoms
    feat[off + 2] = polar_count / n_atoms
    feat[off + 3] = (z_counts.get(7, 0) + z_counts.get(8, 0)) / max(z_counts.get(6, 0), 1)  # (N+O)/C polarity ratio
    feat[off + 4] = float(np.log1p(max(vol, 0.0)))
    feat[off + 5] = dens
    feat[off + 6] = float(np.mean(struct.lattice.abc))
    feat[off + 7] = float(np.std(struct.lattice.abc))
    off += 8

    # 4. Folded 32-bit Morgan fingerprint of organic linkers (if seq provided)
    if seq_str and "<SEP>" in seq_str:
        org_part = seq_str.split("<SEP>", 1)[1].replace("<EOS>", "").replace("<PAD>", "").strip()
        fp_acc = np.zeros(32, dtype=np.float32)
        n_ok = 0
        for smi in org_part.split("."):
            if not smi:
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                bv = _CO2_MORGAN_GEN.GetFingerprint(mol) if _CO2_MORGAN_GEN is not None else AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=32)
                arr = np.frombuffer(bv.ToBitString().encode("ascii"), dtype=np.uint8) - ord("0")
                fp_acc += arr.astype(np.float32)
                n_ok += 1
        if n_ok > 0:
            feat[off : off + 32] = fp_acc / n_ok

    return feat


class CO2WorkingCapacityPredictor:
    """Calibrated CO2 vacuum-swing working capacity predictor (mmol/g) trained on BW-DB."""

    def __init__(self, model_path: Optional[str] = None):
        self.model = None
        self.metrics: Dict[str, float] = {}
        if model_path:
            p = Path(model_path)
            if not p.exists():
                raise FileNotFoundError(
                    f"CO2 predictor file not found at '{model_path}'. "
                    "Download promof_co2_predictor.tar.gz or run scripts/train_co2_surrogate.py first."
                )
            self.load(str(p))

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            payload = pickle.load(f)
        self.model = payload["model"]
        self.metrics = payload.get("metrics", {})

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "metrics": self.metrics}, f)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> Dict[str, float]:
        from sklearn.ensemble import HistGradientBoostingRegressor, VotingRegressor
        from sklearn.metrics import mean_absolute_error, r2_score
        from sklearn.neural_network import MLPRegressor
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import RobustScaler

        gbdt = HistGradientBoostingRegressor(
            max_iter=600,
            max_depth=8,
            learning_rate=0.05,
            min_samples_leaf=5,
            l2_regularization=0.5,
            random_state=42,
        )
        mlp = Pipeline(
            [
                ("scaler", RobustScaler()),
                (
                    "mlp",
                    MLPRegressor(
                        hidden_layer_sizes=(128, 64),
                        activation="relu",
                        alpha=1e-3,
                        learning_rate_init=1e-3,
                        max_iter=250,
                        early_stopping=True,
                        random_state=42,
                    ),
                ),
            ]
        )
        model = VotingRegressor([("gbdt", gbdt), ("mlp", mlp)], weights=[0.7, 0.3])
        model.fit(X_train, y_train)
        pred_val = np.clip(model.predict(X_val), 0.0, 12.0)
        pred_tr = np.clip(model.predict(X_train), 0.0, 12.0)
        hi_mask = y_val >= 2.0
        tail_mae = float(mean_absolute_error(y_val[hi_mask], pred_val[hi_mask])) if hi_mask.any() else 0.0
        self.model = model
        self.metrics = {
            "train_r2": float(r2_score(y_train, pred_tr)),
            "train_mae": float(mean_absolute_error(y_train, pred_tr)),
            "val_r2": float(r2_score(y_val, pred_val)),
            "val_mae": float(mean_absolute_error(y_val, pred_val)),
            "val_tail_ge2_mae": tail_mae,
            "train_max_y": float(np.max(y_train)),
            "train_max_pred": float(np.max(pred_tr)),
            "val_max_y": float(np.max(y_val)),
            "val_max_pred": float(np.max(pred_val)),
            "n_train": int(len(y_train)),
            "n_val": int(len(y_val)),
        }
        return self.metrics

    def predict_batch(
        self,
        structures: List[Optional[Structure]],
        zeo_results: List[ZeoResult],
        sequences: Optional[List[str]] = None,
    ) -> np.ndarray:
        n = len(structures)
        preds = np.zeros(n, dtype=np.float32)
        valid_idx = []
        feats = []
        for i in range(n):
            s = structures[i]
            z = zeo_results[i]
            if s is None or (z is not None and not z.valid) or (z is not None and z.pld < 2.4):
                # Non-porous or invalid structures cannot adsorb CO2 (CO2 kinetic diameter ~3.3 Å)
                preds[i] = 0.0
                continue
            seq = sequences[i] if sequences is not None else None
            feats.append(featurize_mof_for_co2(s, z, seq))
            valid_idx.append(i)

        if valid_idx:
            if self.model is None:
                raise RuntimeError(
                    "CO2WorkingCapacityPredictor has no trained/loaded model. "
                    "Load co2_predictor.pkl or call .fit() before predict_batch()."
                )
            X = np.stack(feats, axis=0)
            y_hat = np.clip(self.model.predict(X), 0.0, 12.0)
            for k, idx in enumerate(valid_idx):
                preds[idx] = float(y_hat[k])
        return preds
