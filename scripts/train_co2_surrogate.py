"""Train BW-DB CO2 working capacity predictor and compute reference MOF statistics.

Reads BW-DB LMDBs (`MetalOxo_final_train.lmdb`, `MetalOxo_final_val.lmdb`) and sequence JSONs,
computes parallel Zeo++ descriptors and UMA-S reference formation energies, and saves the
`CO2WorkingCapacityPredictor`.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Optional

import lmdb
import numpy as np
import torch
from pymatgen.core import Lattice, Structure

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pro_mof.config import PathsConfig
from pro_mof.env.co2_evaluator import CO2WorkingCapacityPredictor, featurize_mof_for_co2
from pro_mof.env.uma_evaluator import UMAEvaluator
from pro_mof.env.zeo_evaluator import ZeoEvaluator


def _decode_lmdb_item(key_str: str, v: bytes, seq_entry) -> Optional[tuple]:
    try:
        item = pickle.loads(v)
    except Exception:
        return None
    if not isinstance(item, dict):
        return None

    seq_str = seq_entry["seq"] if isinstance(seq_entry, dict) else str(seq_entry)
    prop = seq_entry.get("prop") if isinstance(seq_entry, dict) else None
    if prop is None and isinstance(item.get("prop_dict"), dict):
        prop = item["prop_dict"].get("working_capacity_vacuum_swing [mmol/g]")
    if prop is None or not np.isfinite(float(prop)):
        return None

    coords = item.get("gt_coords")
    if coords is None:
        mc = item.get("matched_coords")
        coords = mc[-1] if isinstance(mc, (list, tuple)) else mc
    atom_types = item.get("atom_types")
    lattice = item.get("lattice_1")
    if lattice is None:
        lattice = item.get("cell_1")
    if coords is None or atom_types is None or lattice is None:
        return None

    coords_np = coords.detach().cpu().numpy() if hasattr(coords, "detach") else np.asarray(coords, dtype=np.float64)
    z_np = (atom_types.detach().cpu().numpy() if hasattr(atom_types, "detach") else np.asarray(atom_types, dtype=np.int64)).astype(int).tolist()
    lat_np = (lattice.detach().cpu().numpy() if hasattr(lattice, "detach") else np.asarray(lattice, dtype=np.float64)).reshape(-1)
    if len(lat_np) == 6:
        lat_obj = Lattice.from_parameters(*lat_np.tolist())
    elif len(lat_np) == 9:
        lat_obj = Lattice(lat_np.reshape(3, 3))
    else:
        return None

    try:
        s = Structure(lat_obj, z_np, coords_np, coords_are_cartesian=True)
        return s, seq_str, float(prop), str(key_str)
    except Exception:
        return None


def load_lmdb_records(
    lmdb_path: str,
    seq_json_path: str,
    limit: int = 5000,
    balanced: bool = False,
    seed: int = 42,
):
    with open(seq_json_path, "r") as f:
        seq_map = json.load(f)

    env = lmdb.open(
        lmdb_path,
        subdir=False,
        readonly=True,
        lock=False,
        readahead=False,
        meminit=False,
    )

    structs, seqs, targets, names = [], [], [], []
    with env.begin() as txn:
        if balanced:
            rng = np.random.default_rng(seed)
            ge3, ge2, rest = [], [], []
            for k_str, entry in seq_map.items():
                p = entry.get("prop") if isinstance(entry, dict) else None
                if p is None or not np.isfinite(float(p)):
                    continue
                pf = float(p)
                if pf >= 3.0:
                    ge3.append(k_str)
                elif pf >= 2.0:
                    ge2.append(k_str)
                else:
                    rest.append(k_str)
            rng.shuffle(ge2)
            rng.shuffle(rest)
            n_ge2 = min(len(ge2), 1500)
            n_rest = max(1000, limit - len(ge3) - n_ge2)
            selected_keys = ge3 + ge2[:n_ge2] + rest[:n_rest]
            for k_str in selected_keys:
                v = txn.get(str(k_str).encode("ascii"))
                if v is None:
                    continue
                dec = _decode_lmdb_item(k_str, v, seq_map[k_str])
                if dec is not None:
                    structs.append(dec[0])
                    seqs.append(dec[1])
                    targets.append(dec[2])
                    names.append(dec[3])
        else:
            cursor = txn.cursor()
            for k, v in cursor:
                if len(structs) >= limit:
                    break
                key_str = k.decode("ascii", errors="ignore")
                seq_entry = seq_map.get(key_str)
                if seq_entry is None:
                    continue
                dec = _decode_lmdb_item(key_str, v, seq_entry)
                if dec is not None:
                    structs.append(dec[0])
                    seqs.append(dec[1])
                    targets.append(dec[2])
                    names.append(dec[3])
    env.close()
    return structs, seqs, np.array(targets, dtype=np.float32), names


def main():
    paths = PathsConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_limit", type=int, default=7000)
    parser.add_argument("--val_limit", type=int, default=2000)
    parser.add_argument("--uma_ref_limit", type=int, default=1000)
    parser.add_argument("--num_cpus", type=int, default=20)
    parser.add_argument("--uma_task", type=str, default="odac")
    parser.add_argument("--skip_uma_ref", action="store_true")
    parser.add_argument("--out_dir", type=str, default=str(Path(paths.output_dir) / "reference_assets"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"[Prep] Loading BW-DB train (limit={args.train_limit}) & val (limit={args.val_limit})...", flush=True)
    tr_structs, tr_seqs, tr_y, tr_names = load_lmdb_records(
        paths.train_lmdb_path, paths.train_seqs_path, limit=args.train_limit, balanced=True
    )
    va_structs, va_seqs, va_y, va_names = load_lmdb_records(
        paths.val_lmdb_path, paths.val_seqs_path, limit=args.val_limit, balanced=False
    )
    print(
        f"[Prep] Loaded train={len(tr_structs)} (max_y={tr_y.max():.3f}, >=3.0: {(tr_y>=3.0).sum()}), "
        f"val={len(va_structs)} (max_y={va_y.max():.3f}) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    zeo = ZeoEvaluator(paths.zeo_bin, num_workers=args.num_cpus, sa_samples=300)
    print("[Prep] Computing Zeo++ features on train split...", flush=True)
    tr_zeo = zeo.evaluate_batch(tr_structs, compute_full=True)
    print("[Prep] Computing Zeo++ features on val split...", flush=True)
    va_zeo = zeo.evaluate_batch(va_structs, compute_full=True)

    if not args.skip_uma_ref:
        # Save training Voronoi-porosity signatures for novelty checks
        train_topos = sorted({z.topology_sig for z in tr_zeo if z.valid and z.topology_sig})
        with open(out_dir / "train_topologies.json", "w") as f:
            json.dump(train_topos, f)
        print(f"[Prep] Collected {len(train_topos)} unique training topology signatures.", flush=True)

    # Build feature matrices and fit CO2 working capacity predictor
    X_tr = np.stack([featurize_mof_for_co2(s, z, q) for s, z, q in zip(tr_structs, tr_zeo, tr_seqs)])
    X_va = np.stack([featurize_mof_for_co2(s, z, q) for s, z, q in zip(va_structs, va_zeo, va_seqs)])

    predictor = CO2WorkingCapacityPredictor()
    metrics = predictor.fit(X_tr, tr_y, X_va, va_y)
    predictor.save(str(out_dir / "co2_predictor.pkl"))
    print(f"[Prep] CO2 predictor trained: {json.dumps(metrics, indent=2)}", flush=True)

    if args.skip_uma_ref:
        return

    # Compute UMA-S reference formation energies on BW-DB validation MOFs
    print(f"[Prep] Computing UMA-S ({args.uma_task}) formation energies on {args.uma_ref_limit} real MOFs...", flush=True)
    uma = UMAEvaluator(
        paths.uma_ckpt_path,
        paths.form_elem_refs_path,
        task_name=args.uma_task,
        device="cuda" if torch.cuda.is_available() else "cpu",
        use_uma=True,
        batch_size=32,
    )
    ref_structs = va_structs[: args.uma_ref_limit]
    ref_y = va_y[: args.uma_ref_limit]
    ref_zeo = va_zeo[: args.uma_ref_limit]
    ref_uma = uma.evaluate_batch(ref_structs, relax_steps=10, fmax=0.1)

    ref_records = []
    for name, u, z, co2 in zip(va_names[: args.uma_ref_limit], ref_uma, ref_zeo, ref_y):
        ref_records.append(
            {
                "name": name,
                "uma_valid": bool(u.valid),
                "formation_energy": float(u.formation_energy_ev_atom),
                "energy_per_atom": float(u.energy_per_atom_ev),
                "pld": float(z.pld) if z.valid else 0.0,
                "lcd": float(z.lcd) if z.valid else 0.0,
                "co2_working_capacity": float(co2),
            }
        )
    with open(out_dir / "real_mofs_uma_reference.json", "w") as f:
        json.dump(ref_records, f)

    valid_e = [r["formation_energy"] for r in ref_records if r["uma_valid"]]
    print(
        f"[Prep] Real MOFs UMA formation energy (n={len(valid_e)}): "
        f"mean={np.mean(valid_e):.3f}, median={np.median(valid_e):.3f}, "
        f"p10={np.percentile(valid_e, 10):.3f}, p90={np.percentile(valid_e, 90):.3f} eV/atom",
        flush=True,
    )


if __name__ == "__main__":
    main()
