"""Parallel RASPA2 Vacuum-Swing GCMC Evaluator (CO2/N2 @ 298K -> 363K).

Runs vacuum-swing CO2 working capacity simulations using RASPA2 (UFF + TraPPE + Ewald)
with periodic MEPO-ML (DFT-REPEAT) partial atomic charges (default) or OpenBabel QEq:
  - Adsorption:  298 K, 1 bar, 0.15 CO2 : 0.85 N2 mixture -> q_ads (mol/kg framework)
  - Desorption:  363 K, 0.1 bar, pure CO2                  -> q_des (mol/kg framework)
  - Working Capacity: WC = q_ads - q_des [mol/kg framework]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from pymatgen.core import Structure

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pro_mof.config import PathsConfig


def _detect_raspa_env() -> str:
    env_dir = os.environ.get("RASPA_ENV")
    if env_dir:
        return env_dir
    sim_bin = shutil.which("simulate")
    if sim_bin:
        return str(Path(sim_bin).resolve().parents[1])
    return sys.prefix


RASPA_ENV = _detect_raspa_env()
RASPA_BIN = os.environ.get("RASPA_BIN", f"{RASPA_ENV}/bin/simulate")
RASPA_PY = os.environ.get("RASPA_PY", f"{RASPA_ENV}/bin/python")
RASPA_CIF_DIR = os.environ.get("RASPA_CIF_DIR", f"{RASPA_ENV}/share/raspa/structures/cif")


def _detect_mepo_ml_dir(explicit: Optional[str] = None) -> Optional[Path]:
    """Locate Woo Lab MEPO-ML directory containing `mepoml.py` and `mepoml_model.pt`."""
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    env_dir = os.environ.get("MEPO_ML_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    repo_root = Path(__file__).resolve().parents[1]
    candidates.extend(
        [
            repo_root / "tools" / "MEPO-ML",
            repo_root.parent / "PRO-MOF" / "tools" / "MEPO-ML",
        ]
    )
    for c in candidates:
        if (c / "mepoml.py").exists() and (c / "mepoml_model.pt").exists():
            return c
    return None


def _batch_charge_mepo_ml(
    records: List[dict],
    mepo_ml_dir: Path,
    work_dir: Path,
) -> Dict[int, Path]:
    """Batch-assign periodic MEPO-ML (DFT-REPEAT) partial charges and normalize CIF charge tag."""
    in_dir = work_dir / "mepo_in"
    out_dir = work_dir / "mepo_out"
    shutil.rmtree(in_dir, ignore_errors=True)
    shutil.rmtree(out_dir, ignore_errors=True)
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    id_by_stem: Dict[str, int] = {}
    for rec in records:
        cid = int(rec["id"])
        src = Path(rec["cif_path"])
        if not src.exists():
            continue
        stem = f"cand_{cid:06d}"
        shutil.copy(src, in_dir / f"{stem}.cif")
        id_by_stem[stem] = cid

    if not id_by_stem:
        return {}

    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(mepo_ml_dir / "mepoml.py"), "--src", str(in_dir), "--dst", str(out_dir)],
        cwd=str(mepo_ml_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "")[-400:]
        raise RuntimeError(f"MEPO-ML failed (rc={proc.returncode}): {err}")

    charged_map: Dict[int, Path] = {}
    for fp in sorted(out_dir.glob("*.cif")):
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        if "_atom_type_partial_charge" in txt:
            txt = txt.replace("_atom_type_partial_charge", "_atom_site_charge")
            fp.write_text(txt, encoding="utf-8")
        stem = fp.stem.replace("_mepoml", "")
        if stem in id_by_stem:
            charged_map[id_by_stem[stem]] = fp
    print(
        f"[MEPO-ML] Charged {len(charged_map)}/{len(id_by_stem)} CIFs in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return charged_map


def _extract_cif_charge_stats(cif_path: Path) -> Tuple[float, float]:
    """Return (q_rms, q_max_abs) from a CIF containing `_atom_site_charge`."""
    qs: List[float] = []
    cols: List[str] = []
    in_loop = False
    for line in cif_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        st = line.strip()
        if st.startswith("_atom_site_"):
            cols.append(st)
            in_loop = True
        elif in_loop and st and not st.startswith("_") and not st.startswith("loop_"):
            if "_atom_site_charge" in cols:
                ci = cols.index("_atom_site_charge")
                parts = st.split()
                if len(parts) > ci:
                    try:
                        qs.append(float(parts[ci]))
                    except Exception:
                        pass
        elif in_loop and (not st or st.startswith("loop_")):
            if qs:
                break
    if not qs:
        return 0.0, 0.0
    return float(np.sqrt(np.mean(np.square(qs)))), float(max(abs(x) for x in qs))


def compute_exact_unit_cells(
    cif_path: Path, cutoff: float = 12.0
) -> Tuple[Tuple[int, int, int], Tuple[float, float, float], Tuple[float, float, float]]:
    """Compute exact triclinic perpendicular cell widths and supercell replication factors."""
    struct = Structure.from_file(str(cif_path))
    mat = struct.lattice.matrix
    a_vec, b_vec, c_vec = mat[0], mat[1], mat[2]
    vol = abs(float(struct.volume))
    if vol < 10.0:
        raise ValueError(f"Collapsed cell volume={vol:.2f} A^3")

    perp_a = vol / max(float(np.linalg.norm(np.cross(b_vec, c_vec))), 1e-8)
    perp_b = vol / max(float(np.linalg.norm(np.cross(c_vec, a_vec))), 1e-8)
    perp_c = vol / max(float(np.linalg.norm(np.cross(a_vec, b_vec))), 1e-8)
    perps = (perp_a, perp_b, perp_c)

    if min(perps) < 2.0:
        raise ValueError(f"Degenerate perpendicular width {min(perps):.2f} A < 2.0 A")

    min_req = 2.0 * cutoff
    ucs = tuple(max(1, int(math.ceil(min_req / p))) for p in perps)
    super_widths = (ucs[0] * perp_a, ucs[1] * perp_b, ucs[2] * perp_c)

    if min(super_widths) < min_req - 1e-6:
        raise ValueError(
            f"Supercell width {min(super_widths):.3f} A < {min_req:.3f} A"
        )
    return ucs, perps, super_widths


def _prepare_charged_cif(src_cif: Path, dst_cif: Path) -> Tuple[bool, str]:
    """Assign neutralized OpenBabel QEq partial charges on the 1x1x1 unit cell."""
    code = f"""
from openbabel import pybel
mol = next(pybel.readfile("cif", {str(src_cif)!r}))
mol.calccharges("qeq")
charges = [float(a.partialcharge) for a in mol.atoms]
if not charges:
    raise RuntimeError("No atoms in CIF")
mean_q = sum(charges) / len(charges)
charges = [max(-4.0, min(4.0, q - mean_q)) for q in charges]
mean_q2 = sum(charges) / len(charges)
charges = [q - mean_q2 for q in charges]

lines = open({str(src_cif)!r}).read().splitlines()
out = []
in_site = False
idx = 0
for line in lines:
    out.append(line)
    st = line.strip()
    if st == "_atom_site_occupancy":
        out.append(" _atom_site_charge")
        in_site = True
    elif in_site and st and not st.startswith("_") and not st.startswith("loop_"):
        if idx < len(charges):
            out[-1] = line + f"  {{charges[idx]:.6f}}"
            idx += 1
if idx != len(charges):
    raise RuntimeError(f"Charge count mismatch: wrote {{idx}} vs {{len(charges)}}")
open({str(dst_cif)!r}, "w").write("\\n".join(out) + "\\n")
"""
    try:
        proc = subprocess.run(
            [RASPA_PY, "-c", code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=45,
        )
        if proc.returncode != 0 or not dst_cif.exists():
            err = proc.stderr.decode("utf-8", errors="ignore").strip()[-200:]
            return False, f"qeq_rc_{proc.returncode}: {err}"
        return True, "ok"
    except subprocess.TimeoutExpired:
        return False, "qeq_timeout"
    except Exception as e:
        return False, f"qeq_exc: {str(e)[:120]}"


def _parse_raspa_loadings(
    out_dir: Path, has_n2: bool
) -> Tuple[Optional[float], Optional[float], Optional[float], str]:
    data_files = list((out_dir / "Output" / "System_0").glob("*.data"))
    if not data_files:
        return None, None, None, "no_output_data_file"
    txt = data_files[0].read_text(errors="ignore")
    m_sec = re.search(r"Number of molecules:\n=+.*", txt, re.DOTALL)
    if not m_sec:
        return None, None, None, "no_loading_section"
    sec = m_sec.group(0)

    def _get_comp(name: str) -> Tuple[Optional[float], Optional[float]]:
        m_c = re.search(rf"Component \d+ \[{name}\].*?(?=Component \d+ \[|\Z)", sec, re.DOTALL)
        if not m_c:
            return None, None
        m_v = re.search(
            r"Average loading absolute \[mol/kg framework\]\s+([0-9.eE+-]+)\s+\+/-\s+([0-9.eE+-]+)",
            m_c.group(0),
        )
        if m_v:
            return float(m_v.group(1)), float(m_v.group(2))
        m_v2 = re.search(r"Average loading absolute \[mol/kg framework\]\s+([0-9.eE+-]+)", m_c.group(0))
        return (float(m_v2.group(1)), None) if m_v2 else (None, None)

    co2, co2_err = _get_comp("CO2")
    n2, _ = _get_comp("N2") if has_n2 else (None, None)
    if co2 is None:
        return None, None, None, "parse_co2_failed"
    return co2, n2, co2_err, "ok"


def _run_raspa_state(
    framework_name: str,
    unit_cells: Tuple[int, int, int],
    temperature: float,
    pressure: float,
    has_n2: bool,
    init_cycles: int,
    prod_cycles: int,
    cutoff: float,
    workdir: Path,
    timeout_s: int = 600,
) -> Tuple[Optional[float], Optional[float], Optional[float], str]:
    workdir.mkdir(parents=True, exist_ok=True)
    comp_block = (
        """
Component 0 MoleculeName             CO2
            MoleculeDefinition       TraPPE
            MolFraction              0.15
            TranslationProbability   0.5
            RotationProbability      0.5
            ReinsertionProbability   0.5
            SwapProbability          1.0
            CreateNumberOfMolecules  0

Component 1 MoleculeName             N2
            MoleculeDefinition       TraPPE
            MolFraction              0.85
            TranslationProbability   0.5
            RotationProbability      0.5
            ReinsertionProbability   0.5
            SwapProbability          1.0
            CreateNumberOfMolecules  0
"""
        if has_n2
        else """
Component 0 MoleculeName             CO2
            MoleculeDefinition       TraPPE
            MolFraction              1.0
            TranslationProbability   0.5
            RotationProbability      0.5
            ReinsertionProbability   0.5
            SwapProbability          1.0
            CreateNumberOfMolecules  0
"""
    )
    sim_input = f"""SimulationType                MonteCarlo
NumberOfCycles                {prod_cycles}
NumberOfInitializationCycles  {init_cycles}
PrintEvery                    {max(prod_cycles // 2, 1)}

Forcefield                    UFF
UseChargesFromCIFFile         yes
CutOffVDW                     {cutoff:.1f}
CutOffChargeCharge            {cutoff:.1f}
ChargeMethod                  Ewald
EwaldPrecision                1e-5

Framework                     0
FrameworkName                 {framework_name}
UnitCells                     {unit_cells[0]} {unit_cells[1]} {unit_cells[2]}
HeliumVoidFraction            1.0
ExternalTemperature           {temperature}
ExternalPressure              {pressure}
{comp_block}
"""
    (workdir / "simulation.input").write_text(sim_input)
    env = os.environ.copy()
    env["RASPA_DIR"] = RASPA_ENV
    try:
        proc = subprocess.run(
            [RASPA_BIN, "simulation.input"],
            cwd=str(workdir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="ignore").strip()[-160:]
            return None, None, None, f"raspa_rc_{proc.returncode}: {err}"
        return _parse_raspa_loadings(workdir, has_n2=has_n2)
    except subprocess.TimeoutExpired:
        return None, None, None, f"raspa_timeout_{timeout_s}s"
    except Exception as e:
        return None, None, None, f"raspa_exc: {str(e)[:120]}"


def _eval_one_candidate(task_args: Tuple[dict, int, int, float, int, int, str, Optional[str]]) -> dict:
    rec, init_cycles, prod_cycles, cutoff, timeout_s, max_supercell_atoms, charge_method, precharged_cif = task_args
    cif_path = Path(rec["cif_path"])
    t0 = time.perf_counter()
    out = dict(rec)
    out["gcmc_valid"] = False
    out["gcmc_status"] = "init"
    out["gcmc_error"] = ""
    if not cif_path.exists():
        out["gcmc_status"] = "missing_cif"
        out["gcmc_error"] = str(cif_path)
        return out

    uid = f"pmof_{os.getpid()}_{rec.get('id', 0)}_{int(time.time() * 1000) % 100000}"
    staged_cif = Path(RASPA_CIF_DIR) / f"{uid}.cif"
    tmp_base = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
    tmp_root = Path(tempfile.mkdtemp(prefix=f"raspa_{uid}_", dir=tmp_base))
    try:
        # 1. Exact triclinic perpendicular widths and supercell replication
        try:
            ucs, perps, super_widths = compute_exact_unit_cells(cif_path, cutoff=cutoff)
            struct_n_atoms = len(Structure.from_file(str(cif_path)))
            supercell_atoms = struct_n_atoms * ucs[0] * ucs[1] * ucs[2]
        except Exception as e:
            out["gcmc_status"] = "cell_geometry_invalid"
            out["gcmc_error"] = str(e)[:200]
            out["gcmc_time_s"] = float(time.perf_counter() - t0)
            return out

        out["gcmc_unit_cells"] = list(ucs)
        out["gcmc_perp_widths_A"] = [round(x, 3) for x in perps]
        out["gcmc_supercell_widths_A"] = [round(x, 3) for x in super_widths]
        out["gcmc_min_supercell_width_A"] = round(min(super_widths), 3)
        out["gcmc_supercell_atoms"] = int(supercell_atoms)

        if max_supercell_atoms > 0 and supercell_atoms > max_supercell_atoms:
            out["gcmc_status"] = "supercell_too_large"
            out["gcmc_error"] = f"supercell_atoms={supercell_atoms} > {max_supercell_atoms} (ucs={ucs})"
            out["gcmc_time_s"] = float(time.perf_counter() - t0)
            return out

        # 2. Assign partial atomic charges (periodic MEPO-ML or OpenBabel QEq)
        if charge_method == "mepo_ml":
            if not precharged_cif or not Path(precharged_cif).exists():
                out["gcmc_status"] = "mepo_ml_failed"
                out["gcmc_error"] = "missing_precharged_cif"
                out["gcmc_time_s"] = float(time.perf_counter() - t0)
                return out
            shutil.copy(precharged_cif, staged_cif)
            q_rms, q_max = _extract_cif_charge_stats(staged_cif)
            if q_max <= 0.0:
                out["gcmc_status"] = "mepo_ml_failed"
                out["gcmc_error"] = "zero_charges_in_cif"
                out["gcmc_time_s"] = float(time.perf_counter() - t0)
                return out
            out["gcmc_charge_rms_e"] = round(q_rms, 4)
            out["gcmc_charge_max_abs_e"] = round(q_max, 4)
        else:
            ok_q, q_err = _prepare_charged_cif(cif_path, staged_cif)
            if not ok_q:
                out["gcmc_status"] = "qeq_failed"
                out["gcmc_error"] = q_err
                out["gcmc_time_s"] = float(time.perf_counter() - t0)
                return out
            q_rms, q_max = _extract_cif_charge_stats(staged_cif)
            out["gcmc_charge_rms_e"] = round(q_rms, 4)
            out["gcmc_charge_max_abs_e"] = round(q_max, 4)

        # 3. Adsorption state: 298K, 1 bar, 15% CO2 / 85% N2
        co2_ads, n2_ads, co2_ads_err, st_ads = _run_raspa_state(
            uid, ucs, 298.0, 100000.0, True, init_cycles, prod_cycles, cutoff, tmp_root / "ads", timeout_s
        )
        if co2_ads is None:
            out["gcmc_status"] = "ads_failed"
            out["gcmc_error"] = st_ads
            out["gcmc_time_s"] = float(time.perf_counter() - t0)
            return out

        # 4. Desorption state: 363K, 0.1 bar, pure CO2
        co2_des, _, co2_des_err, st_des = _run_raspa_state(
            uid, ucs, 363.0, 10000.0, False, init_cycles, prod_cycles, cutoff, tmp_root / "des", timeout_s
        )
        if co2_des is None:
            out["gcmc_status"] = "des_failed"
            out["gcmc_error"] = st_des
            out["gcmc_time_s"] = float(time.perf_counter() - t0)
            return out

        wc = float(co2_ads - co2_des)
        wc_err = (
            float(math.sqrt(co2_ads_err**2 + co2_des_err**2))
            if (co2_ads_err is not None and co2_des_err is not None)
            else None
        )
        sel = float(co2_ads / max(n2_ads or 1e-4, 1e-4))
        out["gcmc_valid"] = True
        out["gcmc_status"] = "ok"
        out["gcmc_co2_298k_mol_kg"] = float(co2_ads)
        out["gcmc_co2_363k_mol_kg"] = float(co2_des)
        out["gcmc_n2_298k_mol_kg"] = float(n2_ads or 0.0)
        out["gcmc_working_capacity_mol_kg"] = wc
        out["gcmc_working_capacity_err_mol_kg"] = wc_err
        out["gcmc_co2_n2_selectivity"] = sel
        out["gcmc_time_s"] = float(time.perf_counter() - t0)
        return out
    finally:
        if staged_cif.exists():
            try:
                staged_cif.unlink()
            except Exception:
                pass
        shutil.rmtree(tmp_root, ignore_errors=True)


def evaluate_run_dir(
    run_dir: Path,
    cand_filename: str = "candidates.jsonl",
    out_filename: str = "raspa_gcmc_results.json",
    top_k: int = 0,
    init_cycles: int = 400,
    prod_cycles: int = 800,
    cutoff: float = 12.0,
    num_workers: int = 16,
    timeout_s: int = 1200,
    max_supercell_atoms: int = 12000,
    max_formation_energy: Optional[float] = -0.35,
    min_surrogate_co2: float = 0.0,
    min_pld: float = 2.4,
    max_force_threshold: Optional[float] = 0.80,
    wc_threshold: float = 3.0,
    charge_method: str = "mepo_ml",
    mepo_ml_dir: Optional[str] = None,
) -> Dict[str, object]:
    cand_file = run_dir / cand_filename
    if not cand_file.exists():
        print(f"[RASPA2-GCMC][SKIP] Missing {cand_file}", flush=True)
        return {}
    cands = [json.loads(l) for l in open(cand_file) if l.strip()]
    qual_physical = [
        c for c in cands
        if c.get("uma_valid", True)
        and float(c.get("min_dist", 1.0)) >= 0.75
        and (max_formation_energy is None or float(c.get("formation_energy", 1e9)) <= max_formation_energy)
        and (min_surrogate_co2 <= 0.0 or float(c.get("property_value", 0.0)) >= min_surrogate_co2)
        and (min_pld <= 0.0 or float(c.get("pld", 0.0)) >= min_pld)
        and (
            max_force_threshold is None
            or float(c.get("max_force", 1e9)) <= max_force_threshold
        )
    ]
    with_cif = [c for c in qual_physical if c.get("cif_path") and Path(c["cif_path"]).exists()]
    missing_cif_ids = [int(c["id"]) for c in qual_physical if not (c.get("cif_path") and Path(c["cif_path"]).exists())]
    # Deduplicate by sequence while preserving highest surrogate CO2 (tie-break: lower id)
    best_by_seq: Dict[str, dict] = {}
    for c in with_cif:
        k = c.get("seq", str(c.get("id")))
        if k not in best_by_seq or (
            float(c.get("property_value", 0.0)),
            -int(c.get("id", 0)),
        ) > (
            float(best_by_seq[k].get("property_value", 0.0)),
            -int(best_by_seq[k].get("id", 0)),
        ):
            best_by_seq[k] = c
    uniq = list(best_by_seq.values())

    # Pick candidates: exhaustive (top_k <= 0) simulates ALL qualifying CIFs sorted by id;
    # otherwise pick a Pareto-spanning top_k set (~2/3 surrogate CO2 + ~1/3 lowest energy + backfill).
    selected: List[dict] = []
    seen_ids = set()
    dedup_ids: List[int] = []
    backfill_ids: List[int] = []
    if top_k <= 0:
        selected = sorted(with_cif, key=lambda c: int(c.get("id", 0)))
        dedup_ids = [int(c["id"]) for c in sorted(uniq, key=lambda c: int(c.get("id", 0)))]
        dedup_set = set(dedup_ids)
        backfill_ids = [int(c["id"]) for c in selected if int(c["id"]) not in dedup_set]
    else:
        n_co2 = max(1, (2 * top_k) // 3)
        by_co2 = sorted(uniq, key=lambda c: (-float(c.get("property_value", 0.0)), int(c.get("id", 0))))
        by_e = sorted(uniq, key=lambda c: (float(c.get("formation_energy", 1e9)), int(c.get("id", 0))))
        for c in by_co2[:n_co2]:
            selected.append(c)
            seen_ids.add(c["id"])
            dedup_ids.append(int(c["id"]))
        for c in by_e:
            if len(selected) >= top_k:
                break
            if c["id"] not in seen_ids:
                selected.append(c)
                seen_ids.add(c["id"])
                dedup_ids.append(int(c["id"]))
        if len(selected) < top_k:
            for c in sorted(with_cif, key=lambda x: (-float(x.get("property_value", 0.0)), int(x.get("id", 0)))):
                if len(selected) >= top_k:
                    break
                if c["id"] not in seen_ids:
                    selected.append(c)
                    seen_ids.add(c["id"])
                    backfill_ids.append(int(c["id"]))

    charges_label = (
        "MEPO-ML_periodic_REPEAT" if charge_method == "mepo_ml" else "OpenBabel_QEq_neutralized_clipped4"
    )
    protocol = {
        "forcefield": "UFF",
        "uff_epsilon_scale": 1.0,
        "guest_model": "TraPPE",
        "charges": charges_label,
        "cutoff_A": float(cutoff),
        "min_required_box_width_A": float(2.0 * cutoff),
        "unit_cell_cap": None,
        "init_cycles": int(init_cycles),
        "prod_cycles": int(prod_cycles),
        "timeout_s": int(timeout_s),
        "top_k": int(top_k) if top_k > 0 else "all_qualifying",
        "max_formation_energy_eV_atom": float(max_formation_energy) if max_formation_energy is not None else None,
        "min_surrogate_co2_mmol_g": float(min_surrogate_co2) if min_surrogate_co2 > 0.0 else None,
        "min_pld_A": float(min_pld) if min_pld > 0.0 else None,
        "max_force_threshold_eV_A": float(max_force_threshold) if max_force_threshold is not None else None,
        "wc_success_threshold_mol_kg": float(wc_threshold),
    }
    selection_manifest = {
        "total_candidates": len(cands),
        "num_qualifying_physical": len(qual_physical),
        "num_missing_cif": len(missing_cif_ids),
        "missing_cif_ids": missing_cif_ids,
        "num_unique_qualifying_seqs": len(uniq),
        "selected_ids": [int(c["id"]) for c in selected],
        "selected_from_unique_dedup_ids": dedup_ids,
        "selected_from_backfill_ids": backfill_ids,
    }

    if not selected:
        summary = {
            "run_name": run_dir.name,
            "source_candidates_file": cand_filename,
            "protocol": protocol,
            "selection_manifest": selection_manifest,
            "num_pool_with_cif": 0,
            "num_unique_seqs_with_cif": 0,
            "num_screened": 0,
            "num_gcmc_valid": 0,
            "num_gcmc_failed": 0,
            "failure_reasons": {},
            "min_supercell_width_A_across_valid": 0.0,
            "cutoff_compliant_all_valid": True,
            "num_gcmc_success": 0,
            "gcmc_success_rate_pct": 0.0,
            "top1_gcmc_wc_mol_kg": None,
            "top5_mean_gcmc_wc_mol_kg": None,
            "mean_gcmc_wc_mol_kg": None,
            "surrogate_gcmc_pearson_r": 0.0,
            "wall_s": 0.0,
            "candidates": [],
            "failed_candidates": [],
        }
        out_path = run_dir / out_filename
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(
            f"[RASPA2-GCMC DONE] {run_dir.name}: 0 qualifying candidates "
            f"(E<={max_formation_energy}, C>={min_surrogate_co2}, PLD>={min_pld}); Top-1=None",
            flush=True,
        )
        return summary

    print(
        f"[RASPA2-GCMC] {run_dir.name} ({cand_filename}): screening {len(selected)} qualifying top CIFs "
        f"(charges={charge_method}, E<={max_formation_energy}, C>={min_surrogate_co2}, PLD>={min_pld}, "
        f"cutoff={cutoff:.1f}A, {init_cycles}+{prod_cycles} cycles, "
        f"{num_workers} workers, timeout={timeout_s}s)...",
        flush=True,
    )
    t0 = time.perf_counter()
    mepo_tmp_root: Optional[Path] = None
    precharged_map: Dict[int, Path] = {}
    try:
        if charge_method == "mepo_ml":
            resolved_mepo = _detect_mepo_ml_dir(mepo_ml_dir)
            if resolved_mepo is None:
                raise FileNotFoundError(
                    "MEPO-ML directory not found. Set MEPO_ML_DIR or pass --mepo_ml_dir "
                    "(or pass --charge_method openbabel_qeq)."
                )
            mepo_tmp_root = Path(tempfile.mkdtemp(prefix=f"mepoml_{run_dir.name}_"))
            precharged_map = _batch_charge_mepo_ml(selected, resolved_mepo, mepo_tmp_root)

        results: List[dict] = []
        with ProcessPoolExecutor(max_workers=num_workers) as ex:
            futs = [
                ex.submit(
                    _eval_one_candidate,
                    (
                        rec,
                        init_cycles,
                        prod_cycles,
                        cutoff,
                        timeout_s,
                        max_supercell_atoms,
                        charge_method,
                        str(precharged_map[int(rec["id"])]) if int(rec["id"]) in precharged_map else None,
                    ),
                )
                for rec in selected
            ]
            for fut in as_completed(futs):
                results.append(fut.result())
    finally:
        if mepo_tmp_root is not None:
            shutil.rmtree(mepo_tmp_root, ignore_errors=True)

    valid = [r for r in results if r.get("gcmc_valid")]
    failed = [r for r in results if not r.get("gcmc_valid")]
    valid.sort(key=lambda r: r["gcmc_working_capacity_mol_kg"], reverse=True)
    wcs = [r["gcmc_working_capacity_mol_kg"] for r in valid]
    fail_counts = dict(Counter(r.get("gcmc_status", "unknown") for r in failed))
    min_box = min((r.get("gcmc_min_supercell_width_A", 999.0) for r in valid), default=0.0)
    surr_vals = [float(r.get("property_value", 0.0)) for r in valid]
    corr = (
        float(np.corrcoef(surr_vals, wcs)[0, 1])
        if len(valid) >= 3 and np.std(surr_vals) > 1e-8 and np.std(wcs) > 1e-8
        else 0.0
    )

    n_gcmc_succ = sum(1 for w in wcs if w >= wc_threshold)
    gcmc_sr_pct = 100.0 * n_gcmc_succ / max(len(cands), 1)

    summary = {
        "run_name": run_dir.name,
        "source_candidates_file": cand_filename,
        "protocol": protocol,
        "selection_manifest": selection_manifest,
        "num_pool_with_cif": len(with_cif),
        "num_unique_seqs_with_cif": len(uniq),
        "num_screened": len(selected),
        "num_gcmc_valid": len(valid),
        "num_gcmc_failed": len(failed),
        "failure_reasons": fail_counts,
        "min_supercell_width_A_across_valid": float(min_box),
        "cutoff_compliant_all_valid": bool(len(valid) == 0 or min_box >= 2.0 * cutoff - 1e-6),
        "num_gcmc_success": int(n_gcmc_succ),
        "gcmc_success_rate_pct": float(gcmc_sr_pct),
        "top1_gcmc_wc_mol_kg": float(wcs[0]) if wcs else None,
        "top5_mean_gcmc_wc_mol_kg": float(sum(wcs[:5]) / min(len(wcs), 5)) if wcs else None,
        "mean_gcmc_wc_mol_kg": float(sum(wcs) / len(wcs)) if wcs else None,
        "surrogate_gcmc_pearson_r": corr,
        "wall_s": float(time.perf_counter() - t0),
        "candidates": valid,
        "failed_candidates": failed,
    }
    out_path = run_dir / out_filename
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    t1_s = f"{summary['top1_gcmc_wc_mol_kg']:.3f}" if summary["top1_gcmc_wc_mol_kg"] is not None else "None"
    t5_s = f"{summary['top5_mean_gcmc_wc_mol_kg']:.3f}" if summary["top5_mean_gcmc_wc_mol_kg"] is not None else "None"
    mn_s = f"{summary['mean_gcmc_wc_mol_kg']:.3f}" if summary["mean_gcmc_wc_mol_kg"] is not None else "None"
    print(
        f"[RASPA2-GCMC DONE] {run_dir.name}: valid={len(valid)}/{len(selected)} (fails={fail_counts}) | "
        f"SR(WC>={wc_threshold:.1f})={gcmc_sr_pct:.2f}% | Top-1={t1_s} | Top-5={t5_s} | Mean={mn_s} mol/kg | "
        f"min_box={min_box:.2f}A | r={corr:.2f} | wall={summary['wall_s']:.1f}s",
        flush=True,
    )
    return summary


def run_bwdb_calibration(
    out_root: Path,
    n_mofs: int = 10,
    init_cycles: int = 400,
    prod_cycles: int = 800,
    cutoff: float = 12.0,
    num_workers: int = 10,
    timeout_s: int = 600,
) -> Dict[str, object]:
    """Sanity-check our classical UFF/TraPPE/OpenBabel-QEq RASPA2 setup on real BW-DB val MOFs."""
    import lmdb
    import pickle

    paths = PathsConfig()
    val_lmdb = Path(paths.val_lmdb_path)
    val_seqs = Path(paths.val_seqs_path)
    if not val_lmdb.exists() or not val_seqs.exists():
        print("[RASPA2-CAL] BW-DB val assets not found; skipping calibration.", flush=True)
        return {}

    from pymatgen.core import Lattice

    seq_meta = json.loads(val_seqs.read_text())
    prop_by_id = {}
    for k, v in (seq_meta.items() if isinstance(seq_meta, dict) else enumerate(seq_meta)):
        if isinstance(v, dict) and v.get("prop") is not None and np.isfinite(float(v["prop"])):
            prop_by_id[str(k)] = float(v["prop"])
            if "mof_id" in v:
                prop_by_id[str(v["mof_id"])] = float(v["prop"])

    cal_dir = out_root / "reference_assets" / "bwdb_gcmc_calibration_cifs"
    cal_dir.mkdir(parents=True, exist_ok=True)
    env = lmdb.open(str(val_lmdb), readonly=True, lock=False, subdir=False)
    pool = []
    with env.begin() as txn:
        for raw_k, raw in txn.cursor():
            try:
                d = pickle.loads(raw)
                if not isinstance(d, dict):
                    continue
                key_str = raw_k.decode("ascii", errors="ignore")
                mid = key_str if key_str in prop_by_id else str(d.get("mof_id", d.get("id", "")))
                if mid not in prop_by_id:
                    continue
                y = prop_by_id[mid]
                if y < 0.2:
                    continue
                coords = d.get("gt_coords")
                if coords is None:
                    mc = d.get("matched_coords")
                    coords = mc[-1] if isinstance(mc, (list, tuple)) else mc
                if coords is None:
                    coords = d.get("cart_coords")
                atom_types = d.get("atom_types")
                lattice = d.get("lattice_1")
                if lattice is None:
                    lattice = d.get("cell_1")
                if lattice is None:
                    lattice = d.get("lattice")
                if coords is None or atom_types is None or lattice is None:
                    continue
                coords_np = coords.detach().cpu().numpy() if hasattr(coords, "detach") else np.asarray(coords, dtype=np.float64)
                z_np = (atom_types.detach().cpu().numpy() if hasattr(atom_types, "detach") else np.asarray(atom_types, dtype=np.int64)).astype(int).tolist()
                lat_np = (lattice.detach().cpu().numpy() if hasattr(lattice, "detach") else np.asarray(lattice, dtype=np.float64)).reshape(-1)
                if len(lat_np) == 6:
                    lat_obj = Lattice.from_parameters(*lat_np.tolist())
                elif len(lat_np) == 9:
                    lat_obj = Lattice(lat_np.reshape(3, 3))
                else:
                    continue
                s = Structure(lat_obj, z_np, coords_np, coords_are_cartesian=True)
                if len(s) > 180:
                    continue
                pool.append((y, mid, s))
            except Exception:
                continue
    env.close()
    pool.sort(key=lambda x: x[0], reverse=True)
    # Stratified across high/mid/low BW-DB working capacities
    if len(pool) <= n_mofs:
        picked = pool
    else:
        idxs = np.linspace(0, min(len(pool) - 1, 800), n_mofs, dtype=int)
        picked = [pool[int(i)] for i in idxs]

    recs = []
    for idx, (y, mid, s) in enumerate(picked):
        cp = cal_dir / f"bwdb_{idx:02d}_{mid}.cif"
        s.to(filename=str(cp), fmt="cif")
        recs.append({"id": idx, "mof_id": mid, "bwdb_label_mmol_g": y, "property_value": y, "cif_path": str(cp)})

    print(f"[RASPA2-CAL] Running BW-DB calibration on {len(recs)} val MOFs...", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=num_workers) as ex:
        futs = [
            ex.submit(_eval_one_candidate, (r, init_cycles, prod_cycles, cutoff, timeout_s, 12000, "openbabel_qeq", None))
            for r in recs
        ]
        for fut in as_completed(futs):
            results.append(fut.result())

    valid = [r for r in results if r.get("gcmc_valid")]
    bw = [r["bwdb_label_mmol_g"] for r in valid]
    gc = [r["gcmc_working_capacity_mol_kg"] for r in valid]
    corr = float(np.corrcoef(bw, gc)[0, 1]) if len(valid) >= 3 else 0.0
    bias = float(np.mean([g - b for g, b in zip(gc, bw)])) if valid else 0.0
    mae = float(np.mean([abs(g - b) for g, b in zip(gc, bw)])) if valid else 0.0
    cal_summary = {
        "num_screened": len(recs),
        "num_valid": len(valid),
        "pearson_r_vs_bwdb": corr,
        "mean_bias_gcmc_minus_bwdb": bias,
        "mae_vs_bwdb": mae,
        "results": results,
    }
    (out_root / "reference_assets" / "raspa_bwdb_calibration.json").write_text(json.dumps(cal_summary, indent=2))
    print(
        f"[RASPA2-CAL DONE] valid={len(valid)}/{len(recs)} | r={corr:.3f} | "
        f"bias={bias:+.3f} mol/kg | MAE={mae:.3f} mol/kg",
        flush=True,
    )
    return cal_summary


def main():
    paths = PathsConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs_dir", type=str, default=paths.output_dir)
    parser.add_argument("--run_dirs", type=str, nargs="*", default=None)
    parser.add_argument("--cand_filename", type=str, default="candidates.jsonl")
    parser.add_argument("--out_filename", type=str, default="raspa_gcmc_results.json")
    parser.add_argument("--summary_filename", type=str, default="raspa_gcmc_summary.json")
    parser.add_argument("--top_k", type=int, default=0)
    parser.add_argument("--init_cycles", type=int, default=400)
    parser.add_argument("--prod_cycles", type=int, default=800)
    parser.add_argument("--cutoff", type=float, default=12.0)
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--timeout_s", type=int, default=1200)
    parser.add_argument("--max_supercell_atoms", type=int, default=12000)
    parser.add_argument(
        "--max_formation_energy",
        type=float,
        default=-0.35,
        help="Filter candidates by formation_energy <= threshold (eV/atom); set >= 0 to disable.",
    )
    parser.add_argument(
        "--min_surrogate_co2",
        type=float,
        default=0.0,
        help="Filter candidates by surrogate CO2 >= threshold (mmol/g); set <= 0 to screen all stable CIFs.",
    )
    parser.add_argument(
        "--min_pld",
        type=float,
        default=2.4,
        help="Filter candidates by PLD >= threshold (A); set <= 0 to disable.",
    )
    parser.add_argument(
        "--max_force_threshold",
        type=float,
        default=0.80,
        help="Filter candidates by max_force <= threshold (eV/A); set <= 0 to disable.",
    )
    parser.add_argument(
        "--wc_threshold",
        type=float,
        default=3.0,
        help="GCMC working capacity threshold (mol/kg) for Table 1 success rate.",
    )
    parser.add_argument("--calibrate_bwdb", type=int, default=0)
    parser.add_argument(
        "--charge_method",
        type=str,
        default="mepo_ml",
        choices=["mepo_ml", "openbabel_qeq"],
        help="Atomic partial charge assignment backend (default: periodic MEPO-ML DFT-REPEAT).",
    )
    parser.add_argument(
        "--mepo_ml_dir",
        type=str,
        default=None,
        help="Path to Woo Lab MEPO-ML directory containing mepoml.py and mepoml_model.pt.",
    )
    args = parser.parse_args()

    max_e_filter = float(args.max_formation_energy) if args.max_formation_energy < 0.0 else None
    max_f_filter = float(args.max_force_threshold) if args.max_force_threshold > 0.0 else None

    out_root = Path(args.outputs_dir)
    if args.calibrate_bwdb > 0:
        run_bwdb_calibration(
            out_root=out_root,
            n_mofs=args.calibrate_bwdb,
            init_cycles=args.init_cycles,
            prod_cycles=args.prod_cycles,
            cutoff=args.cutoff,
            num_workers=min(args.num_workers, args.calibrate_bwdb),
            timeout_s=args.timeout_s,
        )

    if args.run_dirs:
        dirs = [Path(d) for d in args.run_dirs]
    else:
        dirs = sorted(out_root.glob("*max_co2*"))
    all_summaries = []
    for d in dirs:
        if d.is_dir() and (d / args.cand_filename).exists():
            res = evaluate_run_dir(
                d,
                cand_filename=args.cand_filename,
                out_filename=args.out_filename,
                top_k=args.top_k,
                init_cycles=args.init_cycles,
                prod_cycles=args.prod_cycles,
                cutoff=args.cutoff,
                num_workers=args.num_workers,
                timeout_s=args.timeout_s,
                max_supercell_atoms=args.max_supercell_atoms,
                max_formation_energy=max_e_filter,
                min_surrogate_co2=args.min_surrogate_co2,
                min_pld=args.min_pld,
                max_force_threshold=max_f_filter,
                wc_threshold=args.wc_threshold,
                charge_method=args.charge_method,
                mepo_ml_dir=args.mepo_ml_dir,
            )
            if res:
                all_summaries.append(res)
    with open(out_root / args.summary_filename, "w") as f:
        json.dump(
            [
                {k: v for k, v in s.items() if k not in ("candidates", "failed_candidates")}
                for s in all_summaries
            ],
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
