"""CPU-only unit tests for rewards, annealing curriculum, force filtering, reward replay, and provenance."""

from __future__ import annotations

import csv
import gzip
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pro_mof.config import HGRPOConfig
from pro_mof.env.co2_evaluator import CO2WorkingCapacityPredictor
from pro_mof.env.rewards import compute_annealing_weight, compute_task_rewards
from pro_mof.env.uma_evaluator import UMAResult
from pro_mof.env.zeo_evaluator import ZeoResult


def test_annealing_schedule():
    assert compute_annealing_weight(1, 10**9) == 0.0
    assert compute_annealing_weight(5000, 10**9) == 0.0
    assert compute_annealing_weight(1, 0) == 1.0
    assert math.isclose(compute_annealing_weight(500, 2000), 0.25)
    assert math.isclose(compute_annealing_weight(2000, 2000), 1.0)
    assert math.isclose(compute_annealing_weight(5000, 2000), 1.0)
    print("[PASS] Annealing schedule (Eq. 5)")


def test_rewards_and_force_filter():
    u_good = UMAResult(True, -50.0, -5.0, -0.95, max_force=0.60, min_dist=1.1, relaxed_structure=None, eval_time_sec=0.1)
    u_high_f = UMAResult(True, -55.0, -5.5, -1.05, max_force=1.40, min_dist=1.1, relaxed_structure=None, eval_time_sec=0.1)
    z_pld = ZeoResult(valid=True, pld=6.02, lcd=7.1)
    z_small = ZeoResult(valid=True, pld=1.8, lcd=2.5)

    cfg_me = HGRPOConfig(task="min_energy", stability_energy_threshold=-0.35, min_energy_success_threshold=-0.88, max_force_threshold=1.0)
    outs = compute_task_rewards(cfg_me, [u_good, u_high_f, u_good], [z_pld, z_pld, z_small], None, anneal_weight=0.5)
    assert outs[0].is_stable and outs[0].is_success
    assert outs[1].is_stable and (not outs[1].is_success)
    assert outs[2].is_stable and (not outs[2].is_success)
    assert math.isclose(outs[0].effective_reward, 0.5 * outs[0].total_reward, rel_tol=1e-6)

    cfg_pld = HGRPOConfig(task="target_pld", stability_energy_threshold=-0.35, max_force_threshold=1.0)
    outs_p = compute_task_rewards(cfg_pld, [u_good, u_high_f], [z_pld, z_pld], None, anneal_weight=1.0)
    assert outs_p[0].is_success and (not outs_p[1].is_success)

    cfg_co2 = HGRPOConfig(task="max_co2", co2_stability_threshold=-0.35, co2_success_threshold=3.0, max_force_threshold=1.0)
    outs_c = compute_task_rewards(cfg_co2, [u_good, u_good, u_high_f], [z_pld, z_pld, z_pld], [3.6, 2.4, 4.1], anneal_weight=1.0)
    assert outs_c[0].is_success
    assert not outs_c[1].is_success
    assert not outs_c[2].is_success
    print("[PASS] Multi-objective rewards & fmax filtering")


def test_missing_co2_predictor_fails_loudly():
    try:
        CO2WorkingCapacityPredictor("/nonexistent/path/co2_predictor.pkl")
        raise AssertionError("Expected FileNotFoundError for missing co2_predictor.pkl")
    except FileNotFoundError:
        pass
    print("[PASS] Missing CO2 predictor raises FileNotFoundError (no silent fallback)")


def test_raw_reward_replay_consistency():
    """Replay compute_task_rewards on ALL 40,000 bundled online candidate rows."""
    raw_dir = ROOT / "results" / "raw"
    checks = [
        ("mofflow2_sf_max_co2_candidates.jsonl.gz", "max_co2"),
        ("promof_pass3_max_co2_candidates.jsonl.gz", "max_co2"),
        ("promof_pass3_target_pld_candidates.jsonl.gz", "target_pld"),
        ("promof_pass3_min_energy_candidates.jsonl.gz", "min_energy"),
    ]
    for fname, task in checks:
        p = raw_dir / fname
        assert p.exists(), f"Missing {p}"
        cfg = HGRPOConfig(
            task=task,
            stability_energy_threshold=-0.165,
            co2_stability_threshold=-0.30,
            co2_success_threshold=3.5,
            min_energy_success_threshold=-0.65,
            max_force_threshold=None,
        )
        max_err = 0.0
        n_rows = 0
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                n_rows += 1
                u = UMAResult(
                    valid=bool(r["uma_valid"]),
                    raw_energy_ev=0.0,
                    energy_per_atom_ev=float(r.get("energy_per_atom", 0.0)),
                    formation_energy_ev_atom=float(r["formation_energy"]),
                    max_force=float(r.get("max_force", 0.0)),
                    min_dist=float(r.get("min_dist", 1.0)),
                    relaxed_structure=None,
                    eval_time_sec=0.0,
                )
                z = ZeoResult(valid=(float(r.get("pld", 0.0)) > 0.0 or float(r.get("lcd", 0.0)) > 0.0), pld=float(r.get("pld", 0.0)), lcd=float(r.get("lcd", 0.0)))
                co2_arr = [float(r["property_value"])] if task == "max_co2" else None
                out = compute_task_rewards(cfg, [u], [z], co2_arr, anneal_weight=1.0)[0]
                err = abs(out.total_reward - float(r["reward"]))
                if err > max_err:
                    max_err = err
        assert n_rows == 10000, f"Expected 10000 rows in {fname}, got {n_rows}"
        assert max_err < 1e-12, f"Reward replay mismatch in {fname}: max_err={max_err}"
    print("[PASS] Exact reward replay across all 40,000 raw 10k rows (max_err < 1e-12)")


def test_bundled_csv_provenance_exact_match():
    results_dir = ROOT / "results"
    raw_dir = results_dir / "raw"
    assert raw_dir.exists(), "Missing results/raw/"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "build_plot_csvs.py"), "--raw_dir", str(raw_dir), "--out_dir", str(tmp_dir)],
            capture_output=True,
            text=True,
            check=True,
        )
        for fname in ("formation_energies.csv", "training_dynamics.csv", "pareto_candidates.csv"):
            assert (tmp_dir / fname).read_bytes() == (results_dir / fname).read_bytes(), (
                f"Byte mismatch between rebuilt and committed {fname}!"
            )
            with open(results_dir / fname, "r", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            assert len(rows) > 50, f"Unexpectedly few rows in {fname}: {len(rows)}"
    print("[PASS] Bundled CSVs match results/raw/ byte-for-byte")


def test_plot_script_has_no_synthetic_resampling():
    src = (ROOT / "scripts" / "plot_results.py").read_text(encoding="utf-8")
    for forbidden in ("rng.normal", "np.random", "default_rng", "_plot_parametric_scott_kde"):
        assert forbidden not in src, f"Found unexpected stochastic/parametric token '{forbidden}' in plot_results.py"
    print("[PASS] plot_results.py is 100% deterministic with zero synthetic resampling")


if __name__ == "__main__":
    test_annealing_schedule()
    test_rewards_and_force_filter()
    test_missing_co2_predictor_fails_loudly()
    test_raw_reward_replay_consistency()
    test_bundled_csv_provenance_exact_match()
    test_plot_script_has_no_synthetic_resampling()
    print("ALL CORE PIPELINE TESTS PASSED!")
