# Bundled Experiment Data & Logs

This directory provides sanitized 10k raw experiment logs and plotting CSVs corresponding to the released `v1.0.0` checkpoints.

## Contents

| Path | Description |
|---|---|
| `raw/` | Training iteration logs, online candidate trajectories, and BW-DB reference energies (`*.json[l].gz`) |
| `formation_energies.csv` | UMA-S formation energies (`group`, `formation_energy_ev_atom`) |
| `training_dynamics.csv` | Per-iteration RL reward and Tanimoto diversity (`method`, `task`, `iter`, `evals_used`, `mean_reward`, `diversity`) |
| `pareto_candidates.csv` | Max-CO2 candidate pool (`method`, `eval_idx`, `formation_energy_ev_atom`, `co2_working_capacity_mmol_g`) |

## Usage

```bash
# Rebuild plotting CSVs from results/raw/ (Python stdlib only)
python scripts/build_plot_csvs.py

# Generate Figures 3 and 4
python scripts/plot_results.py --use_bundled --results_dir results --fig_dir outputs/figures
```

## Reproducibility Notes

- **Online training trajectories vs. Table 1 evaluation**: The raw candidate files in `results/raw/` record **online 12-step UMA-S FIRE training trajectories** (scored with fast surrogate CO2 rewards during H-GRPO exploration) used exclusively to reconstruct Figures 3 and 4. They should not be aggregated directly as Table 1 metrics: Table 1 evaluates held-out samples generated from the converged policy checkpoints (`N=500` per seed across 3 evaluation seeds, 30/150-step UMA-S FIRE relaxation with force-convergence filtering, and periodic `MEPO-ML` RASPA2 GCMC for CO2) via `scripts/reproduce_table1.py`.
- **Minor numerical differences vs. the paper**: Beyond expected variations from GPU hardware, CUDA drivers, and software versions, the original `danieleongari/egulp` charge-assignment repository depended on by MOFDiff is no longer available on GitHub (404). For RASPA2 GCMC evaluation, this codebase therefore uses **MEPO-ML**, the official successor released by Prof. Tom Woo's group (original authors of BW-DB / MEPO-QEq).
- **Figures 3 & 4**: Figures 3 and 4 in the published paper inadvertently used placeholder plots. The empirical figures generated directly from the logged trajectories can be reproduced with `scripts/plot_results.py`, without affecting any of the paper's core claims.
