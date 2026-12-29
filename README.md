# PRO-MOF: Policy Optimization with Universal Atomistic Models for Controllable MOF Generation

Official implementation of **PRO-MOF** (*ICLR 2026*).

<p align="center">
  <img src="assets/framework.jpg" alt="PRO-MOF Framework" width="100%">
</p>

## Overview

PRO-MOF formulates controllable *de novo* Metal-Organic Framework (MOF) generation as a hierarchical reinforcement learning problem optimized via **Hierarchical Group Relative Policy Optimization (H-GRPO)** with feedback from universal machine-learning interatomic potentials (**UMA-S**):

- **High-Level Sequence Policy ($\pi_\theta^{\text{chem}}$)** (`src/pro_mof/models/chem_policy.py`): Autoregressive Transformer proposing chemical building-block sequences with clipped GRPO updates and KL regularization.
- **Low-Level Structure Policy ($\pi_\phi^{\text{geom}}$)** (`src/pro_mof/models/geom_sde.py`): Flow-matching 3D crystal structure generator converted into an SDE sampler for policy gradient optimization.
- **H-GRPO & Pass@K Advantages** (`src/pro_mof/rl/`): Analytical Pass@K group-relative advantage estimation balancing property optimization and structural diversity.
- **Atomistic Evaluators** (`src/pro_mof/env/`): Batched GPU **UMA-S** (`uma-s-1p1`) relaxation and formation energy evaluation, parallel **Zeo++** pore analysis, CO2 working capacity surrogate, and optional **RASPA2** GCMC evaluation.

---

## Repository Structure

```text
PRO-MOF/
├── assets/                     # Framework diagram
├── results/                    # Raw experiment logs and plotting CSVs
├── src/pro_mof/
│   ├── config.py               # Path and training configuration
│   ├── models/                 # High-level sequence policy, low-level 3D SDE policy, loaders
│   ├── rl/                     # Pass@K advantage estimation and H-GRPO trainer
│   ├── env/                    # MOF assembly, UMA-S, Zeo++, CO2 predictor, rewards, metrics
│   └── baselines/              # MOFFlow-2 (S&F / Release) and GA+UMA baselines
├── scripts/                    # Setup, training, evaluation, GCMC, verification, and plotting CLIs
└── tests/                      # Unit tests
```

---

## Installation

### 1. Environment Setup

```bash
conda create -n pro-mof python=3.11 -y
conda activate pro-mof

pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install torch_scatter torch_cluster -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
conda install -c conda-forge zeopp-lsmo -y

bash scripts/setup_env.sh
```

### 2. Base Models & Data

Request access to [`facebook/UMA`](https://huggingface.co/facebook/UMA) on Hugging Face, set `HF_TOKEN` in `.env`, and download base models and datasets:

```bash
cp .env.example .env
# Edit .env with your HF_TOKEN
bash scripts/download_assets.sh
```

### 3. Pretrained Checkpoints

Trained **PRO-MOF (Pass@3)** checkpoints and the CO2 surrogate are available under [GitHub Releases (`v1.0.0`)](https://github.com/pone7/PRO-MOF/releases/tag/v1.0.0):

| Asset | Contents |
|---|---|
| `promof_max_co2_ckpt.tar.gz` | `checkpoints/promof/max_co2/{chem_policy,geom_policy}.pt` |
| `promof_target_pld_ckpt.tar.gz` | `checkpoints/promof/target_pld/{chem_policy,geom_policy}.pt` |
| `promof_min_energy_ckpt.tar.gz` | `checkpoints/promof/min_energy/{chem_policy,geom_policy}.pt` |
| `promof_co2_predictor.tar.gz` | `outputs/reference_assets/co2_predictor.pkl` |

```bash
for asset in promof_max_co2_ckpt.tar.gz promof_target_pld_ckpt.tar.gz promof_min_energy_ckpt.tar.gz promof_co2_predictor.tar.gz; do
  curl -fSL -O "https://github.com/pone7/PRO-MOF/releases/download/v1.0.0/${asset}"
  tar -xzf "${asset}"
done
```

### 4. Quick Test

```bash
python tests/test_advantage.py
python tests/test_core_pipeline.py
python scripts/smoke_test.py
```

---

## Usage

### Training

```bash
# Train CO2 surrogate predictor (optional if using the released predictor)
python scripts/train_co2_surrogate.py

# Train PRO-MOF (Pass@3) on each task
python scripts/run_experiment.py --method promof_pass3 --task max_co2 --budget 10000 --seed 42
python scripts/run_experiment.py --method promof_pass3 --task target_pld --budget 10000 --seed 42
python scripts/run_experiment.py --method promof_pass3 --task min_energy --budget 10000 --seed 42
```

Use `--method promof_pass1` for Pass@1, `scripts/run_shared_sf.py` for MOFFlow-2 baselines, `--method ga_uma` for GA+UMA, or `bash scripts/run_experiments.sh` for the full pipeline.

### Evaluation & Plotting

```bash
# Reproduce 3-seed Table 1 end-to-end (checkpoint evaluation + 150-step relaxation + MEPO-ML RASPA2 GCMC)
RASPA_ENV=/path/to/raspa-eval python scripts/reproduce_table1.py

# Or run single-seed checkpoint evaluation and GCMC separately
python scripts/eval_final_policies.py --tasks max_co2 target_pld min_energy
RASPA_ENV=/path/to/raspa-eval python scripts/run_raspa_gcmc.py \
  --cand_filename final_eval_candidates.jsonl \
  --out_filename raspa_gcmc_final_policy.json

# Rebuild plotting CSVs and render Figures 3 and 4 from bundled logs under results/ (see results/README.md)
python scripts/build_plot_csvs.py
python scripts/plot_results.py --use_bundled --results_dir results --fig_dir outputs/figures
```

---

## Acknowledgments

This repository builds upon [MOFFlow-2](https://github.com/nayoung10/MOFFlow-2), [MOFDiff](https://github.com/microsoft/mofdiff), [Flow-GRPO](https://github.com/yifan123/flow_grpo), and [FAIRChem UMA](https://huggingface.co/facebook/UMA).

## Citation

```bibtex
@inproceedings{liu2026promof,
  title     = {PRO-MOF: Policy Optimization with Universal Atomistic Models for Controllable MOF Generation},
  author    = {Liu, Zicheng and Fei, Ben and Huang, Di},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026}
}
```
