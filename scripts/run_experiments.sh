#!/usr/bin/env bash
set -euo pipefail

# End-to-end training and evaluation pipeline for PRO-MOF (ICLR 2026).
# Run from the repository root with the `pro-mof` Python environment activated.

ROOT=${PRO_MOF_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
export PRO_MOF_ROOT="$ROOT"
export PYTHONPATH="$ROOT/src:$ROOT/references/MOFFlow-2:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

BUDGET=${BUDGET:-10000}
SEED=${SEED:-42}
RELAX_STEPS=${RELAX_STEPS:-12}
NUM_CPUS=${NUM_CPUS:-20}
KL_BETA=${KL_BETA:-0.04}
STAB_TH=${STAB_TH:--0.165}
CO2_STAB_TH=${CO2_STAB_TH:--0.30}
CO2_TH=${CO2_TH:-3.5}
MIN_E_TH=${MIN_E_TH:--0.65}
# Task-calibrated 10k RL hyperparameters (conditional CO2 vs. unconditional PLD/Energy)
CO2_WARMUP=${CO2_WARMUP:-2500}
CO2_LR=${CO2_LR:-1e-5}
CO2_CHEM_LR=${CO2_CHEM_LR:-5e-5}
UNCOND_WARMUP=${UNCOND_WARMUP:-2000}
UNCOND_LR=${UNCOND_LR:-5e-6}
UNCOND_CHEM_LR=${UNCOND_CHEM_LR:-1e-4}
RUN_GCMC=${RUN_GCMC:-0}

mkdir -p "$ROOT/logs" "$ROOT/outputs"

echo "========================================================================"
echo "PRO-MOF Training & Evaluation Pipeline"
echo "ROOT=$ROOT | BUDGET=$BUDGET | SEED=$SEED | KL_BETA=$KL_BETA"
echo "========================================================================"

# 1. Build BW-DB CO2 predictor & reference statistics (skipped if already built)
if [ ! -f "$ROOT/outputs/reference_assets/co2_predictor.pkl" ]; then
  python "$ROOT/scripts/train_co2_surrogate.py" --train_limit 7000 --val_limit 2000 --num_cpus "$NUM_CPUS"
fi

# 2. Run PRO-MOF (Pass@3 and Pass@1) across all 3 inverse design tasks
for method in promof_pass3 promof_pass1; do
  for task in max_co2 target_pld min_energy; do
    name="${method}_${task}_b${BUDGET}_s${SEED}"
    if [ -f "$ROOT/outputs/$name/summary.json" ]; then
      echo "[SKIP] $name already finished"
      continue
    fi
    if [ "$task" = "max_co2" ]; then
      t_warmup="$CO2_WARMUP"; t_lr="$CO2_LR"; t_chem_lr="$CO2_CHEM_LR"
    else
      t_warmup="$UNCOND_WARMUP"; t_lr="$UNCOND_LR"; t_chem_lr="$UNCOND_CHEM_LR"
    fi
    python "$ROOT/scripts/run_experiment.py" \
      --method "$method" \
      --task "$task" \
      --budget "$BUDGET" \
      --seed "$SEED" \
      --group_size 16 \
      --chem_batch_size 8 \
      --uma_relax_steps "$RELAX_STEPS" \
      --uma_task odac \
      --warmup_iters "$t_warmup" \
      --lr "$t_lr" \
      --chem_lr "$t_chem_lr" \
      --kl_beta "$KL_BETA" \
      --stability_threshold "$STAB_TH" \
      --co2_stability_threshold "$CO2_STAB_TH" \
      --min_energy_threshold "$MIN_E_TH" \
      --co2_threshold "$CO2_TH" \
      --num_cpus "$NUM_CPUS" \
      --run_name "$name" \
      2>&1 | tee "$ROOT/logs/${name}.log"
  done
done

# 3. Run MOFFlow-2 (S&F unconditional) and MOFFlow-2 (Release conditional) baselines
for mode in sf release; do
  if [ -f "$ROOT/outputs/mofflow2_${mode}_max_co2_b${BUDGET}_s${SEED}/summary.json" ]; then
    echo "[SKIP] mofflow2_${mode} already finished"
    continue
  fi
  python "$ROOT/scripts/run_shared_sf.py" \
    --mode "$mode" \
    --budget "$BUDGET" \
    --seed "$SEED" \
    --batch_size 64 \
    --uma_batch_size 32 \
    --eval_steps 20 \
    --uma_relax_steps "$RELAX_STEPS" \
    --uma_task odac \
    --stability_threshold "$STAB_TH" \
    --co2_stability_threshold "$CO2_STAB_TH" \
    --min_energy_threshold "$MIN_E_TH" \
    --co2_threshold "$CO2_TH" \
    --target_cond_value 4.0 \
    --num_cpus "$NUM_CPUS" \
    2>&1 | tee "$ROOT/logs/shared_mofflow2_${mode}_b${BUDGET}_s${SEED}.log"
done

# 4. Unified final-policy evaluation using strict Table 1 thresholds
python "$ROOT/scripts/eval_final_policies.py" \
  --outputs_dir "$ROOT/outputs" \
  --tasks max_co2 target_pld min_energy \
  --num_samples 500 \
  --eval_steps 20 \
  --uma_relax_steps 30 \
  --min_energy_full_relax_steps 150 \
  --eval_seed 1042 \
  --target_cond_value 4.0 \
  --budget_filter "$BUDGET" \
  --seed_filter "$SEED" \
  --num_cpus "$NUM_CPUS" \
  2>&1 | tee "$ROOT/logs/eval_final_policies.log"

# 5. Optional: RASPA2 GCMC verification with periodic MEPO-ML charges (set RUN_GCMC=1)
if [ "$RUN_GCMC" = "1" ]; then
  python "$ROOT/scripts/run_raspa_gcmc.py" \
    --outputs_dir "$ROOT/outputs" \
    --cand_filename final_eval_candidates.jsonl \
    --out_filename raspa_gcmc_final_policy.json \
    --summary_filename raspa_gcmc_final_policy_summary.json \
    --run_dirs \
      "$ROOT/outputs/promof_pass3_max_co2_b${BUDGET}_s${SEED}" \
      "$ROOT/outputs/mofflow2_release_max_co2_b${BUDGET}_s${SEED}" \
      "$ROOT/outputs/mofflow2_sf_max_co2_b${BUDGET}_s${SEED}" \
    --num_workers 16 \
    2>&1 | tee "$ROOT/logs/raspa_gcmc_final_policy.log"
fi

# 6. Generate standard diagnostic figures and summary table
python "$ROOT/scripts/plot_results.py" \
  --outputs_dir "$ROOT/outputs" \
  --budget "$BUDGET" \
  --seed "$SEED" \
  --prefer_final_eval

echo "=== DONE: per-run logs, checkpoints, CIFs, figures, and summary.json saved under $ROOT/outputs/ ==="
