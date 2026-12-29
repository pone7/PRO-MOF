#!/usr/bin/env bash
set -euo pipefail

# Universal setup script for PRO-MOF (requires an activated Python 3.11 + CUDA PyTorch conda environment
# with Zeo++ `network` available in PATH, e.g. via `conda install -c conda-forge zeopp-lsmo`).

ROOT=${PRO_MOF_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
cd "$ROOT"

MOFFLOW2_COMMIT="385a5a7c66a34596cf6dd2c3ba6946a61389ad66"
MOFDIFF_COMMIT="b89a471488ae739ca5583dd5c6cb4be940afa286"

echo "=== [1/4] Cloning pinned upstream reference repositories (MOFFlow-2 & MOFDiff) ==="
mkdir -p "$ROOT/references"
if [ ! -d "$ROOT/references/MOFFlow-2" ]; then
  git clone https://github.com/nayoung10/MOFFlow-2.git "$ROOT/references/MOFFlow-2"
  git -C "$ROOT/references/MOFFlow-2" checkout --detach "$MOFFLOW2_COMMIT"
else
  cur=$(git -C "$ROOT/references/MOFFlow-2" rev-parse HEAD)
  if [ "$cur" != "$MOFFLOW2_COMMIT" ]; then
    echo "[ERROR] references/MOFFlow-2 is at $cur (expected $MOFFLOW2_COMMIT)" >&2
    exit 1
  fi
fi
if [ ! -d "$ROOT/references/mofdiff" ]; then
  git clone https://github.com/microsoft/mofdiff.git "$ROOT/references/mofdiff"
  git -C "$ROOT/references/mofdiff" checkout --detach "$MOFDIFF_COMMIT"
else
  cur=$(git -C "$ROOT/references/mofdiff" rev-parse HEAD)
  if [ "$cur" != "$MOFDIFF_COMMIT" ]; then
    echo "[ERROR] references/mofdiff is at $cur (expected $MOFDIFF_COMMIT)" >&2
    exit 1
  fi
fi

echo "=== [2/4] Installing PRO-MOF Python dependencies ==="
pip install -r "$ROOT/requirements.txt"
pip install --no-deps -e "$ROOT/references/MOFFlow-2"
pip install --no-deps -e "$ROOT/references/mofdiff"
pip install --no-deps -e "$ROOT"

echo "=== [3/4] Verifying core imports & Zeo++ binary ==="
python -c '
import importlib.metadata as meta
import torch, torch_geometric, fairchem, pymatgen, ase, rdkit, x_transformers, roma, lmdb
print(
    "Imports OK | torch:", torch.__version__,
    "| cuda:", torch.cuda.is_available(),
    "| fairchem-core:", meta.version("fairchem-core"),
)
'
command -v network >/dev/null && echo "Zeo++ binary OK: $(command -v network)" || echo "[WARN] Zeo++ 'network' binary not found in PATH (install via: conda install -c conda-forge zeopp-lsmo)"

echo "=== [4/4] Running unit tests ==="
python "$ROOT/tests/test_advantage.py"
python "$ROOT/tests/test_core_pipeline.py"
echo "PRO_MOF_SETUP_COMPLETE"
