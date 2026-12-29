#!/usr/bin/env bash
set -euo pipefail

BASE=${PRO_MOF_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
if [ -f "$BASE/.env" ]; then
  set -a && source "$BASE/.env" && set +a
fi

if [ -z "${HF_TOKEN:-}" ]; then
  echo "[ERROR] HF_TOKEN is not set. Copy .env.example to .env and add your Hugging Face token (with access to facebook/UMA)." >&2
  exit 1
fi

umask 077
HDR_FILE=$(mktemp)
trap 'rm -f "$HDR_FILE"' EXIT
printf 'header = "Authorization: Bearer %s"\n' "$HF_TOKEN" > "$HDR_FILE"

dl() {
  local url=$1
  local dest=$2
  local auth=$3
  local expect_min=$4
  mkdir -p "$(dirname "$dest")"
  if [ -f "$dest" ] && [ "$(wc -c < "$dest")" -ge "$expect_min" ]; then
    echo "[SKIP-OK] $dest ($(du -h "$dest" | cut -f1))"
    return 0
  fi
  echo "[DL] $dest"
  for attempt in $(seq 1 15); do
    if [ "$auth" = "1" ]; then
      if curl --http1.1 -fSL -C - --connect-timeout 20 --speed-limit 20000 --speed-time 30 -K "$HDR_FILE" -o "$dest" "$url"; then
        echo "[DONE] $dest ($(du -h "$dest" | cut -f1))"
        return 0
      fi
    else
      if curl --http1.1 -fSL -C - --connect-timeout 20 --speed-limit 20000 --speed-time 30 -o "$dest" "$url"; then
        echo "[DONE] $dest ($(du -h "$dest" | cut -f1))"
        return 0
      fi
    fi
    echo "[RETRY $attempt] $dest"
    sleep 2
  done
  echo "[FAILED] $dest"
  return 1
}

PIDS=()
dl "https://huggingface.co/facebook/UMA/resolve/main/checkpoints/uma-s-1p1.pt" "$BASE/checkpoints/uma/checkpoints/uma-s-1p1.pt" 1 1170000000 & PIDS+=($!)
dl "https://huggingface.co/facebook/UMA/resolve/main/references/form_elem_refs.yaml" "$BASE/checkpoints/uma/references/form_elem_refs.yaml" 1 500 & PIDS+=($!)
dl "https://huggingface.co/nayoung10/mofflow2-ckpt/resolve/main/gen/sp_module/sp_module_ckpt.tar.gz" "$BASE/checkpoints/mofflow2/gen/sp_module/sp_module_ckpt.tar.gz" 0 1580000000 & PIDS+=($!)
dl "https://huggingface.co/nayoung10/mofflow2-ckpt/resolve/main/gen/seq_module_conditional/seq_module_conditional_ckpt.tar.gz" "$BASE/checkpoints/mofflow2/gen/seq_module_conditional/seq_module_conditional_ckpt.tar.gz" 0 10000000 & PIDS+=($!)
dl "https://huggingface.co/nayoung10/mofflow2-ckpt/resolve/main/gen/seq_module_unconditional/seq_module_unconditional_ckpt.tar.gz" "$BASE/checkpoints/mofflow2/gen/seq_module_unconditional/seq_module_unconditional_ckpt.tar.gz" 0 10000000 & PIDS+=($!)
dl "https://huggingface.co/datasets/nayoung10/mofflow2-data/resolve/main/metals/metal_lib_train.pkl" "$BASE/data/mofflow2/metals/metal_lib_train.pkl" 0 40000000 & PIDS+=($!)
dl "https://huggingface.co/datasets/nayoung10/mofflow2-data/resolve/main/seqs/vocab.json" "$BASE/data/mofflow2/seqs/vocab.json" 0 100 & PIDS+=($!)
dl "https://huggingface.co/datasets/nayoung10/mofflow2-data/resolve/main/seqs/seqs_data.tar.gz" "$BASE/data/mofflow2/seqs/seqs_data.tar.gz" 0 8000000 & PIDS+=($!)
dl "https://huggingface.co/datasets/nayoung10/mofflow2-data/resolve/main/splits.tar.gz" "$BASE/data/mofflow2/splits.tar.gz" 0 1800000 & PIDS+=($!)
dl "https://huggingface.co/datasets/nayoung10/mofflow2-data/resolve/main/lmdb/gen/val.tar.gz" "$BASE/data/mofflow2/lmdb/gen/val.tar.gz" 0 110000000 & PIDS+=($!)
dl "https://huggingface.co/datasets/nayoung10/mofflow2-data/resolve/main/lmdb/gen/train.tar.gz" "$BASE/data/mofflow2/lmdb/gen/train.tar.gz" 0 2010000000 & PIDS+=($!)
dl "https://github.com/uowoolab/MEPO-ML/releases/download/v2.0.0/MEPO-ML.zip" "$BASE/tools/MEPO-ML.zip" 0 70000000 & PIDS+=($!)

DL_FAILED=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    DL_FAILED=1
  fi
done
if [ "$DL_FAILED" -ne 0 ]; then
  echo "[ERROR] One or more asset downloads failed. Check your network and HF_TOKEN (with facebook/UMA access)." >&2
  exit 1
fi

echo "=== EXTRACTING ARCHIVES ==="
tar -xzf "$BASE/checkpoints/mofflow2/gen/sp_module/sp_module_ckpt.tar.gz" -C "$BASE/checkpoints/mofflow2/gen/sp_module/"
tar -xzf "$BASE/checkpoints/mofflow2/gen/seq_module_conditional/seq_module_conditional_ckpt.tar.gz" -C "$BASE/checkpoints/mofflow2/gen/seq_module_conditional/"
tar -xzf "$BASE/checkpoints/mofflow2/gen/seq_module_unconditional/seq_module_unconditional_ckpt.tar.gz" -C "$BASE/checkpoints/mofflow2/gen/seq_module_unconditional/"
tar -xzf "$BASE/data/mofflow2/seqs/seqs_data.tar.gz" -C "$BASE/data/mofflow2/seqs/"
tar -xzf "$BASE/data/mofflow2/splits.tar.gz" -C "$BASE/data/mofflow2/"
tar -xzf "$BASE/data/mofflow2/lmdb/gen/val.tar.gz" -C "$BASE/data/mofflow2/lmdb/gen/"
tar -xzf "$BASE/data/mofflow2/lmdb/gen/train.tar.gz" -C "$BASE/data/mofflow2/lmdb/gen/"
python3 - "$BASE/tools/MEPO-ML.zip" "$BASE/tools/MEPO-ML" << 'PY'
import shutil, sys, tempfile, zipfile
from pathlib import Path
zpath, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory() as tmp:
    with zipfile.ZipFile(zpath, "r") as zf:
        zf.extractall(tmp)
    mepo_py = next(Path(tmp).rglob("mepoml.py"))
    for item in mepo_py.parent.iterdir():
        target = dst / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)
PY
echo "ALL_ASSETS_READY"
