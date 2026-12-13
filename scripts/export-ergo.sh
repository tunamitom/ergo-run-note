#!/usr/bin/env bash
# export-ergo.sh — Reproducible TP8-Attn + EP8-MoE + native/CSF + MXFP8-Proj + 8k + DSpark FLARE export for Amazon-FMR/Ergo.
#
# Env overrides:
#   MODEL_DIR=/opt/models/ergo                  (must contain dspark/ symlink or dir from Amazon-FMR/Ergo-dspark)
#   IGNITION_BIN=$HOME/ergo-build/venv/bin/ignition
#   FLARE_CONFIG=$HOME/.config/flare/config.toml
#   OUT_DIR=/core/ergo-tp8-ep8-native-mxfp8-8k-ring
#   GPU_LIST=0,1,2,3,4,5,6,7
#   B12X_PCIE_DMA_FP8=ring                      (0 = lossless BF16; ring = 0.50x FP8 ring; mx_a2a = 0.50x MXFP8 a2a)
#   EXPERT_PARALLEL=1                           (1 = TP8-Attn + EP8-MoE; 0 = Pure-TP8)
#   MXFP8_PROJECTIONS=1                         (1 = quantize BF16 qkv/o/shared/dense-MLP to MXFP8; 0 = BF16)
#   SCALE_COMPRESSION=native                    (native = max lossless speed; csf = max GPU KV capacity)
#   WITH_DSPARK=1                               (1 = include Ergo-dspark; 0 = --no-mtp)
#   MTP_ONLY=1                                  (1 = MTP-only default; 0 = --include-no-mtp)
#   MAX_CONCURRENCY=32
#   SPEC_GRAPH_BUDGET=96                        (optional; 96 gives finer C=16/C=32 buckets -> 144 graphs/rank)
#   SPEC_TOKEN_CAP=192                          (optional; 192 enables >3 drafts/req at C=32 with MTP_VERIF_BUDGET=192)
#   PREFILL_CHUNK_SIZE=8192
#   AUTOTUNE_EFFORT=default                     (default | audit | off)
#   LOCK_GPU_CLOCKS=1
#   COMPILE_WORKERS=32
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/opt/models/ergo}"
IGNITION_BIN="${IGNITION_BIN:-$HOME/ergo-build/venv/bin/ignition}"
FLARE_CONFIG="${FLARE_CONFIG:-$HOME/.config/flare/config.toml}"
DEV_PUB="${DEV_PUB:-$HOME/.config/flare/development-publisher.json}"
GPU_LIST="${GPU_LIST:-0,1,2,3,4,5,6,7}"

EXPERT_PARALLEL="${EXPERT_PARALLEL:-1}"
MXFP8_PROJECTIONS="${MXFP8_PROJECTIONS:-1}"
B12X_PCIE_DMA_FP8="${B12X_PCIE_DMA_FP8:-ring}"
SCALE_COMPRESSION="${SCALE_COMPRESSION:-native}"
WITH_DSPARK="${WITH_DSPARK:-1}"
MTP_ONLY="${MTP_ONLY:-1}"
DRAFT_BODY_QUANT="${DRAFT_BODY_QUANT:-mxfp8}"
DRAFT_HEAD_QUANT="${DRAFT_HEAD_QUANT:-}"        # empty = share exact BF16 weights.head (+264 MiB/GPU, faster C=16)
MARKOV_HEAD_QUANT="${MARKOV_HEAD_QUANT:-fp8}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-32}"
SPEC_GRAPH_BUDGET="${SPEC_GRAPH_BUDGET:-96}"
SPEC_TOKEN_CAP="${SPEC_TOKEN_CAP:-192}"
PREFILL_CHUNK_SIZE="${PREFILL_CHUNK_SIZE:-8192}"
AUTOTUNE_EFFORT="${AUTOTUNE_EFFORT:-default}"
LOCK_GPU_CLOCKS="${LOCK_GPU_CLOCKS:-1}"
COMPILE_WORKERS="${COMPILE_WORKERS:-32}"
OUT_DIR="${OUT_DIR:-/core/ergo-tp8-ep8-${SCALE_COMPRESSION}-mxfp8-8k-${B12X_PCIE_DMA_FP8}}"

[ -x "$IGNITION_BIN" ] || { echo "FATAL: ignition missing at $IGNITION_BIN" >&2; exit 1; }
[ -f "$MODEL_DIR/config.json" ] || { echo "FATAL: $MODEL_DIR/config.json missing" >&2; exit 1; }

# Raise OS open-file & memlock limits (fail-fast to avoid EMFILE hours into export)
sudo -n prlimit --pid=$$ --memlock=unlimited --nofile=1048576:1048576 2>/dev/null \
  || ulimit -n 524288 2>/dev/null || ulimit -n 65536 2>/dev/null || true
cur_nofile="$(ulimit -n)"
if [ "$cur_nofile" -lt 65536 ]; then
  echo "FATAL: open-file soft limit too low ($cur_nofile < 65536); raise nofile before exporting" >&2
  exit 1
fi
echo "OS limits: nofile=$cur_nofile memlock=$(ulimit -l)"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_LIST"
export B12X_PCIE_DMA_FP8

if [ "$LOCK_GPU_CLOCKS" = "1" ]; then
  trap 'sudo -n nvidia-smi -i "$GPU_LIST" -rgc >/dev/null 2>&1 || true' EXIT
fi

EXTRA_ARGS=()
if [ "$WITH_DSPARK" = "0" ]; then
  EXTRA_ARGS+=(--no-mtp)
else
  [ -f "$MODEL_DIR/dspark/config.json" ] || { echo "FATAL: missing $MODEL_DIR/dspark/config.json (download Amazon-FMR/Ergo-dspark and link into $MODEL_DIR/dspark)" >&2; exit 1; }
  [ -f "$MODEL_DIR/dspark/model.safetensors" ] || { echo "FATAL: missing $MODEL_DIR/dspark/model.safetensors" >&2; exit 1; }
  dspark_sz="$(stat -Lc%s "$MODEL_DIR/dspark/model.safetensors")"
  [ "$dspark_sz" = "6476228114" ] || { echo "FATAL: Ergo-dspark model.safetensors wrong size ($dspark_sz != 6476228114)" >&2; exit 1; }
  echo "Ergo-dspark verified: $MODEL_DIR/dspark ($dspark_sz bytes)"
  [ -n "$DRAFT_BODY_QUANT" ] && EXTRA_ARGS+=(--draft-body-quantization "$DRAFT_BODY_QUANT")
  [ -n "$DRAFT_HEAD_QUANT" ] && EXTRA_ARGS+=(--draft-head-quantization "$DRAFT_HEAD_QUANT")
  [ -n "$MARKOV_HEAD_QUANT" ] && EXTRA_ARGS+=(--markov-head-quantization "$MARKOV_HEAD_QUANT")
  [ "$MTP_ONLY" = "0" ] && EXTRA_ARGS+=(--include-no-mtp)
fi
[ "$EXPERT_PARALLEL" = "1" ] && EXTRA_ARGS+=(--expert-parallel)
[ "$MXFP8_PROJECTIONS" = "1" ] && EXTRA_ARGS+=(--mxfp8-projections)
[ -n "$SPEC_GRAPH_BUDGET" ] && EXTRA_ARGS+=(--speculative-graph-budget "$SPEC_GRAPH_BUDGET")
[ -n "$SPEC_TOKEN_CAP" ] && EXTRA_ARGS+=(--speculative-token-capacity "$SPEC_TOKEN_CAP")
[ "$LOCK_GPU_CLOCKS" = "1" ] && EXTRA_ARGS+=(--lock-gpu-clocks)

echo "Exporting Ergo: GPUs=$GPU_LIST EP=$EXPERT_PARALLEL MXFP8_PROJ=$MXFP8_PROJECTIONS CHUNK=$PREFILL_CHUNK_SIZE SCALE=$SCALE_COMPRESSION DMA_FP8=$B12X_PCIE_DMA_FP8 C=$MAX_CONCURRENCY BUDGET=${SPEC_GRAPH_BUDGET:-default} CAP=${SPEC_TOKEN_CAP:-default}"

"$IGNITION_BIN" export "$MODEL_DIR" \
  --config "$FLARE_CONFIG" \
  --gpus 0,1,2,3,4,5,6,7 \
  --max-concurrency "$MAX_CONCURRENCY" \
  --prefill-chunk-size "$PREFILL_CHUNK_SIZE" \
  --expert-scale-compression "$SCALE_COMPRESSION" \
  --autotune-effort "$AUTOTUNE_EFFORT" \
  --compile-workers "$COMPILE_WORKERS" \
  --verbose \
  "${EXTRA_ARGS[@]}"

CORE_CACHE="$(python3 - "$FLARE_CONFIG" <<'PY'
import sys, tomllib
cfg = tomllib.load(open(sys.argv[1], "rb"))
print(cfg.get("paths", {}).get("core_cache", ""))
PY
)"
LATEST="$(ls -1dt "$CORE_CACHE"/models/ergo/gb202-tp8-* "$CORE_CACHE"/models/Ergo/gb202-tp8-* 2>/dev/null | head -n1 || true)"
if [ -n "$LATEST" ] && [ -f "$LATEST/model.safetensors" ]; then
  [ -e "$OUT_DIR" ] && mv "$OUT_DIR" "${OUT_DIR}.bak-$(date +%Y%m%d%H%M%S)"
  cp -al "$LATEST" "$OUT_DIR"
  [ -f "$DEV_PUB" ] && cp -f "$DEV_PUB" "$OUT_DIR/publisher.json"
  echo "Published Ergo core package at $OUT_DIR (source: $LATEST)"
fi
