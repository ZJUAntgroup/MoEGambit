#!/usr/bin/env bash
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CODE_DIR="${CODE_DIR:-$(cd "$HERE/../.." && pwd)}"
export PYTHONPATH="$CODE_DIR/src:$CODE_DIR/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}"
if [[ "${1:-}" == --check-runtime && $# == 1 ]]; then
  cd "$CODE_DIR"
  exec "${PYTHON:-python3}" -u "$HERE/mfu_runtime.py"
fi
export LOG_DIR="${LOG_DIR:-/personal/111result/mfu64}"
export RUN_ID="${RUN_ID:-mfu64_edp2_01}"
export STORAGE_ROOT="${STORAGE_ROOT:-/zds/moegambit/mfu64}"
export CKPT_ROOT="${CKPT_ROOT:-$STORAGE_ROOT/checkpoints/$RUN_ID}"
export DATA_CACHE_ROOT="${DATA_CACHE_ROOT:-$STORAGE_ROOT/data-cache/$RUN_ID}"
# Match the pinned dataset in Top-k's math_review_env.sh, not its older web_mix default.
export DATA_PATH="${DATA_PATH:-/zds/datasets/train/data_text_document}"
export TOPK_DIR="${TOPK_DIR:-$(dirname "$CODE_DIR")/Top-k}"
if [[ -z "${TOKENIZER_DIR:-}" ]]; then
  if [[ -d "$TOPK_DIR/assets/tokenizer" ]]; then
    export TOKENIZER_DIR="$TOPK_DIR/assets/tokenizer"
  else
    export TOKENIZER_DIR="$CODE_DIR/tokenizer"
  fi
fi
RUNTIME_CACHE="$STORAGE_ROOT/runtime-cache/$RUN_ID/node_${NODE_RANK:-0}"
cache_under_zds() {
  local key="$1" leaf="$2"
  case "${!key:-}" in
    /mnt|/mnt/*) echo "Retired mount in $key: ${!key}; unset it before launching." >&2; exit 2;;
    /zds/*) ;;
    *) printf -v "$key" '%s' "$RUNTIME_CACHE/$leaf";;
  esac
  export "$key"
}
cache_under_zds HF_HOME huggingface
cache_under_zds TORCH_HOME torch
cache_under_zds TORCH_EXTENSIONS_DIR torch-extensions
cache_under_zds CUDA_CACHE_PATH cuda
cache_under_zds XDG_CACHE_HOME xdg
if [[ -n "${PYTHONDONTWRITEBYTECODE:-}" ]]; then
  # Do not redirect Python's import cache lookups to shared storage when
  # the caller has explicitly disabled writing bytecode.
  unset PYTHONPYCACHEPREFIX
else
  cache_under_zds PYTHONPYCACHEPREFIX pycache
fi
export MFU64_LOCAL_COMPILER_CACHE="${MFU64_LOCAL_COMPILER_CACHE:-0}"
case "$MFU64_LOCAL_COMPILER_CACHE" in
  0)
    cache_under_zds TORCHINDUCTOR_CACHE_DIR torchinductor
    cache_under_zds TRITON_CACHE_DIR triton
    cache_under_zds TMPDIR tmp
    ;;
  1) ;;  # Set private paths after validating the shared storage configuration.
  *) echo 'MFU64_LOCAL_COMPILER_CACHE must be 0 or 1' >&2; exit 2;;
esac
for path_key in DATA_PATH TOKENIZER_DIR STORAGE_ROOT CKPT_ROOT DATA_CACHE_ROOT LOG_DIR HF_HOME TORCH_HOME TORCH_EXTENSIONS_DIR CUDA_CACHE_PATH XDG_CACHE_HOME; do
  case "${!path_key}" in
    /mnt|/mnt/*) echo "Retired mount in $path_key: ${!path_key}; unset it and use /zds for data/large files or /personal for logs." >&2; exit 2;;
  esac
done
for path_key in DATA_PATH STORAGE_ROOT CKPT_ROOT DATA_CACHE_ROOT HF_HOME TORCH_HOME TORCH_EXTENSIONS_DIR CUDA_CACHE_PATH XDG_CACHE_HOME; do
  case "${!path_key}" in
    /zds/*) ;;
    *) echo "$path_key must be under /zds: ${!path_key}; unset stale exported values." >&2; exit 2;;
  esac
done
case "$LOG_DIR" in /personal/*) ;; *) echo 'LOG_DIR must be under /personal' >&2; exit 2;; esac
: "${MASTER_ADDR:?Set the same routable node-0 address on all 8 nodes}"
: "${NODE_RANK:?Set NODE_RANK=0..7 on each node}"
: "${DATA_PATH:?Set the indexed training-data prefix}"
: "${TOKENIZER_DIR:?Set the HuggingFace tokenizer directory}"
dry_run=0
if [[ " $* " == *" --dry-run "* ]]; then
  dry_run=1
fi
if [[ "$dry_run" == 0 ]]; then
  [[ -f "$DATA_PATH.idx" && -f "$DATA_PATH.bin" ]] || {
    echo "Indexed dataset missing: $DATA_PATH.idx or $DATA_PATH.bin; set DATA_PATH to the Top-k /zds prefix." >&2; exit 2;
  }
  [[ -d "$TOKENIZER_DIR" ]] || { echo "Missing tokenizer: $TOKENIZER_DIR; set TOKENIZER_DIR to Top-k/assets/tokenizer." >&2; exit 2; }
fi
if [[ "$MFU64_LOCAL_COMPILER_CACHE" == 1 ]]; then
  if [[ "$dry_run" == 1 ]]; then
    compiler_cache=/tmp/moegambit-mfu64-preview
  else
    compiler_cache=$(mktemp -d /tmp/moegambit-mfu64.XXXXXXXX)
  fi
  export TORCHINDUCTOR_CACHE_DIR="$compiler_cache/torchinductor"
  export TRITON_CACHE_DIR="$compiler_cache/triton"
  export TMPDIR="$compiler_cache/tmp"
fi
if [[ "$dry_run" == 0 ]]; then
  mkdir -p "$CKPT_ROOT" "$DATA_CACHE_ROOT" "$HF_HOME" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME" "$TMPDIR"
  if [[ -n "${PYTHONPYCACHEPREFIX:-}" ]]; then
    mkdir -p "$PYTHONPYCACHEPREFIX"
  fi
else
  export PYTHONDONTWRITEBYTECODE=1
fi
printf '[mfu64-storage] data=%s tokenizer=%s ckpt=%s data_cache=%s runtime_cache=%s logs=%s\n' \
  "$DATA_PATH" "$TOKENIZER_DIR" "$CKPT_ROOT" "$DATA_CACHE_ROOT" "$RUNTIME_CACHE" "$LOG_DIR"
printf '[mfu64-compiler-cache] inductor=%s triton=%s tmp=%s\n' \
  "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$TMPDIR"
exec "${PYTHON:-python3}" -u "$HERE/mfu64.py" "$@"
