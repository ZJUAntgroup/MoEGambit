#!/usr/bin/env bash
# Root entry point; accepts the EP_MASTER_*/SUITE_ID launch convention.
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CODE_DIR="${CODE_DIR:-$ROOT}"
export MASTER_ADDR="${EP_MASTER_ADDR:-${MASTER_ADDR:-}}"
export MASTER_PORT="${EP_MASTER_PORT:-${MASTER_PORT:-20170}}"
export RUN_ID="${SUITE_ID:-${RUN_ID:-mfu64_edp2_01}}"
export LOG_DIR="${LOG_DIR:-/personal/111result/mfu64}"
export NNODES=8 NPROC_PER_NODE=8
if [[ "${DRY_RUN:-0}" == "1" && $# == 0 ]]; then
  set -- --dry-run "$@"
fi
exec bash "$ROOT/examples/mfu64/run_mfu64_2h.sh" "$@"
