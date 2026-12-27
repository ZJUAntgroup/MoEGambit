#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${RUN_ID:?Set a fresh RUN_ID}" "${BACKEND:=nccl}"
[[ "$RUN_ID" =~ ^[A-Za-z0-9_-]+$ ]] || exit 2
[[ ${WORLD_SIZE:-1} == 1 && ${NODE_RANK:-0} == 0 ]] || {
    echo "Run once on one host, outside torchrun." >&2
    exit 2
}
for arg in "$@"; do
    case "$arg" in --root*|--backend*) echo 'Use RUN_ID and BACKEND.' >&2; exit 2;; esac
done
base=/personal/111result/moegambit_compare
root=$base/$RUN_ID
mkdir -p "$base"
mkdir "$root"
exec > >(tee "$root/launcher.log") 2>&1
trap 'echo "FAILED line=$LINENO command=$BASH_COMMAND" >&2' ERR
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ ${VMM:-0} == 1 ]]; then
    [[ "$BACKEND" == nccl ]] || { echo "VMM requires NCCL" >&2; exit 2; }
    python3 -m vmm_checkpoint.build --output "$root/allocator.so"
    set -- --same-device --library "$root/allocator.so" "$@"
fi
python3 -u examples/recovery_compare/failstop.py --backend "$BACKEND" --root "$root/run" "$@"
python3 examples/recovery_compare/report.py "$root/run" | tee "$root/report.md"
