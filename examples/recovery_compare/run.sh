#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${DEPS:=/zds/moegambit_compare_deps}"
: "${NNODES:=1}" "${NPROC_PER_NODE:=2}" "${NODE_RANK:=0}" "${BACKEND:=nccl}"
: "${RUN_ID:?Choose a fresh common RUN_ID on all nodes}"
[[ "$RUN_ID" =~ ^[A-Za-z0-9_-]+$ ]]
ROOT=/personal/111result/moegambit_compare/$RUN_ID
mkdir -p "$ROOT"
exec > >(tee -a "$ROOT/node_${NODE_RANK}.log") 2>&1
trap 'echo "FAILED line=$LINENO command=$BASH_COMMAND" >&2' ERR
CF="$DEPS/CheckFreq-ee4e3c1cdeeb330bfba997eed89b464ddeffc86d"
BC="$DEPS/ByteCheckpoint-6f00167c153f3e65a67240aaa5ef4850a1c740fd"
export PYTHONPATH="$PWD/src:$CF/src:$BC${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ "$NNODES" == 1 ]]; then
    [[ "$NODE_RANK" == 0 ]]
    rendezvous=(--standalone)
else
    : "${MASTER_ADDR:?Set MASTER_ADDR}" "${MASTER_PORT:?Set MASTER_PORT}"
    rendezvous=(--master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" --node-rank "$NODE_RANK")
fi
[[ ! -e "$ROOT/run" ]] || { echo 'Existing result directory. Use a fresh RUN_ID.' >&2; exit 1; }
python3 -m torch.distributed.run "${rendezvous[@]}" --nnodes "$NNODES" \
  --nproc-per-node "$NPROC_PER_NODE" examples/recovery_compare/compare.py \
  --backend "$BACKEND" --root "$ROOT/run" "$@"
