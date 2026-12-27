#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
RUN_ID=${RUN_ID:-vmm_$(date +%Y%m%d_%H%M%S)_$$}
[[ "$RUN_ID" =~ ^[a-zA-Z0-9_-]+$ ]]
ROOT="/personal/111result/moegambit_validation/$RUN_ID"
mkdir -p "$(dirname "$ROOT")"
mkdir -m 700 "$ROOT"
echo "$ROOT"
exec > >(tee "$ROOT/validation.log") 2>&1
trap 'echo "FAILED line=$LINENO command=$BASH_COMMAND" >&2' ERR
export LIBRARY="$ROOT/allocator.so"
export MEGATRON_VMM_KEEPER_LOG_DIR="$ROOT"
python3 -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()'
nvidia-smi -L
python3 -m pytest -q tests/unit/test_remap_recovery.py tests/unit/test_multisource.py tests/test_zero2_memory_checkpoint.py
python3 -m vmm_checkpoint.build --output "$LIBRARY"
python3 examples/vmm/check_remap.py --library "$LIBRARY" --root "$ROOT/smoke"
COUNT=${COUNT:-64}
python3 examples/vmm/benchmark.py --library "$LIBRARY" --root "$ROOT/bench" \
    --count "$COUNT" --width "${WIDTH:-262144}" --repeats "${REPEATS:-5}" \
    --subset-count "${SUBSET_COUNT:-$(((COUNT+7)/8))}"
if [[ "${REJOIN:-0}" == 1 ]]; then
    python3 -c 'import torch; assert torch.cuda.device_count() >= 2'
    MEGATRON_VMM_BATCH_D2D=1 python3 examples/vmm/rejoin.py "$ROOT/rejoin"
fi
touch "$ROOT/PASSED"
