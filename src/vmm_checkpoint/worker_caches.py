"""Keep compiler cache publication private to each torchrun worker and experiment."""

import hashlib
import os
import re
import tempfile
from pathlib import Path
from typing import MutableMapping


def isolate_worker_caches(environ: MutableMapping[str, str] | None = None) -> dict[str, str]:
    """Configure before torch/Inductor/Triton import; do not delete existing caches.

    User cache paths are roots. A job namespace and global-rank directory prevent
    simultaneous os.replace of bundled kernels by workers on the same node.
    Repeated calls are idempotent, including inherited paths from an earlier worker.
    """
    env = os.environ if environ is None else environ
    rank = env.get('RANK')
    if rank is None:
        return {}
    if not rank.isdigit():
        raise ValueError('RANK must be a nonnegative integer for compiler cache isolation')
    session = (
        env.get('SUITE_ID') or env.get('RUN_ID') or env.get('TORCHELASTIC_RUN_ID') or 'torchrun'
    )
    endpoint = env.get('MASTER_ADDR', '') + ':' + env.get('MASTER_PORT', '')
    namespace = 'hang-job-' + hashlib.sha256((session + '|' + endpoint).encode()).hexdigest()[:12]
    default = Path(tempfile.gettempdir()) / f'hang-compile-{getattr(os, "getuid", lambda: 0)()}'
    result = {}
    for key, name in (('TRITON_CACHE_DIR', 'triton'), ('TORCHINDUCTOR_CACHE_DIR', 'inductor')):
        root = Path(env.get(key) or default / name)
        if re.fullmatch(r'worker-rank\d+', root.name) and re.fullmatch(
            r'hang-job-[0-9a-f]{12}', root.parent.name
        ):
            root = root.parent.parent
        path = str(root / namespace / f'worker-rank{int(rank)}')
        env[key] = path
        result[key] = path
    return result


def configure_worker_caches() -> None:
    """Set per-worker paths and emit one startup record, without creating directories."""
    paths = isolate_worker_caches()
    if paths:
        print(
            f"HANG_COMPILE_CACHE rank={os.environ['RANK']} "
            f"triton={paths['TRITON_CACHE_DIR']} inductor={paths['TORCHINDUCTOR_CACHE_DIR']}",
            flush=True,
        )
