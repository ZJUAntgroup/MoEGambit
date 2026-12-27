"""Training-side allocator and metadata publisher; never saves GPU data itself."""

import json
import logging
import os
import pickle
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from .driver import Driver
from .protocol import MAX_MESSAGE, encode, process_identity

logger = logging.getLogger(__name__)
_client = None


class Client:
    def __init__(self, driver, device):
        self.driver, self.device = driver, device
        self.safe = False

    def bind(self, root, rank, size, restart):
        config = json.dumps(
            {
                'root': str(Path(root).absolute()),
                'rank': rank,
                'size': size,
                'restart': restart,
                'generation': os.environ.get('MEGATRON_VMM_GENERATION'),
            }
        ).encode()
        self.driver.request(f'BIND {len(config)}', config)

    def invalidate(self):
        if self.safe:
            self.driver.request('INVALIDATE')
            self.safe = False

    def publish(self, payload):
        def locate(pointer, span, device):
            if device != self.device:
                raise ValueError('Checkpoint contains a tensor on another GPU')
            return self.driver.locate(pointer, span, device)

        blob, references = encode(payload, locate)
        manifest = pickle.dumps(
            {'blob': blob, 'references': references, 'boundary': payload['boundary']}, protocol=5
        )
        if len(manifest) > MAX_MESSAGE:
            raise ValueError('Checkpoint metadata exceeds the keeper protocol limit')
        self.safe = True  # A lost ACK must still require an explicit revocation.
        self.driver.request(f'COMMIT {len(manifest)}', manifest)


def current():
    if _client is None:
        raise RuntimeError(
            'Start training with python -m vmm_checkpoint.launch before allocating model/optimizer tensors'
        )
    return _client


@contextmanager
def allocation_pool(library, device, ttl=600):
    """Wrap the entire training entry point, before allocating checkpoint sources."""
    import torch

    global _client
    if _client is not None:
        raise RuntimeError('VMM pool is already active')
    if sys.platform != 'linux':
        raise RuntimeError('VMM keeper requires Linux and POSIX CUDA allocation FDs')
    config = (
        os.environ.get('PYTORCH_ALLOC_CONF', '') + os.environ.get('PYTORCH_CUDA_ALLOC_CONF', '')
    ).replace(' ', '')
    if 'expandable_segments:True' in config or 'cudaMallocAsync' in config:
        raise ValueError('VMM pool requires native caching without expandable_segments')
    torch.cuda.set_device(device)
    directory = Path(tempfile.mkdtemp(prefix='vmm-ckpt-'))
    endpoint = directory / 'owner.sock'
    driver = Driver(library)
    log_root = os.environ.get('MEGATRON_VMM_KEEPER_LOG_DIR')
    if log_root:
        Path(log_root).mkdir(parents=True, exist_ok=True)
        log = Path(log_root) / f'rank{os.environ.get("RANK", device)}-{os.getpid()}.log'
    else:
        log = directory / 'keeper.log'
    with log.open('ab', buffering=0) as output:
        keeper = subprocess.Popen(
            [
                sys.executable,
                '-m',
                'vmm_checkpoint.keeper',
                '--endpoint',
                str(endpoint),
                '--owner',
                str(os.getpid()),
                '--owner-start',
                process_identity(os.getpid()),
                '--device',
                str(device),
                '--library',
                driver.library,
                '--ttl',
                str(ttl),
            ],
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    deadline = time.monotonic() + 120
    endpoint_bytes = os.fsencode(endpoint)
    while True:
        connected = driver.lib.vmm_configure(endpoint_bytes)
        if connected != 1:
            driver.check(connected)
            break
        if keeper.poll() is not None or time.monotonic() >= deadline:
            raise RuntimeError(f'VMM keeper startup failed; inspect {log}')
        time.sleep(0.05)
    allocator = torch.cuda.memory.CUDAPluggableAllocator(driver.library, 'vmm_malloc', 'vmm_free')
    pool = torch.cuda.MemPool(allocator.allocator())
    _client = Client(driver, device)
    logger.warning(
        'VMM keeper PID=%s log=%s; independent reference ACK required on each new segment',
        keeper.pid,
        log,
    )
    try:
        with torch.cuda.use_mem_pool(pool, device=device):
            yield _client
    finally:
        _client = None
        # Clean exit has no recoverable SAFE boundary after native close().
        # Abrupt exit/SIGKILL never reaches this path; its keeper stays alive.
        try:
            # PyTorch 2.6 MemPool holds a non-owning allocator pointer. Its
            # destructor invokes raw_delete: destroy it while allocator, the
            # CUDA shim and keeper are all alive, not during frame teardown.
            logger.info('VMM shutdown device=%s stage=pool_release', device)
            del pool
            logger.info('VMM shutdown device=%s stage=pool_released', device)
        finally:
            try:
                if keeper.poll() is None:
                    driver.request('CLOSE')
                    keeper.wait(timeout=5)
            finally:
                driver.lib.vmm_disconnect()
        logger.info('VMM shutdown device=%s stage=complete', device)
