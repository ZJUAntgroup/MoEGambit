"""Small ctypes binding to the Driver API shim (no CUDA operations at import)."""

import ctypes as c
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


class Driver:
    STAGING_BYTES = 64 * 1024**2
    BATCH_REFS = 256
    pinned_staging_peak_bytes = 0

    def __init__(self, library):
        self.library = str(Path(library).resolve())
        self.lib = c.CDLL(self.library)
        signatures = {
            'vmm_error': (c.c_char_p, []),
            'vmm_configure': (c.c_int, [c.c_char_p]),
            'vmm_request': (c.c_int, [c.c_char_p, c.c_char_p, c.c_size_t]),
            'vmm_disconnect': (None, []),
            'vmm_locate': (
                c.c_int,
                [c.c_uint64, c.c_uint64, c.POINTER(c.c_uint64), c.POINTER(c.c_uint64)],
            ),
            'vmm_init': (c.c_int, [c.c_int]),
            'vmm_import': (
                c.c_int,
                [c.c_int, c.c_uint64, c.c_int, c.POINTER(c.c_uint64), c.POINTER(c.c_uint64)],
            ),
            'vmm_release': (c.c_int, [c.c_uint64, c.c_uint64, c.c_uint64]),
            'vmm_read': (c.c_int, [c.c_uint64, c.c_uint64, c.POINTER(c.c_void_p)]),
            'vmm_free_host': (c.c_int, [c.c_void_p]),
        }
        for name, (result, args) in signatures.items():
            function = getattr(self.lib, name)
            function.restype, function.argtypes = result, args
        self.read_batch = getattr(self.lib, 'vmm_read_batch', None)
        if self.read_batch is not None:
            vector = c.POINTER(c.c_uint64)
            self.read_batch.restype = c.c_int
            self.read_batch.argtypes = [
                vector,
                vector,
                vector,
                c.c_uint64,
                c.c_uint64,
                c.POINTER(c.c_void_p),
            ]

    def check(self, result):
        if result:
            raise RuntimeError(self.lib.vmm_error().decode())

    def request(self, header, body=b''):
        self.check(self.lib.vmm_request(header.encode(), body, len(body)))

    def locate(self, pointer, span, device):
        allocation, offset = c.c_uint64(), c.c_uint64()
        if self.lib.vmm_locate(pointer, span, c.byref(allocation), c.byref(offset)):
            raise ValueError('Checkpoint source is outside the exportable VMM pool')
        return allocation.value, offset.value

    def import_fd(self, fd, size, device):
        pointer, handle = c.c_uint64(), c.c_uint64()
        self.check(self.lib.vmm_import(fd, size, device, c.byref(pointer), c.byref(handle)))
        return pointer.value, size, handle.value

    def release(self, allocation):
        self.check(self.lib.vmm_release(*allocation))

    def read(self, allocation, ref):
        if not ref.span:
            import torch

            return torch.empty_strided(ref.shape, ref.stride, dtype=getattr(torch, ref.dtype))
        host = c.c_void_p()
        self.check(self.lib.vmm_read(allocation[0] + ref.offset, ref.span, c.byref(host)))
        self.pinned_staging_peak_bytes = max(self.pinned_staging_peak_bytes, ref.span)
        try:
            return self.clone_host(host.value, ref)
        finally:
            self.check(self.lib.vmm_free_host(host))

    @staticmethod
    def clone_host(address, ref):
        import torch

        array = (c.c_ubyte * ref.span).from_address(address)
        storage = torch.frombuffer(array, dtype=getattr(torch, ref.dtype))
        return torch.as_strided(storage, ref.shape, ref.stride).clone()

    def read_many(self, allocations, references):
        tensors = {}
        batch, offsets, size = [], [], 0

        pending = None
        pipeline = getattr(self, 'pipeline', False) and self.read_batch is not None
        pool = ThreadPoolExecutor(1, thread_name_prefix="vmm-host") if pipeline else None

        def drain():
            nonlocal pending
            if pending is None:
                return
            future, host, _ = pending
            pending = None
            try:
                tensors.update(future.result())
            finally:
                self.check(self.lib.vmm_free_host(host))

        def clone(address, items):
            return {ref: self.clone_host(address + offset, ref) for ref, offset in items}

        def flush():
            nonlocal pending
            if not batch:
                return
            if size > self.STAGING_BYTES:
                drain()
            vector = c.c_uint64 * len(batch)
            pointers = vector(*(allocations[ref.allocation][0] + ref.offset for ref in batch))
            spans = vector(*(ref.span for ref in batch))
            host = c.c_void_p()
            # The CUDA context stays on this thread. The previous host clone
            # can progress while the driver fills a second pinned allocation.
            self.check(
                self.read_batch(pointers, spans, vector(*offsets), len(batch), size, c.byref(host))
            )
            try:
                peak = size + (pending[2] if pending else 0)
                self.pinned_staging_peak_bytes = max(self.pinned_staging_peak_bytes, peak)
                drain()
                items = tuple(zip(batch, offsets))
                if pool and size <= self.STAGING_BYTES:
                    pending = (pool.submit(clone, host.value, items), host, size)
                    host = None
                else:
                    tensors.update(clone(host.value, items))
            finally:
                if host is not None:
                    self.check(self.lib.vmm_free_host(host))

        try:
            for ref in sorted(set(references), key=lambda ref: (ref.allocation, ref.offset)):
                if not ref.span or self.read_batch is None:
                    tensors[ref] = self.read(allocations.get(ref.allocation), ref)
                    continue
                offset = (size + 63) // 64 * 64
                if batch and (offset + ref.span > self.STAGING_BYTES or len(batch) >= self.BATCH_REFS):
                    flush()
                    batch, offsets, offset = [], [], 0
                batch.append(ref)
                offsets.append(offset)
                size = offset + ref.span
            flush()
        finally:
            if pool:
                pool.shutdown(wait=True)
            drain()
        return tensors

    def device_batch(self, device):
        from contextlib import contextmanager
        import os

        @contextmanager
        def batch():
            if os.getenv("MEGATRON_VMM_BATCH_D2D") != "1":
                yield
                return
            import torch
            stream = torch.cuda.current_stream(device)
            enqueue = self.lib.vmm_enqueue_device
            enqueue.argtypes = [c.c_uint64] * 4
            enqueue.restype = c.c_int
            if getattr(self, "_batch", None) is not None:
                raise RuntimeError("nested device batch")
            self._batch = (stream, enqueue)
            try:
                yield
            finally:
                self._batch = None
                stream.synchronize()

        return batch()

    def copy_device(self, allocation, ref, device):
        import torch
        dtype = getattr(torch, ref.dtype)
        with torch.cuda.device(device):
            if not ref.span:
                return torch.empty_strided(ref.shape, ref.stride, device=f'cuda:{device}', dtype=dtype)
            item = dtype.itemsize
            if ref.span % item:
                raise ValueError("unaligned GPU span")
            dst = torch.empty(ref.span // item, dtype=dtype, device=f'cuda:{device}')
            if getattr(self, "_batch", None) is not None:
                stream, enqueue = self._batch
                self.check(enqueue(dst.data_ptr(), allocation[0] + ref.offset,
                                   ref.span, stream.cuda_stream))
                return dst.as_strided(ref.shape, ref.stride)
            copy = self.lib.vmm_copy_device
            copy.argtypes = [c.c_uint64] * 3
            copy.restype = c.c_int
            torch.cuda.current_stream().synchronize()
            self.check(copy(dst.data_ptr(), allocation[0] + ref.offset, ref.span))
            return dst.as_strided(ref.shape, ref.stride)
