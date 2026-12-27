"""Same-host, trusted job only. Map a dead owner's allocations read-only."""
import os
import pickle
import socket
import struct
from pathlib import Path

from .control import socket_prefix, attempt_dir
from .protocol import MAX_MESSAGE, TensorRef, decode, peer_pid


def exact(sock, n):
    data = bytearray()
    while len(data) < n:
        chunk = sock.recv(min(65536, n - len(data)))
        if not chunk:
            raise EOFError("short remap manifest")
        data.extend(chunk)
    return data


def publish(sock, state, alive, request):
    if state.safe_boundary(alive) != request['boundary']:
        raise ValueError("commit changed")
    manifest = state.manifest
    ids = sorted({ref.allocation for ref in manifest['references'] if ref.span})
    sizes = {i: state.allocations[i][1] for i in ids}
    if not set(ids).issubset(state.handles):
        raise ValueError("missing retained allocation handle")
    blob = pickle.dumps((request, manifest, sizes), protocol=5)
    if len(blob) > MAX_MESSAGE:
        raise ValueError("oversized remap manifest")
    sock.sendall(struct.pack('!Q', len(blob)) + blob)
    for i in ids:
        if socket.send_fds(sock, [b'D'], [state.handles[i]]) != 1:
            raise IOError("handle transfer failed")


def receive(sock, request, driver, device, *, project=None, stats=None):
    """Optionally select a flat mapping of TensorRefs and CPU fields before import."""
    length, = struct.unpack('!Q', exact(sock, 8))
    if not 0 < length <= MAX_MESSAGE:
        raise ValueError("invalid remap manifest")
    identity, manifest, sizes = pickle.loads(exact(sock, length))
    if identity != request or manifest['boundary'] != request['boundary']:
        raise ValueError("wrong export identity")
    refs = manifest['references']
    if set(sizes) != {r.allocation for r in refs if r.span}:
        raise ValueError("allocation inventory mismatch")
    def validate(payload):
        if payload['rank'] != request['rank'] or payload['boundary'] != request['boundary']:
            raise ValueError("unexpected payload")
        payload['generation'] = request['generation']
        return payload

    required = set(sizes)
    if project is not None:
        metadata = validate(decode(manifest['blob'], refs, lambda ref: ref))
        fields = project(metadata)
        needed = dict.fromkeys(v for v in fields.values() if isinstance(v, TensorRef))
        if not refs.issuperset(needed):
            raise ValueError("unknown projected reference")
        required = {r.allocation for r in needed if r.span}

    allocations = {}
    copied_bytes = copied_tensors = 0
    try:
        for i, size in sizes.items():
            msg, fds, flags, _ = socket.recv_fds(sock, 1, 1)
            try:
                if msg != b'D' or len(fds) != 1 or flags & socket.MSG_CTRUNC:
                    raise ValueError("missing allocation descriptor")
                # Drain and close even unused descriptors on this one-shot socket.
                if i in required:
                    allocations[i] = driver.import_fd(fds[0], size, device)
            finally:
                for fd in fds:
                    os.close(fd)

        def read(ref):
            nonlocal copied_bytes, copied_tensors
            if ref.span and (ref.offset < 0 or ref.span < 0 or
                             ref.offset + ref.span > sizes[ref.allocation]):
                raise ValueError("out-of-range GPU read")
            copied_bytes += ref.span
            copied_tensors += 1
            return driver.copy_device(allocations.get(ref.allocation), ref, device)

        from contextlib import nullcontext
        with driver.device_batch(device) if hasattr(driver, 'device_batch') else nullcontext():
            if project is None:
                payload = validate(decode(manifest['blob'], refs, read))
            else:
                tensors = {ref: read(ref) for ref in needed}
                payload = {k: tensors[v] if isinstance(v, TensorRef) else v
                           for k, v in fields.items()}
        if stats is not None:
            stats.update(mapped_bytes=sum(sizes[i] for i in allocations),
                         mapped_allocations=len(allocations), copied_bytes=copied_bytes,
                         copied_tensors=copied_tensors)
        return payload
    finally:
        for allocation in allocations.values():
            driver.release(allocation)


def request_remap(root, restart, token, *, rank, generation, boundary, driver, device, timeout=120,
                  project=None, stats=None):
    import json
    attempt_dir(root, restart, token)
    prefix = Path(socket_prefix(root, restart))
    paths = list(prefix.parent.glob(prefix.name + f'{rank}-vmm-*.sock'))
    if len(paths) != 1 or not generation:
        raise ValueError("ambiguous keeper or missing generation")
    req = dict(token=token, scope='rank', rank=rank, generation=generation,
               boundary=boundary, timeout=timeout, remap=True)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect(str(paths[0]))
        peer_pid(sock)
        sock.sendall(json.dumps(req, allow_nan=False).encode() + b'\n')
        return receive(sock, req, driver, device, project=project, stats=stats)
