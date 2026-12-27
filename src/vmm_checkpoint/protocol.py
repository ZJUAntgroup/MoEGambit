"""Private local protocol; a CPU manifest contains no training virtual addresses."""

import array
import io
import os
import pickle
import socket
import struct
from dataclasses import dataclass

MAX_MESSAGE = 256 * 1024 * 1024


@dataclass(frozen=True)
class TensorRef:
    allocation: int
    offset: int
    span: int
    dtype: str
    shape: tuple
    stride: tuple


def process_identity(pid):
    """PID plus Linux start time; zombies count as exited and PID reuse is safe."""
    try:
        with open(f'/proc/{pid}/stat') as file:
            fields = file.read().rsplit(')', 1)[1].split()
        return None if fields[0] in ('Z', 'X') else fields[19]
    except FileNotFoundError:
        return None


def peer_pid(connection):
    pid, uid, _ = struct.unpack(
        '3i', connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
    )
    if uid != os.getuid():
        raise PermissionError('Keeper accepts only the same user')
    return pid


def receive(connection):
    """Receive a bounded line and SCM_RIGHTS, retaining any bytes after the line."""
    data, ancillary, flags, _ = connection.recvmsg(4096, socket.CMSG_SPACE(4 * 4))
    if not data:
        return None
    fds = []
    for level, kind, value in ancillary:
        if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
            values = array.array('i')
            values.frombytes(value[: len(value) - len(value) % values.itemsize])
            fds.extend(values)
    try:
        if flags & socket.MSG_CTRUNC:
            raise ValueError('Truncated FD transfer')
        while b'\n' not in data:
            if len(data) >= 4096:
                raise ValueError('Invalid keeper header')
            chunk = connection.recv(4096 - len(data))
            if not chunk:
                raise EOFError('Partial keeper header')
            data += chunk
        header, tail = data.split(b'\n', 1)
        return header.decode(), tail, fds
    except BaseException:
        for fd in fds:
            os.close(fd)
        raise


def body(connection, tail, length):
    if not 0 < length <= MAX_MESSAGE or len(tail) > length:
        raise ValueError('Invalid manifest size')
    if len(tail) == length:
        return tail
    data = bytearray(length)
    data[: len(tail)] = tail
    remaining = memoryview(data)[len(tail) :]
    while remaining:
        received = connection.recv_into(remaining)
        if not received:
            raise EOFError('Partial manifest')
        remaining = remaining[received:]
    return data


def encode(payload, locate):
    """Intercept every CUDA tensor, including tensors nested in custom extra-state."""
    import torch

    references = set()
    output = io.BytesIO()

    class Pickler(pickle.Pickler):
        def persistent_id(self, value):
            if not isinstance(value, torch.Tensor) or value.device.type == 'cpu':
                return None
            if (
                type(value) not in (torch.Tensor, torch.nn.Parameter)
                or value.device.type != 'cuda'
                or value.layout != torch.strided
                or value.is_quantized
                or value.is_conj()
                or value.is_neg()
                or any(stride < 0 for stride in value.stride())
            ):
                raise ValueError('VMM checkpoint requires ordinary dense local CUDA tensors')
            span = (
                (1 + sum((n - 1) * s for n, s in zip(value.shape, value.stride())))
                * value.element_size()
                if value.numel()
                else 0
            )
            allocation, offset = (
                locate(value.data_ptr(), span, value.device.index) if span else (0, 0)
            )
            ref = TensorRef(
                allocation,
                offset,
                span,
                str(value.dtype).removeprefix('torch.'),
                tuple(value.shape),
                tuple(value.stride()),
            )
            references.add(ref)
            return ('vmm', ref)

    Pickler(output, protocol=5).dump(payload)
    return output.getvalue(), references


def decode(blob, references, read):
    memo = {}

    class Unpickler(pickle.Unpickler):
        def persistent_load(self, identity):
            kind, ref = identity
            if kind != 'vmm' or ref not in references:
                raise ValueError('Unknown tensor reference')
            if ref not in memo:
                memo[ref] = read(ref)
            return memo[ref]

    return Unpickler(io.BytesIO(blob)).load()
