"""Local keeper notification entry point; stop training owners before notifying."""

import hashlib
import json
import math
import os
import re
import socket
import tempfile
import time
from pathlib import Path


def socket_prefix(root, restart):
    job = hashlib.sha256(f'{Path(root).absolute()}:{restart}'.encode()).hexdigest()[:20]
    return str(Path(tempfile.gettempdir()) / f'mcore-hang-{job}-')


def attempt_dir(root, restart, token):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', token):
        raise ValueError('Use a unique simple checkpoint request ID')
    return Path(root) / f'restart_{int(restart)}' / token


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode='w', dir=path.parent, prefix=f'.{path.name}.', delete=False
    ) as file:
        json.dump(value, file)
        temporary = file.name
    os.replace(temporary, path)


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def notify_local(root, restart, token, timeout=120, *, generation=None):
    """The existing detector calls this on EVERY host with the same request ID.

    Unix socket accept runs in independent VMM keepers: there is no shared-filesystem
    polling in the training loop. Stop all training owners before notifying. Shared storage is used only after notice.
    """
    attempt_dir(root, restart, token)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('timeout must be positive and finite')
    request = {'token': token, 'timeout': timeout, 'generation': generation}
    prefix = Path(socket_prefix(root, restart))
    notified = []
    for path in prefix.parent.glob(prefix.name + '*.sock'):
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.settimeout(2)
                client.connect(str(path))
                client.sendall(json.dumps(request).encode() + b'\n')
                with client.makefile('rb') as reader:
                    response = reader.readline(32)
                if response != b'accepted\n':
                    raise RuntimeError(f'Worker refused notification: {path.name}')
                notified.append(path.name)
        except (FileNotFoundError, ConnectionRefusedError):
            continue  # Socket left by an already terminated worker.
    if not notified:
        raise RuntimeError('No workers for this job/restart were found on this host')
    return notified


def wait_result(root, restart, token, timeout=120):
    directory = attempt_dir(root, restart, token)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = read_json(directory / 'failed.json') or read_json(directory / 'finished.json')
        if result is not None:
            return result
        time.sleep(0.1)
    return {'success': False, 'reason': 'notification wait timed out'}


class DigestWriter:
    """Hash the serialized shard during export, before storage can change it."""

    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()

    def write(self, data):
        n = self.stream.write(data)
        if n != len(data):
            raise OSError('Incomplete emergency shard write')
        self.digest.update(data)
        return n

    def flush(self):
        self.stream.flush()


def verify_shard(stream, manifest, rank):
    """Verify the open descriptor and rewind it for torch.load."""
    if 'integrity' not in manifest:
        return  # Original v1 manifests only recorded lengths.
    entry = next(item for item in manifest['results'] if item['rank'] == rank)
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
        digest.update(chunk)
    if manifest['integrity'] != 'sha256' or digest.hexdigest() != entry.get('sha256'):
        raise ValueError(f'Emergency shard digest mismatch on rank {rank}')
    stream.seek(0)


def validate_rank_files(directory, manifest):
    results, size = manifest['results'], manifest['world_size']
    if len(results) != size or {entry['rank'] for entry in results} != set(range(size)):
        raise ValueError('Incomplete rank set')
    if 'integrity' in manifest or any('sha256' in item for item in results):
        if manifest.get('integrity') != 'sha256' or any(
            not re.fullmatch('[0-9a-f]{64}', item.get('sha256', '')) for item in results
        ):
            raise ValueError('Incomplete emergency shard digest set')
    for entry in results:
        path = directory / f'rank_{entry["rank"]}.pt'
        if (
            not entry['success']
            or entry.get('generation') != manifest.get('generation')
            or entry['boundary'] != manifest['boundary']
            or not path.is_file()
            or path.stat().st_size != entry['bytes']
        ):
            raise ValueError('Failed, inconsistent or incomplete rank file')


def complete_manifest(directory, *, expected_generation=None):
    directory = Path(directory)
    manifest = read_json(directory / 'finished.json')
    if not manifest or not manifest['success'] or (directory / 'failed.json').exists():
        raise ValueError('Incomplete emergency checkpoint')
    if expected_generation is not None and manifest.get('generation') != expected_generation:
        raise ValueError('Unexpected emergency checkpoint generation')
    validate_rank_files(directory, manifest)
    return manifest


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--restart', type=int, default=0)
    parser.add_argument('--token', required=True, help='Same ID on every host')
    parser.add_argument('--timeout', type=float, default=120)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    print(notify_local(args.root, args.restart, args.token, args.timeout))
    if args.wait:
        result = wait_result(args.root, args.restart, args.token, args.timeout)
        print(json.dumps(result))
        raise SystemExit(0 if result['success'] else 1)


def request_rank(root, restart, token, *, rank, generation, boundary, timeout=120, memory=False):
    """Return a verified, open stream. Caller owns it and must close it."""
    if type(rank) is not int or rank < 0 or not generation or not boundary:
        raise ValueError('Missing rank, generation or boundary')
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('Invalid export timeout')
    deadline = time.monotonic() + timeout
    directory = attempt_dir(root, restart, token) / 'local' / str(rank)
    prefix = Path(socket_prefix(root, restart))
    paths = list(prefix.parent.glob(prefix.name + f'{rank}-vmm-*.sock'))
    if len(paths) != 1:
        raise RuntimeError('Expected exactly one local keeper for rank')
    identity = dict(scope='rank', rank=rank, generation=generation, boundary=boundary)
    request = dict(identity, token=token, timeout=timeout, memory=memory)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(min(timeout, 5))
        client.connect(str(paths[0]))
        client.sendall(json.dumps(request, allow_nan=False).encode() + b'\n')
        if memory:
            client.settimeout(timeout)
            return receive_memory(client, rank, deadline)
        with client.makefile('rb') as reader:
            reply = reader.readline(4096)
        if reply != b'accepted\n':
            raise RuntimeError(f'Keeper refused export: {reply!r}')
    while time.monotonic() < deadline:
        result = read_json(directory / f'result_{rank}.json')
        if result is None:
            time.sleep(0.02)
            continue
        if result.get('success') is not True:
            raise RuntimeError(result.get('reason', 'Keeper export failed'))
        if any(result.get(k) != v for k, v in identity.items()):
            raise ValueError('Rank export identity mismatch')
        stream = (directory / f'rank_{rank}.pt').open('rb')
        try:
            if os.fstat(stream.fileno()).st_size != result['bytes']:
                raise ValueError('Rank export size mismatch')
            verify_shard(stream, dict(integrity='sha256', results=[result]), rank)
            if time.monotonic() >= deadline:
                raise TimeoutError('Export verification expired')
            return stream
        except BaseException:
            stream.close()
            raise
    raise TimeoutError('Keeper export expired')


def receive_memory(client, rank, deadline):
    message, fds, flags, _ = socket.recv_fds(client, 256, 1)
    if len(fds) != 1 or flags & socket.MSG_CTRUNC:
        for fd in fds:
            os.close(fd)
        raise ValueError("Keeper did not return one memory descriptor")
    stream = os.fdopen(fds[0], "rb")
    try:
        size, digest = message.decode().split()
        if os.fstat(stream.fileno()).st_size != int(size):
            raise ValueError("memory export length mismatch")
        entry = dict(rank=rank, sha256=digest)
        verify_shard(stream, dict(integrity="sha256", results=[entry]), rank)
        if time.monotonic() >= deadline:
            raise TimeoutError("memory export expired")
        return stream
    except BaseException:
        stream.close()
        raise
