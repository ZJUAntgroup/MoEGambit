"""Independent, same-host VMM owner. CUDA tensors are copied only after owner exit."""

import argparse
import json
import logging
import math
import os
import pickle
import select
import socket
import time
from pathlib import Path

from .driver import Driver
from .protocol import body, decode, peer_pid, process_identity, receive

logger = logging.getLogger(__name__)


def load_control():
    from . import control
    return control


def rank_directory(state, alive, request, directory):
    config = state.config
    if not config.get('generation') or request.get('generation') != config['generation']:
        raise ValueError('Keeper generation mismatch')
    if request.get('rank') != config['rank']:
        raise ValueError('Wrong rank')
    if not request.get('boundary') or request['boundary'] != state.safe_boundary(alive):
        raise ValueError('Wrong committed boundary')
    return directory / 'local' / str(config['rank'])


class State:
    """SAFE is revoked before writes, never inferred from owner termination."""

    def __init__(self, driver):
        self.driver = driver
        self.allocations = {}
        self.handles = {}
        self.manifest = None
        self.last_iteration = -1
        self.reason = 'No completed boundary has been published'
        self.config = None

    def invalidate(self, reason='Optimizer/boundary update in progress'):
        self.manifest, self.reason = None, reason

    def add(self, identity, fd, size, device):
        if identity <= 0 or identity in self.allocations or size <= 0:
            raise ValueError('Invalid/duplicate allocation identity')
        self.allocations[identity] = self.driver.import_fd(fd, size, device)

    def retire(self, identity):
        allocation = self.allocations[identity]
        if self.manifest and any(ref.allocation == identity for ref in self.manifest['references']):
            self.invalidate('A published checkpoint source was freed')
        self.driver.release(allocation)
        del self.allocations[identity]
        if identity in self.handles:
            os.close(self.handles.pop(identity))

    def commit(self, manifest):
        if self.manifest is not None:
            raise ValueError('Invalidate before replacing a boundary')
        if self.config is None:
            raise ValueError('Bind native checkpoint identity first')
        if manifest['boundary']['iteration'] <= self.last_iteration:
            raise ValueError('Stale boundary generation')
        for ref in manifest['references']:
            if ref.span == 0 and ref.allocation == 0:
                continue
            allocation = self.allocations.get(ref.allocation)
            if (
                allocation is None
                or ref.offset < 0
                or ref.span <= 0
                or ref.offset + ref.span > allocation[1]
            ):
                raise ValueError('Missing allocation or invalid tensor range')
        self.manifest = manifest
        self.last_iteration = manifest['boundary']['iteration']
        self.reason = None

    def safe_boundary(self, owner_alive):
        if owner_alive():
            raise RuntimeError('Training process is still alive; stop it before VMM dump')
        if self.manifest is None:
            raise RuntimeError(self.reason)
        return self.manifest['boundary']

    def snapshot(self, owner_alive, boundary):
        if self.safe_boundary(owner_alive) != boundary:
            raise ValueError('SAFE boundary changed after file agreement')
        manifest = self.manifest
        tensors = self.driver.read_many(self.allocations, manifest['references'])
        payload = decode(manifest['blob'], manifest['references'], tensors.__getitem__)
        if (
            payload['format'] != 'megatron-native-emergency-v1'
            or payload['boundary'] != manifest['boundary']
            or payload['rank'] != self.config['rank']
            or payload['world_size'] != self.config['size']
        ):
            raise ValueError('Payload and published checkpoint identity disagree')
        return payload


class Keeper:
    def __init__(self, endpoint, owner, owner_start, device, library, ttl):
        self.endpoint, self.owner, self.owner_start = Path(endpoint), owner, owner_start
        self.ttl = ttl
        self.driver = Driver(library)
        self.driver.pipeline = os.getenv('MEGATRON_VMM_PIPELINE') == '1'
        batch_refs = os.environ.get('MEGATRON_VMM_D2H_BATCH_REFS')
        if batch_refs is not None:
            self.driver.BATCH_REFS = max(1, int(batch_refs))
        self.driver.check(self.driver.lib.vmm_init(device))
        self.device, self.state = device, State(self.driver)
        self.control = load_control()
        self.notice = self.notice_path = None
        self.server = self.listen(self.endpoint)
        self.dead_since = None
        self.closing = False

    @staticmethod
    def listen(path):
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(path))
        os.chmod(path, 0o600)
        server.listen(128)
        return server

    def alive(self):
        return process_identity(self.owner) == self.owner_start

    def command(self, connection):
        request = receive(connection)
        if request is None:
            return False
        header, tail, fds = request
        try:
            fields = header.split()
            operation = fields[0]
            if operation == 'ALLOC':
                identity, size, device = map(int, fields[1:])
                if len(fds) != 1 or device != self.device:
                    raise ValueError('Expected one local-device allocation FD')
                self.state.add(identity, fds[0], size, device)
                if os.getenv("MEGATRON_VMM_REMAP") == "1":
                    self.state.handles[identity] = os.dup(fds[0])
            elif fds:
                raise ValueError('Unexpected FD')
            elif operation == 'RETIRE':
                self.state.retire(int(fields[1]))
            elif operation == 'CLOSE':
                self.state.invalidate('Training shut down normally')
                self.closing = True
            elif operation == 'INVALIDATE':
                self.state.invalidate()
            elif operation == 'BIND':
                if self.state.config is not None:
                    raise ValueError('Keeper already bound')
                config = json.loads(body(connection, tail, int(fields[1])))
                if not 0 <= config['rank'] < config['size']:
                    raise ValueError('Invalid rank layout')
                self.notice_path = Path(
                    self.control.socket_prefix(config['root'], config['restart'])
                    + f'{config["rank"]}-vmm-{os.getpid()}.sock'
                )
                self.notice = self.listen(self.notice_path)
                self.state.config = config
            elif operation == 'COMMIT':
                # Private 0600 socket, SO_PEERCRED checked before owner-only pickle.
                self.state.commit(pickle.loads(body(connection, tail, int(fields[1]))))
            else:
                raise ValueError('Unknown keeper operation')
            connection.sendall(b'1')
            return True
        finally:
            for fd in fds:
                os.close(fd)

    def wait(self, predicate, directory, deadline):
        while True:
            if (directory / 'failed.json').exists():
                raise RuntimeError('Another keeper failed')
            if time.monotonic() >= deadline:
                raise TimeoutError('Keeper coordination timed out')
            if predicate():
                return
            time.sleep(0.05)

    def collect(self, directory, kind, deadline):
        """Rank zero reads each immutable record once, polling only missing ranks."""
        records = [None] * self.state.config['size']
        pending = set(range(len(records)))

        def complete():
            for rank in tuple(pending):
                record = self.control.read_json(directory / f'{kind}_{rank}.json')
                if record is not None:
                    records[rank] = record
                    pending.remove(rank)
            return not pending

        self.wait(complete, directory, deadline)
        return records

    def agree(self, directory, deadline):
        """Agree on metadata only. Each keeper rechecks its own state before DMA."""
        rank = self.state.config['rank']
        boundary = self.state.safe_boundary(self.alive)
        generation = self.state.config.get('generation')
        proposal = dict(boundary=boundary, generation=generation, size=self.state.config['size'])
        self.control.atomic_json(directory / f'ready_{rank}.json', proposal)
        grant = directory / 'agreed.json'
        if rank == 0:
            ready = self.collect(directory, 'ready', deadline)
            if any(item != proposal for item in ready):
                raise ValueError('Rank iterations/data progress disagree')
            self.control.atomic_json(grant, proposal)
        else:
            self.wait(grant.is_file, directory, deadline)
            if self.control.read_json(grant) != proposal:
                raise ValueError('Rank iterations/data progress disagree')
        return boundary

    def report_failure(self, directory, exc):
        # Do not replace an observed peer failure with a secondary wait error.
        path = directory / 'failed.json'
        if not path.exists():
            self.control.atomic_json(path, dict(success=False, rank=self.state.config['rank'],
                                                reason=str(exc)))

    def save(self, request):
        import torch

        control, config = self.control, self.state.config
        directory = control.attempt_dir(config['root'], config['restart'], request['token'])
        local = request.get('scope') == 'rank'
        if local:
            directory = directory / 'local' / str(config['rank'])
        deadline = time.monotonic() + request['timeout'] * 0.9
        result = {'rank': config['rank'], 'success': False}
        try:
            start = time.monotonic()
            generation = config.get('generation')
            if request.get('generation') != generation:
                raise ValueError('Keeper generation mismatch')
            result['generation'] = generation
            if local:
                rank_directory(self.state, self.alive, request, directory.parent.parent)
                boundary = request['boundary']
                result['scope'] = 'rank'
            else:
                boundary = self.agree(directory, deadline)
            result.update(boundary=boundary, agreement_seconds=time.monotonic() - start)
            d2h_start = time.monotonic()
            if d2h_start >= deadline or (directory / 'failed.json').exists():
                raise RuntimeError('Attempt expired or failed before materialization')
            payload = self.state.snapshot(self.alive, boundary)
            if generation is not None:
                payload['generation'] = generation
            result['materialization_seconds'] = time.monotonic() - d2h_start
            result['pinned_staging_peak_bytes'] = getattr(
                self.state.driver, 'pinned_staging_peak_bytes', 0
            )
            if time.monotonic() >= deadline:
                raise TimeoutError('Keeper materialization exceeded the save deadline')
            path = directory / f'rank_{config["rank"]}.pt'
            temporary = path.with_suffix('.tmp')
            write_start = time.monotonic()
            with temporary.open('wb') as stream:
                writer = control.DigestWriter(stream)
                torch.save(payload, writer)
            result['sha256'] = writer.digest.hexdigest()
            result['write_seconds'] = time.monotonic() - write_start
            if time.monotonic() >= deadline:
                temporary.unlink(missing_ok=True)
                raise TimeoutError('Keeper shard write exceeded the save deadline')
            os.replace(temporary, path)
            result.update(success=True, bytes=path.stat().st_size)
        except Exception as exc:
            result['reason'] = str(exc)
            self.report_failure(directory, exc)
            logger.exception('VMM checkpoint failed')
        control.atomic_json(directory / f'result_{config["rank"]}.json', result)
        if not local and config['rank'] == 0 and result['success']:
            try:
                results = self.collect(directory, 'result', deadline)
                manifest = {
                    'success': True,
                    'world_size': config['size'],
                    'integrity': 'sha256',
                    'generation': generation,
                    'boundary': boundary,
                    'results': results,
                }
                control.validate_rank_files(directory, manifest)
                if time.monotonic() >= deadline:
                    raise TimeoutError('Keeper validation exceeded the save deadline')
                if (directory / 'failed.json').exists():
                    raise RuntimeError('Another keeper failed before commit')
                control.atomic_json(directory / 'finished.json', manifest)
            except Exception as exc:
                self.report_failure(directory, exc)
        logger.info('rank=%s result=%s', config['rank'], result)

    def accept_owner(self):
        connection, _ = self.server.accept()
        try:
            if peer_pid(connection) != self.owner or not self.alive():
                raise PermissionError('Only the original live training process can change state')
            connection.settimeout(120)
            return connection
        except BaseException:
            connection.close()
            raise

    def send_memory(self, connection, request):
        """One-shot, same-host export. No checkpoint file or global manifest."""
        import torch

        deadline = time.monotonic() + request['timeout']
        payload = self.state.snapshot(self.alive, request['boundary'])
        payload['generation'] = request['generation']
        with os.fdopen(os.memfd_create('mg-rank', os.MFD_CLOEXEC), 'w+b') as stream:
            writer = self.control.DigestWriter(stream)
            torch.save(payload, writer)
            stream.flush()
            size = stream.tell()
            stream.seek(0)
            if time.monotonic() >= deadline:
                raise TimeoutError('memory export expired')
            response = f'{size} {writer.digest.hexdigest()}'.encode()
            socket.send_fds(connection, [response], [stream.fileno()])
            self.closing = True

    def accept_notice(self):
        with self.notice.accept()[0] as connection:
            connection.settimeout(120)
            try:
                peer_pid(connection)
                with connection.makefile('rb') as reader:
                    request = json.loads(reader.readline(4096))
                timeout = request['timeout']
                if not math.isfinite(timeout) or timeout <= 0:
                    raise ValueError('Invalid timeout')
                config = self.state.config
                directory = self.control.attempt_dir(
                    config['root'], config['restart'], request['token']
                )
                if self.alive():
                    raise RuntimeError('Training owner still alive')
                rank = config['rank']
                if request.get('scope', 'global') == 'rank':
                    directory = rank_directory(self.state, self.alive, request, directory)
                    if request.get('remap'):
                        from .remap import publish
                        self.closing = True
                        publish(connection, self.state, self.alive, request)
                        return None
                    if request.get('memory'):
                        self.send_memory(connection, request)
                        return None
                    directory.mkdir(parents=True, exist_ok=False)
                elif request.get('scope', 'global') != 'global':
                    raise ValueError('Unknown export scope')
                if (directory / 'agreed.json').exists() or (directory / 'finished.json').exists():
                    raise ValueError('Request ID already used')
                if any(
                    (directory / f'{kind}_{rank}.json').exists() for kind in ('result', 'ready')
                ):
                    raise ValueError('Request ID already used')
            except Exception as exc:
                logger.exception('Keeper notice rejected')
                connection.sendall(f'ERR {exc}\n'.encode())
                return None
            connection.sendall(b'accepted\n')
            return request

    def run(self):
        logger.info('keeper=%s owner=%s ready=%s', os.getpid(), self.owner, self.endpoint)
        owner = None
        try:
            while True:
                sockets = [owner if owner is not None else self.server]
                if self.notice:
                    sockets.append(self.notice)
                readable, _, _ = select.select(sockets, [], [], 0.2)
                if not readable and not self.alive():
                    self.dead_since = self.dead_since or time.monotonic()
                    if time.monotonic() - self.dead_since > self.ttl:
                        return
                if owner is not None and owner in readable:
                    try:
                        keep = self.command(owner)
                    except Exception:
                        logger.exception('Keeper command failed')
                        try:
                            owner.sendall(b'0')
                        except OSError:
                            pass
                        keep = False
                    if self.closing:
                        return
                    if not keep:
                        owner.close()
                        owner = None
                if self.server in readable:
                    try:
                        owner = self.accept_owner()
                    except PermissionError:
                        logger.exception('Keeper owner connection rejected')
                if self.notice in readable:
                    try:
                        request = self.accept_notice()
                    except OSError:
                        logger.exception('Keeper notice connection failed')
                        continue
                    if self.closing:
                        return
                    if request is not None:
                        self.save(request)
                        return
        finally:
            if owner is not None:
                owner.close()
            self.server.close()
            self.endpoint.unlink(missing_ok=True)
            if self.notice:
                self.notice.close()
                self.notice_path.unlink(missing_ok=True)
            # Process teardown owns final cleanup. Do not unmap pending DMA after
            # driver errors, nor wait on the training context/device globally.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--endpoint', required=True)
    parser.add_argument('--owner', type=int, required=True)
    parser.add_argument('--owner-start', required=True)
    parser.add_argument('--device', type=int, required=True)
    parser.add_argument('--library', required=True)
    parser.add_argument('--ttl', type=float, default=600)
    args = parser.parse_args()
    if not math.isfinite(args.ttl) or args.ttl <= 0:
        parser.error('ttl must be positive and finite')
    logging.basicConfig(level=logging.INFO, format='[VMM-CKPT] %(asctime)s %(message)s')
    Keeper(**vars(args)).run()


if __name__ == '__main__':
    main()
