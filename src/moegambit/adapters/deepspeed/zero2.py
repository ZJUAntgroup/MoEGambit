"""DeepSpeed ZeRO-2 state mapping for the generic host replica runtime."""

from __future__ import annotations

import hashlib
import json
import os
import socket
from datetime import timedelta
from typing import Any

from moegambit.replication import (
    OptimizerMemorySnapshot,
    OptimizerScalarRef,
    OptimizerTensorRef,
    Zero2MemoryReplicaManager,
    apply_optimizer_snapshot,
)
from moegambit.runtime.replica_placement import (
    failure_domain_ring_order,
)


class DeepSpeedZero2Error(RuntimeError):
    pass


def _advertise_host() -> str:
    configured = os.environ.get("MOEGAMBIT_REPLICA_ADVERTISE_ADDR")
    if configured:
        return configured
    peer = os.environ.get("MASTER_ADDR", "127.0.0.1")
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect((peer, 9))
            host = probe.getsockname()[0]
        if host and host != "0.0.0.0":
            return host
    except OSError:
        pass
    return socket.gethostbyname(socket.gethostname())


def _key(peer_id: str) -> str:
    digest = hashlib.sha256(peer_id.encode("utf-8")).hexdigest()
    return f"moegambit/deepspeed/zero2/{digest}"


def _is_expert_group(group: dict[str, Any]) -> bool:
    name = str(group.get("name", "")).lower()
    return bool(group.get("moe")) or "expert" in name


class DeepSpeedZero2Replica:
    """Expose DeepSpeed's rank-local ZeRO-1/2 shard as stable replica refs."""

    def __init__(self, engine: Any, timeout: float = 300.0) -> None:
        self.engine = engine
        self.optimizer = engine.optimizer
        self.timeout = float(timeout)
        self.buffer_slots = int(
            os.environ.get("MOEGAMBIT_ZERO2_BUFFER_SLOTS", "2")
        )
        if self.buffer_slots not in (1, 2):
            raise DeepSpeedZero2Error(
                "MOEGAMBIT_ZERO2_BUFFER_SLOTS must be 1 or 2"
            )
        self.manager: Zero2MemoryReplicaManager | None = None
        self.managers: dict[str, Zero2MemoryReplicaManager] = {}
        self.group_ranks: dict[str, list[int]] = {}
        self._group_indices: dict[str, tuple[int, ...]] = {}
        self._prepared_groups: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        self._store = None
        self.replica_scope = os.environ.get(
            "MOEGAMBIT_ZERO2_REPLICA_SCOPE", "all"
        ).strip().lower()
        if self.replica_scope not in {"all", "non_expert"}:
            raise DeepSpeedZero2Error(
                "MOEGAMBIT_ZERO2_REPLICA_SCOPE must be all or non_expert"
            )
        self.failure_domain_size = int(
            os.environ.get(
                "MOEGAMBIT_REPLICA_FAILURE_DOMAIN_SIZE", "1"
            )
        )
        if self.failure_domain_size <= 0:
            raise DeepSpeedZero2Error(
                "MOEGAMBIT_REPLICA_FAILURE_DOMAIN_SIZE must be positive"
            )

    def _validate_optimizer(self) -> None:
        optimizer = self.optimizer
        required = (
            "single_partition_of_fp32_groups",
            "optimizer",
            "dp_process_group",
        )
        missing = [name for name in required if not hasattr(optimizer, name)]
        if missing:
            raise DeepSpeedZero2Error(
                "MoEGambit optimizer replication requires DeepSpeed ZeRO "
                "stage 1 or 2; missing " + ", ".join(missing)
            )

    def _tensor_refs(
        self, group_indices: tuple[int, ...] | None = None
    ) -> list[OptimizerTensorRef]:
        refs: list[OptimizerTensorRef] = []
        base_optimizer = self.optimizer.optimizer
        groups = self.optimizer.single_partition_of_fp32_groups
        param_groups = base_optimizer.param_groups
        indices = group_indices or tuple(range(len(groups)))
        for index in indices:
            master = groups[index]
            group = param_groups[index]
            expert = _is_expert_group(group)
            refs.append(
                OptimizerTensorRef(
                    f"group/{index}/fp32_master", master, expert
                )
            )
            for key, value in sorted(
                base_optimizer.state.get(master, {}).items(),
                key=lambda item: str(item[0]),
            ):
                if hasattr(value, "numel"):
                    refs.append(
                        OptimizerTensorRef(
                            f"group/{index}/optimizer/{key}",
                            value,
                            expert,
                        )
                    )
        return refs

    def _scalar_refs(
        self, group_indices: tuple[int, ...] | None = None
    ) -> list[OptimizerScalarRef]:
        refs: list[OptimizerScalarRef] = []
        base_optimizer = self.optimizer.optimizer
        groups = self.optimizer.single_partition_of_fp32_groups
        indices = group_indices or tuple(range(len(groups)))
        for index in indices:
            master = groups[index]
            state = base_optimizer.state.get(master, {})
            expert = _is_expert_group(base_optimizer.param_groups[index])
            for key, value in sorted(
                state.items(), key=lambda item: str(item[0])
            ):
                if not hasattr(value, "numel"):
                    refs.append(
                        OptimizerScalarRef(
                            f"group/{index}/optimizer/{key}",
                            state,
                            key,
                            expert,
                        )
                    )
        return refs

    def _publish_endpoint(
        self,
        namespace: str,
        peer_id: str,
        port: int,
        src_rank: int,
        dst_rank: int,
    ) -> bool:
        payload = {
            "host": _advertise_host(),
            "port": int(port),
            "src_rank": int(src_rank),
            "dst_rank": int(dst_rank),
        }
        self._store.set(_key(f"{namespace}/{peer_id}"), json.dumps(payload))
        return True

    def _wait_endpoint(
        self, namespace: str, peer_id: str, timeout: float
    ):
        key = _key(f"{namespace}/{peer_id}")
        try:
            self._store.wait([key], timedelta(seconds=float(timeout)))
            value = self._store.get(key)
        except Exception:
            return None
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        return json.loads(value)

    def prepare(self) -> None:
        """Resolve optimizer process-group metadata without starting transport."""
        self._validate_optimizer()
        import torch.distributed as dist

        if not dist.is_initialized():
            raise DeepSpeedZero2Error(
                "torch.distributed must be initialized before ZeRO-2 replication"
            )
        self._store = dist.distributed_c10d._get_default_store()
        process_groups = getattr(
            self.optimizer,
            "real_dp_process_group",
            [self.optimizer.dp_process_group]
            * len(self.optimizer.single_partition_of_fp32_groups),
        )
        buckets: dict[tuple[int, ...], list[int]] = {}
        for index, process_group in enumerate(process_groups):
            if (
                self.replica_scope == "non_expert"
                and _is_expert_group(
                    self.optimizer.optimizer.param_groups[index]
                )
            ):
                continue
            ranks = tuple(dist.get_process_group_ranks(process_group))
            buckets.setdefault(ranks, []).append(index)

        self._prepared_groups = [
            (tuple(ranks), tuple(indices))
            for ranks, indices in sorted(
                buckets.items(),
                key=lambda item: (-len(item[0]), item[0]),
            )
        ]
        self.group_ranks.clear()
        self._group_indices.clear()
        for ranks, indices in self._prepared_groups:
            namespace = "ranks-" + "-".join(str(item) for item in ranks)
            if self.failure_domain_size > 1:
                replica_ring = failure_domain_ring_order(
                    ranks,
                    ranks_per_failure_domain=self.failure_domain_size,
                )
            else:
                replica_ring = list(ranks)
            self.group_ranks[namespace] = replica_ring
            self._group_indices[namespace] = tuple(indices)

    def start(self, initial_step: int = 0) -> dict[str, Any]:
        if not self._prepared_groups:
            self.prepare()
        import torch.distributed as dist

        rank = dist.get_rank()
        generation = int(
            os.environ.get(
                "MOEGAMBIT_RECOVERY_EPOCH",
                os.environ.get("TORCHELASTIC_RESTART_COUNT", "0"),
            )
        )
        summaries = {}
        for ranks, indices in self._prepared_groups:
            if rank not in ranks:
                continue
            if len(ranks) < 2:
                raise DeepSpeedZero2Error(
                    "ZeRO-2 replication requires every optimizer DP group "
                    "to contain at least two ranks"
                )
            namespace = "ranks-" + "-".join(str(item) for item in ranks)
            replica_ring = self.group_ranks[namespace]
            manager = Zero2MemoryReplicaManager(
                rank=rank,
                tensor_refs_fn=lambda selected=indices: self._tensor_refs(
                    selected
                ),
                scalar_refs_fn=lambda selected=indices: self._scalar_refs(
                    selected
                ),
                publish_endpoint_fn=(
                    lambda peer_id, port, src_rank, dst_rank, ns=namespace: (
                        self._publish_endpoint(
                            ns, peer_id, port, src_rank, dst_rank
                        )
                    )
                ),
                wait_endpoint_fn=(
                    lambda peer_id, timeout, ns=namespace: self._wait_endpoint(
                        ns, peer_id, timeout
                    )
                ),
                timeout=self.timeout,
                buffer_slots=self.buffer_slots,
            )
            manager.start_transport(replica_ring, generation=generation)
            self.managers[namespace] = manager
            summaries[namespace] = manager.schedule_snapshot(
                int(initial_step)
            )
        if not self.managers:
            raise DeepSpeedZero2Error(
                f"rank {rank} has no ZeRO-2 optimizer replication group"
            )
        self.manager = next(iter(self.managers.values()))
        # Ranks that do not belong to a smaller expert-DP group would otherwise
        # return to the application while expert ranks are still creating TCP
        # replica rings. During rank recovery, keep this synchronization off
        # the rebuilt full-world NCCL communicator, matching Megatron's
        # watcher-gated rebuild completion.
        inprocess_recovery = (
            os.environ.get(
                "MOEGAMBIT_DEEPSPEED_INPROCESS_RECOVERY", "0"
            ).strip().lower()
            in {"1", "true", "yes", "on"}
            and generation > 0
        )
        if inprocess_recovery:
            from .inprocess_recovery import (
                wait_for_inprocess_recovery_gate,
            )

            wait_for_inprocess_recovery_gate(
                "optimizer_replica_started",
                metadata={
                    "generation": generation,
                    "initial_step": int(initial_step),
                },
            )
        else:
            dist.barrier()
        return summaries

    def before_step(self, step: int) -> None:
        if step < 0:
            return
        self.wait_until_replicated(step)

    def after_step(self, step: int) -> dict[str, Any]:
        return {
            namespace: manager.schedule_snapshot(int(step))
            for namespace, manager in self.managers.items()
        }

    def restore_local_snapshot(self, owner_rank: int, step: int) -> None:
        if not self.managers:
            raise DeepSpeedZero2Error("replica manager is not started")
        if set(self.managers) != set(self._group_indices):
            raise DeepSpeedZero2Error("incomplete optimizer replica groups")
        pending = []
        for namespace, manager in self.managers.items():
            snapshot = manager.get_peer_snapshot(owner_rank, step)
            if snapshot.owner_rank != owner_rank or snapshot.step != step:
                raise DeepSpeedZero2Error(f"wrong owner or step for {namespace}")
            indices = self._group_indices[namespace]
            if not indices:
                raise DeepSpeedZero2Error(f"empty group for {namespace}")
            pending.append((snapshot, self._tensor_refs(indices), self._scalar_refs(indices)))
        # Validate the entire restore before mutating the first group.
        for snapshot, tensors, scalars in pending:
            apply_optimizer_snapshot(snapshot, tensors, scalars, restore_expert=True, validate_only=True)
        for snapshot, tensors, scalars in pending:
            apply_optimizer_snapshot(snapshot, tensors, scalars, restore_expert=True)

    def wait_until_replicated(self, step: int) -> None:
        if not self.managers or set(self.managers) != set(self._group_indices):
            raise DeepSpeedZero2Error("incomplete optimizer replica groups")
        for manager in self.managers.values():
            manager.wait_until_replicated(int(step))
            if manager.local_replicated_step != int(step):
                raise DeepSpeedZero2Error("unexpected optimizer replica version")

    def export_peer_snapshots(
        self, step: int
    ) -> dict[str, OptimizerMemorySnapshot]:
        snapshots = {}
        for namespace, manager in self.managers.items():
            manager.wait_until_peer_committed(int(step))
            snapshots[namespace] = manager.get_peer_snapshot(
                manager.owner_to_receive, int(step)
            )
            snapshot = snapshots[namespace]
            if snapshot.owner_rank != manager.owner_to_receive or snapshot.step != int(step):
                raise DeepSpeedZero2Error(f"wrong peer owner or step for {namespace}")
        return snapshots

    def tensor_refs_for_namespace(
        self, namespace: str
    ) -> list[OptimizerTensorRef]:
        return self._tensor_refs(self._group_indices[namespace])

    def scalar_refs_for_namespace(
        self, namespace: str
    ) -> list[OptimizerScalarRef]:
        return self._scalar_refs(self._group_indices[namespace])

    def close(self) -> None:
        for manager in self.managers.values():
            manager.stop_transport()
        self.managers.clear()
        self.manager = None


def zero_replica_loader(*, snapshot, version, owner, holder, generation,
                        tensor_refs, scalar_refs):
    """Bind one pinned ZeRO group to a StagingResolver locator after quiescence."""
    from moegambit.errors import StateUnavailable
    from moegambit.state.catalog import StateSourceKind

    from copy import deepcopy
    from moegambit.replication import MemoryReplicaLocator
    from moegambit.replication.optimizer_memory import _checked_cpu_buffers, _manifest_for_refs

    # Capture metadata on the training thread. Never retain live optimizer refs.
    layout = _manifest_for_refs(tensor_refs)
    items = {item["identity"]: item for item in layout[0]}
    counters = tuple(r.identity for r in scalar_refs)
    if len(set(items).union(counters)) != len(items) + len(counters):
        raise StateUnavailable("duplicate ZeRO identity")
    known = set(items).union(counters)

    def read(entries):
        if (not entries or snapshot.owner_rank != owner or snapshot.holder_rank != holder
                or snapshot.step != version.committed_step or snapshot.generation != generation):
            raise StateUnavailable("ZeRO replica source or version mismatch")
        for key, source in entries.items():
            if (key not in known or source.kind != StateSourceKind.MEMORY_REPLICA
                    or source.version != version
                    or source.metadata.get("manifest_hash", snapshot.manifest_hash) != snapshot.manifest_hash
                    or source.metadata.get("owner", owner) != owner):
                raise StateUnavailable(f"unexpected ZeRO source for {key}")
            if source.locator.startswith("memory://") and source.locator != str(
                    MemoryReplicaLocator(generation, owner, holder, key)):
                raise StateUnavailable(f"wrong ZeRO replica locator for {key}")

        if not set(counters).issubset(snapshot.scalars):
            raise StateUnavailable("missing ZeRO optimizer scalar")
        if any(getattr(buf, "is_cuda", False) for buf in snapshot.buffers.values()):
            raise StateUnavailable("expected host-resident ZeRO buffers")
        buffers = _checked_cpu_buffers(snapshot, layout)
        data = {}
        for key in entries:
            if key in items:
                item = items[key]
                view = buffers[item["dtype"]].narrow(0, item["offset"], item["numel"])
                data[key] = view.detach().view(item["shape"]).clone()
            else:
                data[key] = deepcopy(snapshot.scalars[key])
        return data

    # Standard memory:// locators are per identity. Only this pinned, fully
    # verified snapshot may coalesce its aliases within a single frozen plan.
    read.batch_by_loader = True
    return read
