# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Configuration for the Mooncake store KV cache connector.

Read from the JSON file named by `MOONCAKE_CONFIG_PATH`, the same file and
environment variable the vLLM Mooncake store connector uses, so one deployment
can point both engines at the same pool.

Pool-wide settings come from the manifest its master publishes; what stays per
server is the traffic it drives and the memory it lends. `master.provision_pool`
merges the two into the file this reads back.
"""

import json
import os
import re
import socket
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Optional, Tuple

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import MooncakeStoreConfig, TorchLlmArgs

__all__ = [
    "CLIENT_CONFIG_NAME",
    "CONFIG_PATH_ENV",
    "MooncakeStoreConnectorConfig",
    "SEGMENTS_DIR_NAME",
    "StoreRole",
    "local_address",
    "parse_size",
    "pool_config",
    "provisioned_config_path",
    "split_address",
]

#: Mooncake's own variable for the client config path, read by the vLLM
#: connector too. `master.provision_pool` exports it for the ranks the LLM
#: constructor spawns.
CONFIG_PATH_ENV = "MOONCAKE_CONFIG_PATH"
#: Name the rendered client config takes in the run directory.
CLIENT_CONFIG_NAME = "mooncake.json"
#: Records which server rendered the client config in a run directory; see
#: `master.claim_run_dir`.
RUN_DIR_OWNER_NAME = "owner.json"
#: Subdirectory of the run directory where each rank records the segment it
#: mounted; see `ledger.py`.
SEGMENTS_DIR_NAME = "segments"

DEFAULT_GLOBAL_SEGMENT_SIZE = 3355443200
#: Per-process Mooncake transfer buffer, not pool capacity. Written into the
#: rendered config so a vLLM reader of the same file sees the same value.
DEFAULT_LOCAL_BUFFER_SIZE = 1073741824
#: Safe per-call byte ceiling for `batch_get_into_multi_buffers`, sized below
#: Mooncake FileStorage's 1280 MiB ClientBuffer (0.85x) so LOCAL_DISK O_DIRECT
#: reads cannot exhaust the server-side staging allocator.
DEFAULT_MAX_READ_BATCH_BYTES = int(1280 * (1 << 20) * 0.85)
DEFAULT_NAMESPACE = "trtllm"
#: Mooncake's peer-to-peer handshake, which keeps a separate metadata process
#: out of the deployment. An empty connstring is not a form `store.setup`
#: accepts, so this is the only sensible fallback.
DEFAULT_METADATA_SERVER = "P2PHANDSHAKE"

#: Suffixes this parser reads as powers of 1000. vLLM's Mooncake config parser
#: reads the same spellings as powers of 1024, so `strict_units` rejects them
#: in a file both engines may open.
_DECIMAL_UNITS = {
    "k": 1000,
    "kb": 1000,
    "m": 1000**2,
    "mb": 1000**2,
    "g": 1000**3,
    "gb": 1000**3,
    "t": 1000**4,
    "tb": 1000**4,
}
_BINARY_UNITS = {
    "": 1,
    "b": 1,
    "kib": 1024,
    "mib": 1024**2,
    "gib": 1024**3,
    "tib": 1024**4,
}
_SIZE_UNITS = {**_BINARY_UNITS, **_DECIMAL_UNITS}
#: The binary spelling to recommend for each rejected decimal one.
_BINARY_SPELLING = {
    "k": "KiB",
    "kb": "KiB",
    "m": "MiB",
    "mb": "MiB",
    "g": "GiB",
    "gb": "GiB",
    "t": "TiB",
    "tb": "TiB",
}
_SIZE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]*)\s*$")

#: Stands in for "somewhere off this host" when there is no peer to route to.
#: RFC 5737 reserves it for documentation, so it names no real destination.
#: That costs nothing: connecting a datagram socket consults the routing table
#: without sending a packet.
_ROUTE_PROBE_ENDPOINT = ("192.0.2.1", 9)


def split_address(address: str) -> Optional[Tuple[str, int]]:
    """Split `host:port`, or return `None` if it is not in that form."""
    host, separator, port = address.rpartition(":")
    if not separator or not port.isdigit():
        return None
    return host.strip("[]"), int(port)


def local_address(peer: Optional[str] = None) -> str:
    """This host's address as something else on the pool's network reaches it.

    Every segment is registered under this address and the pool manifest names
    the master by it, so peers dial whatever comes back here. That rules out
    `gethostbyname(gethostname())`, which answers `127.0.1.1` on a host whose
    `/etc/hosts` maps its own name to loopback, as Ubuntu's default does. Such
    an answer leaves a multi-node pool unreachable while a single-node run
    keeps working.

    Args:
        peer: `host:port` of something this address has to be reachable from,
            usually the master. The route to it names the interface to report.
            The master itself has no peer to measure against and passes
            nothing, which falls back to the route off this host.

    Returns:
        A dotted-quad address, or the hostname lookup when there is no route
        at all. A deployment whose address cannot be derived this way pins it
        with `mooncake_store.local_hostname`.
    """
    endpoints = []
    if peer:
        endpoint = split_address(peer)
        if endpoint is not None:
            endpoints.append(endpoint)
    endpoints.append(_ROUTE_PROBE_ENDPOINT)
    for endpoint in endpoints:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                probe.connect(endpoint)
                address = probe.getsockname()[0]
        except OSError:
            # No route to it, or it is not an IPv4 address: try the next.
            continue
        if address and not address.startswith("127."):
            return address
    try:
        return socket.gethostbyname(socket.gethostname())
    except OSError:
        return "127.0.0.1"


class StoreRole(Enum):
    """Which directions of traffic this engine is allowed to drive.

    Traffic is separate from capacity: every role mounts the segment its config
    asks for, and the role says only what the engine then does with the pool.

    A disaggregated deployment typically runs context servers as `both` and
    generation servers as `capacity`: generated tokens are rarely a reused
    prefix, and prompt KV reaches decode over the cache transceiver rather than
    through the pool, so decode-side traffic would cost bandwidth for no hits.
    """

    PRODUCER = "producer"
    CONSUMER = "consumer"
    BOTH = "both"
    #: Mounts a segment and transfers nothing.
    CAPACITY = "capacity"

    @property
    def loads(self) -> bool:
        """Whether this role reads previously stored KV back onto the GPU."""
        return self in (StoreRole.CONSUMER, StoreRole.BOTH)

    @property
    def saves(self) -> bool:
        """Whether this role writes newly computed KV into the store."""
        return self in (StoreRole.PRODUCER, StoreRole.BOTH)

    @property
    def transfers(self) -> bool:
        """Whether this role moves KV at all.

        False only for `CAPACITY`, which short-circuits every transfer path
        including KV registration.
        """
        return self.loads or self.saves


def parse_size(value: Any, *, strict_units: bool = False) -> int:
    """Accept either a byte count or a suffixed string such as `"4GiB"`.

    Args:
        value: A byte count, or a magnitude with a unit suffix.
        strict_units: Reject `GB`/`MB`/`KB`/`TB` and their one-letter forms.
            Set this wherever the value comes from, or goes into, a file the
            vLLM connector may also read, since it scales those suffixes by
            1024 rather than 1000.

    Returns:
        The size in bytes.
    """
    if isinstance(value, bool):
        raise ValueError(f"expected a size, got {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    match = _SIZE_RE.match(str(value))
    if match is None:
        raise ValueError(f"cannot parse size {value!r}")
    magnitude, unit = match.groups()
    normalized = unit.lower()
    if strict_units and normalized in _DECIMAL_UNITS:
        raise ValueError(
            f"size {value!r} uses the ambiguous unit {unit!r}, which this "
            f"parser reads as a power of 1000 and vLLM's Mooncake parser reads "
            f"as a power of 1024. Write "
            f"{magnitude}{_BINARY_SPELLING[normalized]} for the binary size, "
            f"or a plain byte count; both mean the same thing to either engine."
        )
    scale = _SIZE_UNITS.get(normalized)
    if scale is None:
        raise ValueError(f"unknown size unit {unit!r} in {value!r}")
    return int(float(magnitude) * scale)


def pool_config(llm_args: "TorchLlmArgs") -> Optional["MooncakeStoreConfig"]:
    """The `mooncake_store` block of `llm_args`, if the deployment set one.

    Every rank parses the same worker config, so this is how a rank reaches
    settings the process that rendered the client config could not pass it.
    """
    connector = llm_args.kv_connector_config
    return connector.mooncake_store if connector is not None else None


def provisioned_config_path(run_dir: Optional[str]) -> Optional[str]:
    """The client config a server rendered into `run_dir`, if there is one.

    Ranks an external launcher started were already running when
    `provision_pool` exported `MOONCAKE_CONFIG_PATH`, so they read the config
    back from the run directory instead. That needs the config to have named
    the directory, since it otherwise defaults to a per-process temporary one.
    """
    if not run_dir:
        return None
    path = os.path.join(run_dir, CLIENT_CONFIG_NAME)
    return path if os.path.exists(path) else None


@dataclass(frozen=True)
class MooncakeStoreConnectorConfig:
    """Everything needed to open a store handle and name keys in it."""

    master_server_address: str
    metadata_server: str = DEFAULT_METADATA_SERVER
    protocol: str = "rdma"
    device_name: str = ""
    global_segment_size: int = DEFAULT_GLOBAL_SEGMENT_SIZE
    local_buffer_size: int = DEFAULT_LOCAL_BUFFER_SIZE
    local_hostname: Optional[str] = None
    tenant_id: Optional[str] = None
    role: StoreRole = StoreRole.BOTH
    #: Key namespace for the pool. Two deployments that should not share cache
    #: set different values; bump it after any change to page layout or
    #: contents.
    namespace: str = DEFAULT_NAMESPACE
    #: Checkpoint identity the keys are namespaced by; see
    #: :meth:`resolve_model_key`.
    model_key: Optional[str] = None
    #: How many page keys go into one store call. Bounds the size of a single
    #: RPC without bounding how much a request may transfer.
    transfer_batch_size: int = 64
    #: Pass pages through a pinned host buffer instead of registering the KV
    #: pools with Mooncake. Costs a copy each way, but works without GPUDirect
    #: RDMA, which registering device memory requires.
    stage_through_host: bool = False
    #: Maximum aggregate bytes requested in a single `batch_get_into_multi_buffers`
    #: call. Keeps LOCAL_DISK DirectIO reads within Mooncake's 1.25 GiB ClientBuffer.
    max_read_batch_bytes: int = DEFAULT_MAX_READ_BATCH_BYTES
    #: Ask Mooncake Master to allocate new replicas on a segment sharing this
    #: node's `MOONCAKE_HOST_ID` before spilling across the east-west fabric.
    prefer_alloc_in_same_node: bool = False
    #: Explicit preferred segment name for `ReplicateConfig.preferred_segment`.
    preferred_segment: Optional[str] = None
    #: Run prefix loads asynchronously on a background thread pool so
    #: `start_load_kv` never stalls the forward pass or DEP4 lockstep peers.
    async_load: bool = False
    #: Number of concurrent background worker threads per rank when `async_load=True`.
    load_threads: int = 4
    #: Pass `prefer_alloc_in_same_node=True` (`group_by_target`) to
    #: `batch_get_into_multi_buffers` so Mooncake coalesces RDMA reads per target
    #: segment into a single transfer batch instead of submitting one batch per key.
    group_by_target: bool = True
    #: Maximum number of parked asynchronous prefix loads admitted concurrently per
    #: rank ahead of the compute scheduler (0 disables zero-token-budget pre-admission).
    max_inflight_async_loads: int = 0
    #: Primary-tier GPU KV utilization ceiling above which new zero-token-budget
    #: async prefix loads pause admission so active compute requests do not starve.
    async_load_kv_high_watermark: float = 0.60
    #: Run external prefix lookups asynchronously on a background thread pool as
    #: requests arrive so the scheduling loop never blocks on Master RPCs.
    lookup_async: bool = False
    #: Number of concurrent background worker threads for asynchronous prefix lookups.
    lookup_threads: int = 4
    #: When the store exposes `batch_probe_key`, probe prefix hits lease-free and
    #: grant leases only on keys actually scheduled for loading.
    selective_lease: bool = False
    #: When True (default when pre-admission is enabled), hold back waiting
    #: context requests whose external prefix match exceeds one chunk until
    #: enough GPU KV headroom frees up instead of letting normal scheduling
    #: truncate the prefix hit to a single chunk and recompute the rest.
    defer_large_prefix_truncation: bool = True
    #: Opt-in to allow an in-process KVCM2 Host DRAM tier (L1) ahead of the
    #: Mooncake pool (L2/L3). Requires slot-safe live index refresh and
    #: pre-suspend save drain fences.
    allow_host_cache_tier: bool = False
    #: Per-rank cap on concurrent Mooncake `batch_get_into_multi_buffers`
    #: transfers (0 disables the semaphore guardrail and defers to `load_threads`).
    max_concurrent_loads: int = 0
    #: Per-rank read bandwidth ceiling in MiB/s applied via token bucket before
    #: each Mooncake read batch to protect GEN-node EGM bandwidth (0 disables).
    load_bandwidth_limit_mbps: float = 0.0
    #: Per-rank save bandwidth ceiling in MiB/s applied via token bucket before
    #: each background Mooncake put batch (0 disables).
    save_bandwidth_limit_mbps: float = 0.0
    #: Token-bucket burst allowance in bytes for load/save bandwidth guardrails
    #: (0 uses an automatic burst of max(256 MiB, max_read_batch_bytes)).
    bandwidth_burst_bytes: int = 0
    #: Backpressure cap on queued background save batches; when reached, new
    #: best-effort save batches are dropped before pinning request pages (0 disables).
    max_pending_save_batches: int = 0
    #: Replace eager GPU write-through saves with eviction-triggered Host L1 ->
    #: Mooncake L2/L3 offload via KVCM2's bounded NUMA-local pinned eviction ring.
    #: Requires `allow_host_cache_tier=True`.
    eviction_only_save: bool = False
    #: Total byte budget of the per-rank NUMA-local pinned Host eviction ring.
    eviction_ring_bytes: int = 2 * (1 << 30)
    #: Proactive free-slot fraction kept on Host L1 to smooth eviction into the ring.
    eviction_host_reserve_fraction: float = 0.08
    #: Maximum Host pages proactively evicted per scheduling iteration into the ring.
    eviction_max_proactive_batch: int = 512
    #: Number of concurrent per-rank background worker threads draining the eviction ring.
    eviction_num_workers: int = 4
    #: Maximum pages popped per drainer worker batch (aligned to C++ coalesced notify).
    eviction_batch_size: int = 256
    #: Bounded producer backpressure wait (ms) when the eviction ring is full (0 drops immediately).
    eviction_enqueue_timeout_ms: int = 150
    #: Periodic interval (seconds) for logging Host-eviction ring telemetry (0 disables periodic).
    eviction_stats_log_interval_s: float = 60.0

    def __post_init__(self) -> None:
        """Reject settings that would fail later, inside a transfer."""
        if not self.master_server_address:
            raise ValueError("master_server_address is required")
        if self.local_buffer_size <= 0:
            raise ValueError("local_buffer_size must be > 0")
        if self.global_segment_size < 0:
            raise ValueError("global_segment_size must be >= 0")
        if self.transfer_batch_size <= 0:
            raise ValueError("transfer_batch_size must be > 0")
        if self.max_read_batch_bytes <= 0:
            raise ValueError("max_read_batch_bytes must be > 0")
        if self.load_threads <= 0:
            raise ValueError("load_threads must be > 0")
        if self.max_inflight_async_loads < 0:
            raise ValueError("max_inflight_async_loads must be >= 0")
        if not (0.0 < self.async_load_kv_high_watermark <= 1.0):
            raise ValueError("async_load_kv_high_watermark must be in (0.0, 1.0]")
        if self.lookup_threads <= 0:
            raise ValueError("lookup_threads must be > 0")
        if self.max_concurrent_loads < 0:
            raise ValueError("max_concurrent_loads must be >= 0")
        if self.load_bandwidth_limit_mbps < 0.0:
            raise ValueError("load_bandwidth_limit_mbps must be >= 0")
        if self.save_bandwidth_limit_mbps < 0.0:
            raise ValueError("save_bandwidth_limit_mbps must be >= 0")
        if self.bandwidth_burst_bytes < 0:
            raise ValueError("bandwidth_burst_bytes must be >= 0")
        if self.max_pending_save_batches < 0:
            raise ValueError("max_pending_save_batches must be >= 0")
        if self.eviction_only_save and not self.allow_host_cache_tier:
            raise ValueError("eviction_only_save requires allow_host_cache_tier=True")
        if self.eviction_ring_bytes <= 0:
            raise ValueError("eviction_ring_bytes must be > 0")
        if not (0.0 <= self.eviction_host_reserve_fraction <= 0.5):
            raise ValueError("eviction_host_reserve_fraction must be in [0.0, 0.5]")
        if self.eviction_max_proactive_batch <= 0:
            raise ValueError("eviction_max_proactive_batch must be > 0")
        if self.eviction_num_workers <= 0:
            raise ValueError("eviction_num_workers must be > 0")
        if self.eviction_batch_size <= 0:
            raise ValueError("eviction_batch_size must be > 0")
        if self.eviction_enqueue_timeout_ms < 0:
            raise ValueError("eviction_enqueue_timeout_ms must be >= 0")
        if self.eviction_stats_log_interval_s < 0.0:
            raise ValueError("eviction_stats_log_interval_s must be >= 0")

    @property
    def capacity_only(self) -> bool:
        """Whether this rank lends memory without transferring any KV."""
        return not self.role.transfers

    @staticmethod
    def from_file(path: str) -> "MooncakeStoreConnectorConfig":
        """Read the topology from a vLLM-compatible Mooncake JSON config."""
        with open(path) as handle:
            raw = json.load(handle)
        role = str(raw.get("role", StoreRole.BOTH.value)).strip().lower()
        try:
            parsed_role = StoreRole(role)
        except ValueError as exc:
            known = ", ".join(member.value for member in StoreRole)
            raise ValueError(f"role={role!r} in {path} is not one of: {known}") from exc
        return MooncakeStoreConnectorConfig(
            master_server_address=raw.get("master_server_address", ""),
            metadata_server=raw.get("metadata_server") or DEFAULT_METADATA_SERVER,
            protocol=raw.get("protocol", "rdma"),
            device_name=raw.get("device_name", ""),
            global_segment_size=parse_size(
                raw.get("global_segment_size", DEFAULT_GLOBAL_SEGMENT_SIZE), strict_units=True
            ),
            local_buffer_size=parse_size(
                raw.get("local_buffer_size", DEFAULT_LOCAL_BUFFER_SIZE), strict_units=True
            ),
            local_hostname=raw.get("local_hostname") or None,
            tenant_id=raw.get("tenant_id") or None,
            role=parsed_role,
            namespace=str(raw.get("namespace", DEFAULT_NAMESPACE)),
            model_key=raw.get("model_key") or None,
            transfer_batch_size=int(raw.get("transfer_batch_size", 64)),
            stage_through_host=bool(raw.get("stage_through_host", False)),
            max_read_batch_bytes=parse_size(
                raw.get("max_read_batch_bytes", DEFAULT_MAX_READ_BATCH_BYTES), strict_units=True
            ),
            prefer_alloc_in_same_node=bool(raw.get("prefer_alloc_in_same_node", False)),
            preferred_segment=raw.get("preferred_segment") or None,
            async_load=bool(raw.get("async_load", False)),
            load_threads=int(raw.get("load_threads", 4)),
            group_by_target=bool(raw.get("group_by_target", True)),
            max_inflight_async_loads=int(raw.get("max_inflight_async_loads", 0)),
            async_load_kv_high_watermark=float(raw.get("async_load_kv_high_watermark", 0.60)),
            lookup_async=bool(raw.get("lookup_async", False)),
            lookup_threads=int(raw.get("lookup_threads", 4)),
            selective_lease=bool(raw.get("selective_lease", False)),
            defer_large_prefix_truncation=bool(raw.get("defer_large_prefix_truncation", True)),
            allow_host_cache_tier=bool(raw.get("allow_host_cache_tier", False)),
            max_concurrent_loads=int(raw.get("max_concurrent_loads", 0)),
            load_bandwidth_limit_mbps=float(raw.get("load_bandwidth_limit_mbps", 0.0)),
            save_bandwidth_limit_mbps=float(raw.get("save_bandwidth_limit_mbps", 0.0)),
            bandwidth_burst_bytes=parse_size(
                raw.get("bandwidth_burst_bytes", 0), strict_units=True
            ),
            max_pending_save_batches=int(raw.get("max_pending_save_batches", 0)),
            eviction_only_save=bool(raw.get("eviction_only_save", False)),
            eviction_ring_bytes=parse_size(
                raw.get("eviction_ring_bytes", 2 * (1 << 30)), strict_units=True
            ),
            eviction_host_reserve_fraction=float(
                raw.get("eviction_host_reserve_fraction", 0.08)
            ),
            eviction_max_proactive_batch=int(raw.get("eviction_max_proactive_batch", 512)),
            eviction_num_workers=int(raw.get("eviction_num_workers", 4)),
            eviction_batch_size=int(raw.get("eviction_batch_size", 256)),
            eviction_enqueue_timeout_ms=int(raw.get("eviction_enqueue_timeout_ms", 150)),
            eviction_stats_log_interval_s=float(raw.get("eviction_stats_log_interval_s", 60.0)),
        )

    @staticmethod
    def resolve(llm_args: "TorchLlmArgs") -> "MooncakeStoreConnectorConfig":
        """The client config this rank should open, read from wherever it is.

        An inherited `MOONCAKE_CONFIG_PATH` wins, since it names a pool the
        deployment provisioned itself. Otherwise the config is the one this
        server rendered into `mooncake_store.run_dir`.
        """
        pool = pool_config(llm_args)
        run_dir = pool.run_dir if pool is not None else None
        path = os.getenv(CONFIG_PATH_ENV) or provisioned_config_path(run_dir)
        if not path:
            raise ValueError(
                f"The mooncake-store connector needs {CONFIG_PATH_ENV} set to a "
                "Mooncake JSON config (metadata_server, master_server_address, "
                "protocol, device_name, global_segment_size, local_buffer_size), "
                "or kv_connector_config.mooncake_store set so the server renders "
                "one. Set mooncake_store.run_dir as well if this rank was "
                "started by the launcher rather than spawned by the server, "
                "since it cannot inherit the path."
            )
        return MooncakeStoreConnectorConfig.from_file(path)

    def resolve_model_key(self, model: Any) -> str:
        """The model identity to namespace keys by.

        Deliberately has no default. Deriving one from the model path would let
        two checkpoints that share a directory name, such as `org-a/model` and
        `org-b/model`, agree on a namespace while disagreeing on what the pages
        mean, and each would read the other's KV as its own.
        """
        if self.model_key:
            return self.model_key
        raise ValueError(
            f"The mooncake-store connector needs a model key to namespace its "
            f"pool keys by, and there is no safe default: set the model_key "
            f"field of the Mooncake JSON config. Give it a value that "
            f"separates this checkpoint from any other an engine sharing the "
            f"pool might load, rather than one derived from {model!r}."
        )
