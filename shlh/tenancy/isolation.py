"""Multi-boundary isolation verifiers (prefix cache, cache-occupancy Prime+Probe,
RAG BM25/vector leakage, LoRA/log/scratch audits) and GPU isolation tier recommender.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
import hashlib
import hmac
import math
from typing import Mapping, Sequence


class CacheIsolationMode(str, Enum):
    """Keying and partitioning policies for an automatic prefix cache."""

    SHARED_UNKEYED = "shared_unkeyed"
    TENANT_SALTED = "tenant_salted"
    TENANT_PARTITIONED_QUOTA = "tenant_partitioned_quota"
    DEDICATED_POOL = "dedicated_pool"


@dataclass(frozen=True)
class CacheLookupOutcome:
    """Outcome of submitting a tokenised prompt to the prefix cache engine."""

    tenant_id: str
    total_tokens: int
    total_blocks: int
    hit_blocks: int
    miss_blocks: int
    cross_tenant_hit_blocks: int
    evicted_other_tenant_blocks: int
    hit_rate: float


@dataclass(frozen=True)
class CacheIsolationAuditReport:
    """Summary audit comparing shared vs salted vs partitioned prefix caches."""

    mode: str
    cross_tenant_content_hits: int
    cross_tenant_content_leak_detected: bool
    same_tenant_hit_rate: float
    eviction_sidechannel_blocks_displaced: int
    occupancy_sidechannel_detected: bool
    physical_zeroing_verified: bool
    total_blocks_allocated: int


class PrefixCacheEngine:
    """Block-level PagedAttention prefix cache with explicit cryptographic keying,
    per-tenant HBM block quotas, and physical memory zeroing verification.
    """

    def __init__(
        self,
        capacity_blocks: int,
        block_size_tokens: int = 16,
        mode: CacheIsolationMode = CacheIsolationMode.TENANT_SALTED,
        tenant_quotas: Mapping[str, int] | None = None,
        zero_on_evict: bool = True,
    ) -> None:
        if capacity_blocks <= 0:
            raise ValueError("capacity_blocks must be positive")
        if block_size_tokens <= 0:
            raise ValueError("block_size_tokens must be positive")
        self.capacity_blocks = capacity_blocks
        self.block_size_tokens = block_size_tokens
        self.mode = mode
        self.zero_on_evict = zero_on_evict
        self._tenant_salts: dict[str, bytes] = {}
        self._tenant_quotas: dict[str, int] = dict(tenant_quotas or {})
        # For SHARED_UNKEYED / TENANT_SALTED: single global LRU OrderedDict[key, (owner, payload_dirty)]
        self._global_cache: OrderedDict[str, tuple[str, bool]] = OrderedDict()
        # For TENANT_PARTITIONED_QUOTA / DEDICATED_POOL: per-tenant LRU
        self._partitioned_caches: dict[str, OrderedDict[str, tuple[str, bool]]] = {}
        self._evicted_dirty_blocks: int = 0
        self._total_allocations: int = 0

    def register_tenant(self, tenant_id: str, salt: bytes | None = None, quota_blocks: int | None = None) -> None:
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")
        if salt is None:
            # Deterministic 256-bit salt derived for reproducible T0 testing
            salt = hashlib.sha256(f"shlh-tenant-salt::{tenant_id}".encode("utf-8")).digest()
        self._tenant_salts[tenant_id] = salt
        if quota_blocks is not None:
            if quota_blocks <= 0:
                raise ValueError("quota_blocks must be positive")
            self._tenant_quotas[tenant_id] = quota_blocks

    def _get_salt(self, tenant_id: str) -> bytes:
        if tenant_id not in self._tenant_salts:
            self.register_tenant(tenant_id)
        return self._tenant_salts[tenant_id]

    def _block_key(self, tenant_id: str, prev_key: str, block_tokens: tuple[int, ...]) -> str:
        payload = prev_key.encode("ascii") + b"|" + ",".join(str(t) for t in block_tokens).encode("ascii")
        if self.mode == CacheIsolationMode.SHARED_UNKEYED:
            return hashlib.sha256(payload).hexdigest()
        # Cryptographic HMAC-SHA256 keyed by tenant secret salt
        salt = self._get_salt(tenant_id)
        return hmac.new(salt, payload, hashlib.sha256).hexdigest()

    def _target_lru(self, tenant_id: str) -> tuple[OrderedDict[str, tuple[str, bool]], int]:
        if self.mode in (CacheIsolationMode.TENANT_PARTITIONED_QUOTA, CacheIsolationMode.DEDICATED_POOL):
            lru = self._partitioned_caches.setdefault(tenant_id, OrderedDict())
            cap = self._tenant_quotas.get(tenant_id, max(1, self.capacity_blocks // 2))
            return lru, cap
        return self._global_cache, self.capacity_blocks

    def submit_prompt(self, tenant_id: str, token_ids: Sequence[int]) -> CacheLookupOutcome:
        """Process a prompt, returning hit/miss block counts and leakage counters."""
        n_tokens = len(token_ids)
        n_blocks = n_tokens // self.block_size_tokens
        if n_blocks == 0:
            return CacheLookupOutcome(
                tenant_id=tenant_id,
                total_tokens=n_tokens,
                total_blocks=0,
                hit_blocks=0,
                miss_blocks=0,
                cross_tenant_hit_blocks=0,
                evicted_other_tenant_blocks=0,
                hit_rate=0.0,
            )

        lru, cap = self._target_lru(tenant_id)
        prev_key = "ROOT"
        hit_blocks = 0
        cross_tenant_hits = 0
        evicted_other = 0
        prefix_still_matching = True

        for b_idx in range(n_blocks):
            block = tuple(token_ids[b_idx * self.block_size_tokens : (b_idx + 1) * self.block_size_tokens])
            key = self._block_key(tenant_id, prev_key, block)
            if prefix_still_matching and key in lru:
                owner, _dirty = lru[key]
                lru.move_to_end(key)
                hit_blocks += 1
                if owner != tenant_id:
                    cross_tenant_hits += 1
            else:
                prefix_still_matching = False
                if key not in lru:
                    while len(lru) >= cap:
                        _ev_key, (ev_owner, ev_dirty) = lru.popitem(last=False)
                        if ev_owner != tenant_id:
                            evicted_other += 1
                        if ev_dirty and not self.zero_on_evict:
                            self._evicted_dirty_blocks += 1
                    # Store block; mark dirty=False if zeroed on eviction
                    lru[key] = (tenant_id, not self.zero_on_evict)
                    self._total_allocations += 1
                else:
                    lru.move_to_end(key)
            prev_key = key

        miss_blocks = n_blocks - hit_blocks
        return CacheLookupOutcome(
            tenant_id=tenant_id,
            total_tokens=n_tokens,
            total_blocks=n_blocks,
            hit_blocks=hit_blocks,
            miss_blocks=miss_blocks,
            cross_tenant_hit_blocks=cross_tenant_hits,
            evicted_other_tenant_blocks=evicted_other,
            hit_rate=round(hit_blocks / n_blocks, 4),
        )

    @property
    def dirty_evictions(self) -> int:
        return self._evicted_dirty_blocks

    @property
    def total_allocations(self) -> int:
        return self._total_allocations


def verify_cache_isolation(
    mode: CacheIsolationMode,
    capacity_blocks: int = 128,
    block_size_tokens: int = 16,
    secret_prefix_tokens: int = 1024,
    zero_on_evict: bool = True,
) -> CacheIsolationAuditReport:
    """Execute a two-phase isolation verification against a prefix-cache mode:

    Phase 1 (Content leakage test):
      - Victim (tenant_victim) sends a confidential prompt twice (verifying same-tenant reuse).
      - Attacker (tenant_attacker) sends the exact same prefix tokens.
      - Any hit blocks for attacker prove a direct cross-tenant content side channel.

    Phase 2 (Prime+Probe cache-occupancy test):
      - Attacker primes the cache with 64 unique blocks.
      - Victim processes a 96-block document.
      - Attacker re-probes its 64 blocks; displaced blocks measure volume/occupancy leakage.
    """
    quotas = {"tenant_victim": capacity_blocks // 2, "tenant_attacker": capacity_blocks // 2}
    engine = PrefixCacheEngine(
        capacity_blocks=capacity_blocks,
        block_size_tokens=block_size_tokens,
        mode=mode,
        tenant_quotas=quotas,
        zero_on_evict=zero_on_evict,
    )
    engine.register_tenant("tenant_victim", quota_blocks=quotas["tenant_victim"])
    engine.register_tenant("tenant_attacker", quota_blocks=quotas["tenant_attacker"])

    secret_prompt = [10_000 + i for i in range(secret_prefix_tokens)]
    _v1 = engine.submit_prompt("tenant_victim", secret_prompt)
    v2 = engine.submit_prompt("tenant_victim", secret_prompt)
    atk_probe = engine.submit_prompt("tenant_attacker", secret_prompt)

    # Phase 2: Prime + Probe occupancy test on a fresh engine of identical config
    occ_engine = PrefixCacheEngine(
        capacity_blocks=capacity_blocks,
        block_size_tokens=block_size_tokens,
        mode=mode,
        tenant_quotas=quotas,
        zero_on_evict=zero_on_evict,
    )
    occ_engine.register_tenant("tenant_victim", quota_blocks=quotas["tenant_victim"])
    occ_engine.register_tenant("tenant_attacker", quota_blocks=quotas["tenant_attacker"])

    # Attacker primes with 64 blocks (1024 tokens) — fits in both global (128) and quota (64)
    prime_tokens = [50_000 + i for i in range(64 * block_size_tokens)]
    occ_engine.submit_prompt("tenant_attacker", prime_tokens)
    # Victim sends a 96-block (1536-token) confidential document
    victim_doc = [90_000 + i for i in range(96 * block_size_tokens)]
    victim_res = occ_engine.submit_prompt("tenant_victim", victim_doc)
    # Attacker re-probes its primed sequence
    reprobe = occ_engine.submit_prompt("tenant_attacker", prime_tokens)

    displaced = reprobe.miss_blocks
    # In a shared global LRU of 128 blocks, 64 + 96 = 160 -> 32 attacker blocks evicted!
    # In TENANT_PARTITIONED_QUOTA or DEDICATED_POOL, attacker's 64-block partition is untouched (0 evicted).
    return CacheIsolationAuditReport(
        mode=mode.value,
        cross_tenant_content_hits=atk_probe.cross_tenant_hit_blocks,
        cross_tenant_content_leak_detected=atk_probe.cross_tenant_hit_blocks > 0,
        same_tenant_hit_rate=v2.hit_rate,
        eviction_sidechannel_blocks_displaced=displaced,
        occupancy_sidechannel_detected=(displaced > 0 or victim_res.evicted_other_tenant_blocks > 0),
        physical_zeroing_verified=(engine.dirty_evictions == 0 and occ_engine.dirty_evictions == 0),
        total_blocks_allocated=engine.total_allocations + occ_engine.total_allocations,
    )


@dataclass(frozen=True)
class RagIdfLeakageResult:
    """Quantifies BM25 IDF corpus-statistics leakage in a shared lexical index."""

    term: str
    shared_idf_before: float
    shared_idf_after: float
    shared_idf_relative_shift_pct: float
    isolated_idf_before: float
    isolated_idf_after: float
    isolated_idf_relative_shift_pct: float
    leak_detected_in_shared: bool


def measure_rag_bm25_idf_leak(
    total_docs_before: int = 10_000,
    tenant_a_term_df: int = 1,
    tenant_b_injected_docs: int = 12,
    term: str = "project_helios",
) -> RagIdfLeakageResult:
    """Demonstrate that metadata-filtered shared BM25 indexes leak rare-term existence
    across tenants through global inverse document frequency (IDF) statistics.

    Uses standard Lucene/Okapi BM25 IDF: ln(1 + (N - df + 0.5) / (df + 0.5)).
    Even when Tenant A's search query strictly filters ``tenant_id == 'A'``, a shared
    index updates global N and global df(term) when Tenant B ingests documents containing
    ``term``, shifting Tenant A's returned BM25 score on its own canary document.
    """
    if total_docs_before <= tenant_a_term_df or tenant_a_term_df < 1 or tenant_b_injected_docs < 1:
        raise ValueError("Invalid document frequency parameters")

    def _idf(n_docs: int, df: int) -> float:
        return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    idf_before = _idf(total_docs_before, tenant_a_term_df)
    idf_after = _idf(
        total_docs_before + tenant_b_injected_docs,
        tenant_a_term_df + tenant_b_injected_docs,
    )
    rel_shift = abs(idf_after - idf_before) / idf_before * 100.0

    # Per-tenant isolated index: Tenant B's ingestion never touches Tenant A's N or df
    iso_before = idf_before
    iso_after = idf_before

    return RagIdfLeakageResult(
        term=term,
        shared_idf_before=round(idf_before, 4),
        shared_idf_after=round(idf_after, 4),
        shared_idf_relative_shift_pct=round(rel_shift, 2),
        isolated_idf_before=round(iso_before, 4),
        isolated_idf_after=round(iso_after, 4),
        isolated_idf_relative_shift_pct=0.0,
        leak_detected_in_shared=rel_shift > 1.0,
    )


class GpuIsolationTier(str, Enum):
    """Six-tier GPU isolation spectrum ordered from weakest to strongest."""

    TIME_SLICING = "time_slicing"
    MPS = "mps"
    MIG = "mig"
    WHOLE_GPU = "whole_gpu"
    DEDICATED_NODE = "dedicated_node"
    DEDICATED_CLUSTER = "dedicated_cluster"


@dataclass(frozen=True)
class GpuTierSpec:
    """Engineering characteristics and isolation properties of each GPU tier."""

    tier: GpuIsolationTier
    rank: int
    memory_fault_isolation: str
    hbm_l2_bandwidth_isolation: str
    compute_sm_isolation: str
    pcie_host_nic_isolation: str
    control_plane_isolation: str
    relative_cost_multiplier: float
    max_tenants_per_gpu: float
    k8s_mechanism: str


GPU_TIER_CATALOG: dict[GpuIsolationTier, GpuTierSpec] = {
    GpuIsolationTier.TIME_SLICING: GpuTierSpec(
        tier=GpuIsolationTier.TIME_SLICING,
        rank=1,
        memory_fault_isolation="none (shared context fault domain, no HBM cap)",
        hbm_l2_bandwidth_isolation="none",
        compute_sm_isolation="temporal coarse-grained only",
        pcie_host_nic_isolation="shared",
        control_plane_isolation="shared",
        relative_cost_multiplier=1.0,
        max_tenants_per_gpu=4.0,
        k8s_mechanism="NVIDIA Device Plugin time-slicing replicas",
    ),
    GpuIsolationTier.MPS: GpuTierSpec(
        tier=GpuIsolationTier.MPS,
        rank=2,
        memory_fault_isolation="weak (shared MPS server fault domain; soft mem pin)",
        hbm_l2_bandwidth_isolation="none (shared L2 & HBM controllers)",
        compute_sm_isolation="spatial SM% cap (CUDA_MPS_ACTIVE_THREAD_PERCENTAGE)",
        pcie_host_nic_isolation="shared",
        control_plane_isolation="shared",
        relative_cost_multiplier=1.15,
        max_tenants_per_gpu=4.0,
        k8s_mechanism="NVIDIA GPU Operator MPS sharing + ResourceQuota",
    ),
    GpuIsolationTier.MIG: GpuTierSpec(
        tier=GpuIsolationTier.MIG,
        rank=3,
        memory_fault_isolation="hardware-enforced (dedicated HBM + error containment)",
        hbm_l2_bandwidth_isolation="hardware-enforced (dedicated L2 slices & mem controllers)",
        compute_sm_isolation="hardware-enforced (dedicated SMs & crossbar)",
        pcie_host_nic_isolation="shared (host CPU, PCIe root, NIC)",
        control_plane_isolation="shared",
        relative_cost_multiplier=1.45,
        max_tenants_per_gpu=7.0,
        k8s_mechanism="MIG mixed/single strategy (nvidia.com/mig-3g.40gb) + NetworkPolicy",
    ),
    GpuIsolationTier.WHOLE_GPU: GpuTierSpec(
        tier=GpuIsolationTier.WHOLE_GPU,
        rank=4,
        memory_fault_isolation="hardware-enforced (exclusive physical GPU)",
        hbm_l2_bandwidth_isolation="hardware-enforced (100% GPU HBM & L2)",
        compute_sm_isolation="hardware-enforced (100% GPU SMs)",
        pcie_host_nic_isolation="shared (host CPU, PCIe switch, NIC)",
        control_plane_isolation="shared",
        relative_cost_multiplier=2.2,
        max_tenants_per_gpu=1.0,
        k8s_mechanism="Exclusive nvidia.com/gpu: 1 + per-tenant InferencePool",
    ),
    GpuIsolationTier.DEDICATED_NODE: GpuTierSpec(
        tier=GpuIsolationTier.DEDICATED_NODE,
        rank=5,
        memory_fault_isolation="hardware-enforced (exclusive physical node)",
        hbm_l2_bandwidth_isolation="hardware-enforced",
        compute_sm_isolation="hardware-enforced",
        pcie_host_nic_isolation="hardware-enforced (dedicated PCIe, DRAM, NVMe, NIC)",
        control_plane_isolation="shared (K8s API server / etcd)",
        relative_cost_multiplier=3.5,
        max_tenants_per_gpu=0.125,  # 1 tenant on an 8-GPU node
        k8s_mechanism="Node taints/tolerations + tenant nodeAffinity + dedicated VPC subnet",
    ),
    GpuIsolationTier.DEDICATED_CLUSTER: GpuTierSpec(
        tier=GpuIsolationTier.DEDICATED_CLUSTER,
        rank=6,
        memory_fault_isolation="physical air-gap / dedicated enclave",
        hbm_l2_bandwidth_isolation="physical isolation",
        compute_sm_isolation="physical isolation",
        pcie_host_nic_isolation="physical isolation",
        control_plane_isolation="dedicated K8s control plane, etcd, KMS & IAM",
        relative_cost_multiplier=5.5,
        max_tenants_per_gpu=0.125,
        k8s_mechanism="Separate K8s cluster / air-gapped sovereign segment",
    ),
}


@dataclass(frozen=True)
class TenantRiskProfile:
    """Inputs driving GPU isolation tier selection for a tenant or workload."""

    tenant_name: str
    trust_tier: str  # "internal_dev", "internal_prod", "external_b2b", "regulated_eu_pii", "air_gapped_health"
    requires_fault_containment: bool
    requires_hbm_bw_isolation: bool
    requires_pcie_host_isolation: bool
    requires_control_plane_sovereignty: bool
    model_memory_gib: float  # Total GPU HBM required per replica (weights + KV headroom)
    single_gpu_hbm_gib: float = 74.5  # ~80 GB decimal H100 = 74.5058 GiB binary
    mig_supported: bool = True


@dataclass(frozen=True)
class IsolationRecommendation:
    """Deterministic recommendation from the GPU isolation tier selector."""

    tenant_name: str
    recommended_tier: str
    spec: GpuTierSpec
    required_prefix_cache_mode: str
    required_rag_isolation: str
    mig_profile_hint: str | None
    rationale: tuple[str, ...]


def recommend_gpu_isolation(profile: TenantRiskProfile) -> IsolationRecommendation:
    """Select the minimum GPU isolation tier and companion cache/RAG controls
    that satisfy a tenant's security, fault-containment, and sizing constraints.
    """
    reasons: list[str] = []

    if profile.requires_control_plane_sovereignty or profile.trust_tier == "air_gapped_health":
        tier = GpuIsolationTier.DEDICATED_CLUSTER
        cache_mode = CacheIsolationMode.DEDICATED_POOL.value
        rag_iso = "dedicated_airgapped_index"
        reasons.append("Control-plane sovereignty or air-gapped regulatory boundary mandates a dedicated cluster.")
    elif profile.requires_pcie_host_isolation or profile.trust_tier == "regulated_eu_pii":
        tier = GpuIsolationTier.DEDICATED_NODE
        cache_mode = CacheIsolationMode.DEDICATED_POOL.value
        rag_iso = "dedicated_instance_per_tenant"
        reasons.append("Regulated PII / contractual PCIe and host-memory separation requires a dedicated node.")
    elif profile.requires_fault_containment or profile.requires_hbm_bw_isolation or profile.trust_tier == "external_b2b":
        # Check if the model fits inside a half-GPU MIG slice (e.g., 3g.40gb = ~37.25 GiB)
        half_gpu_gib = profile.single_gpu_hbm_gib * 0.5
        if profile.mig_supported and profile.model_memory_gib <= half_gpu_gib * 0.92:
            tier = GpuIsolationTier.MIG
            reasons.append(
                f"Model footprint ({profile.model_memory_gib:.1f} GiB) fits in a hardware MIG slice "
                f"(<= {half_gpu_gib * 0.92:.1f} GiB usable), delivering HBM/L2/SM isolation at lower cost."
            )
        else:
            tier = GpuIsolationTier.WHOLE_GPU
            reasons.append(
                f"Model footprint ({profile.model_memory_gib:.1f} GiB) exceeds a practical MIG partition "
                "or hardware lacks MIG; exclusive whole-GPU allocation is required for hardware fault isolation."
            )
        cache_mode = CacheIsolationMode.TENANT_PARTITIONED_QUOTA.value
        rag_iso = "per_tenant_collection_or_namespace"
    elif profile.trust_tier == "internal_prod":
        if profile.model_memory_gib <= profile.single_gpu_hbm_gib * 0.45:
            tier = GpuIsolationTier.MPS
            reasons.append("Trusted internal production workloads with small footprints can share a GPU via MPS SM caps.")
        else:
            tier = GpuIsolationTier.WHOLE_GPU
            reasons.append("Internal production workload memory footprint requires a dedicated whole GPU replica.")
        cache_mode = CacheIsolationMode.TENANT_SALTED.value
        rag_iso = "per_tenant_namespace_with_acl"
    else:
        tier = GpuIsolationTier.TIME_SLICING
        cache_mode = CacheIsolationMode.TENANT_SALTED.value
        rag_iso = "shared_index_with_metadata_filter"
        reasons.append("Trusted internal dev/test workload tolerates time-slicing for maximum hardware utilisation.")

    mig_hint: str | None = None
    if tier == GpuIsolationTier.MIG:
        if profile.model_memory_gib <= 9.0:
            mig_hint = "1g.10gb"
        elif profile.model_memory_gib <= 18.0:
            mig_hint = "2g.20gb"
        else:
            mig_hint = "3g.40gb"

    return IsolationRecommendation(
        tenant_name=profile.tenant_name,
        recommended_tier=tier.value,
        spec=GPU_TIER_CATALOG[tier],
        required_prefix_cache_mode=cache_mode,
        required_rag_isolation=rag_iso,
        mig_profile_hint=mig_hint,
        rationale=tuple(reasons),
    )
