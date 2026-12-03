"""Physical interconnect hierarchy, nvidia-smi topo parser, and NCCL affinity validator.

All bandwidth figures explicitly distinguish:
- decimal GB/s (10^9 bytes/s) vs binary GiB/s (2^30 bytes/s)
- network line rate Gb/s (10^9 bits/s) vs byte throughput GB/s (Gb/s / 8)
- unidirectional vs bidirectional aggregate bandwidth
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple

DECIMAL_GB = 1_000_000_000
BINARY_GIB = 1_073_741_824


def gb_to_gib(gb: float) -> float:
    """Convert decimal gigabytes (10^9 B) to binary gibibytes (2^30 B)."""
    return gb * DECIMAL_GB / BINARY_GIB


def gib_to_gb(gib: float) -> float:
    """Convert binary gibibytes (2^30 B) to decimal gigabytes (10^9 B)."""
    return gib * BINARY_GIB / DECIMAL_GB


def gbps_to_gb_per_s(gbps: float) -> float:
    """Convert decimal gigabits per second (10^9 bits/s) to decimal GB/s."""
    return gbps / 8.0


@dataclass(frozen=True)
class InterconnectSpec:
    """Datasheet and effective collective parameters for a GPU or network fabric."""

    key: str
    name: str
    scope: str  # "intra_node" or "inter_node"
    raw_unidir_gb_s: float  # decimal GB/s per direction per GPU/port
    raw_bidir_gb_s: float  # decimal GB/s aggregate bidirectional
    effective_unidir_gb_s: float  # achieved payload GB/s after framing/protocol overhead
    base_latency_us: float  # per-hop point-to-point / collective startup latency (us)
    tail_p99_multiplier: float  # p99 / p50 latency multiplier under moderate load
    supports_gpudirect_rdma: bool
    supports_nvls_sharp: bool
    notes: str

    @property
    def raw_unidir_gib_s(self) -> float:
        return gb_to_gib(self.raw_unidir_gb_s)

    @property
    def effective_unidir_gib_s(self) -> float:
        return gb_to_gib(self.effective_unidir_gb_s)

    @property
    def payload_efficiency(self) -> float:
        return self.effective_unidir_gb_s / self.raw_unidir_gb_s

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["raw_unidir_gib_s"] = round(self.raw_unidir_gib_s, 3)
        d["effective_unidir_gib_s"] = round(self.effective_unidir_gib_s, 3)
        d["payload_efficiency"] = round(self.payload_efficiency, 4)
        return d


# Reference fabric catalogue (decimal GB/s = 10^9 B/s; Gb/s / 8 = GB/s)
INTERCONNECT_CATALOG: Dict[str, InterconnectSpec] = {
    "nvlink5_b200": InterconnectSpec(
        key="nvlink5_b200",
        name="NVLink 5.0 / NVSwitch Gen4 (Blackwell / NVL72)",
        scope="intra_node",
        raw_unidir_gb_s=900.0,
        raw_bidir_gb_s=1800.0,
        effective_unidir_gb_s=792.0,  # ~88% effective collective busbw
        base_latency_us=0.70,
        tail_p99_multiplier=1.08,
        supports_gpudirect_rdma=True,
        supports_nvls_sharp=True,
        notes="18 links x 50 GB/s unidir per GPU; rack-scale 72-GPU coherent NVLink domain.",
    ),
    "nvlink4_h100": InterconnectSpec(
        key="nvlink4_h100",
        name="NVLink 4.0 / NVSwitch Gen3 (Hopper 8x H100 SXM)",
        scope="intra_node",
        raw_unidir_gb_s=450.0,
        raw_bidir_gb_s=900.0,
        effective_unidir_gb_s=396.0,  # ~88% effective collective busbw
        base_latency_us=0.85,
        tail_p99_multiplier=1.10,
        supports_gpudirect_rdma=True,
        supports_nvls_sharp=True,
        notes="18 links x 25 GB/s unidir per GPU; full all-to-all bisection across 8 GPUs.",
    ),
    "pcie5_x16_pix": InterconnectSpec(
        key="pcie5_x16_pix",
        name="PCIe Gen5 x16 (Single Switch PIX)",
        scope="intra_node",
        raw_unidir_gb_s=63.02,
        raw_bidir_gb_s=126.03,
        effective_unidir_gb_s=53.5,  # ~85% after 128b/130b + TLP header overhead
        base_latency_us=1.80,
        tail_p99_multiplier=1.22,
        supports_gpudirect_rdma=True,
        supports_nvls_sharp=False,
        notes="Direct peer-to-peer DMA through a shared PCIe Gen5 switch.",
    ),
    "pcie4_x16_pix": InterconnectSpec(
        key="pcie4_x16_pix",
        name="PCIe Gen4 x16 (Single Switch PIX)",
        scope="intra_node",
        raw_unidir_gb_s=31.51,
        raw_bidir_gb_s=63.02,
        effective_unidir_gb_s=26.5,  # ~84% effective payload
        base_latency_us=2.40,
        tail_p99_multiplier=1.25,
        supports_gpudirect_rdma=True,
        supports_nvls_sharp=False,
        notes="Common PCIe Gen4 server topology; 14.9x slower than NVLink 4.0.",
    ),
    "cross_numa_sys": InterconnectSpec(
        key="cross_numa_sys",
        name="Cross-NUMA Host Bridge (SYS / UPI / xGMI Fallback)",
        scope="intra_node",
        raw_unidir_gb_s=32.0,
        raw_bidir_gb_s=64.0,
        effective_unidir_gb_s=18.0,  # bounce through host DRAM + socket interconnect
        base_latency_us=8.50,
        tail_p99_multiplier=1.65,
        supports_gpudirect_rdma=False,
        supports_nvls_sharp=False,
        notes="Triggered when P2P is disabled or GPUs/NICs cross CPU sockets via SYS.",
    ),
    "ib_xdr_800g": InterconnectSpec(
        key="ib_xdr_800g",
        name="InfiniBand XDR (800 Gb/s per port)",
        scope="inter_node",
        raw_unidir_gb_s=100.0,
        raw_bidir_gb_s=200.0,
        effective_unidir_gb_s=92.0,
        base_latency_us=1.05,
        tail_p99_multiplier=1.12,
        supports_gpudirect_rdma=True,
        supports_nvls_sharp=False,
        notes="Credit-based lossless RDMA fabric for Blackwell-generation clusters.",
    ),
    "ib_ndr_400g": InterconnectSpec(
        key="ib_ndr_400g",
        name="InfiniBand NDR (400 Gb/s per port)",
        scope="inter_node",
        raw_unidir_gb_s=50.0,
        raw_bidir_gb_s=100.0,
        effective_unidir_gb_s=45.5,  # ~91% RDMA efficiency
        base_latency_us=1.25,
        tail_p99_multiplier=1.14,
        supports_gpudirect_rdma=True,
        supports_nvls_sharp=False,
        notes="Standard Hopper rail-optimised fabric; 8 rails = 364 GB/s effective/node.",
    ),
    "ib_hdr_200g": InterconnectSpec(
        key="ib_hdr_200g",
        name="InfiniBand HDR (200 Gb/s per port)",
        scope="inter_node",
        raw_unidir_gb_s=25.0,
        raw_bidir_gb_s=50.0,
        effective_unidir_gb_s=22.5,
        base_latency_us=1.55,
        tail_p99_multiplier=1.16,
        supports_gpudirect_rdma=True,
        supports_nvls_sharp=False,
        notes="Previous-generation credit-based InfiniBand RDMA fabric.",
    ),
    "rocev2_400g_tuned": InterconnectSpec(
        key="rocev2_400g_tuned",
        name="RoCEv2 400GbE (ECN + DCQCN Tuned)",
        scope="inter_node",
        raw_unidir_gb_s=50.0,
        raw_bidir_gb_s=100.0,
        effective_unidir_gb_s=43.0,  # Ethernet + IP + UDP + BTH header overhead
        base_latency_us=2.80,
        tail_p99_multiplier=1.45,
        supports_gpudirect_rdma=True,
        supports_nvls_sharp=False,
        notes="Well-tuned lossless Ethernet; low steady overhead but higher tail variance than IB.",
    ),
    "rocev2_400g_congested": InterconnectSpec(
        key="rocev2_400g_congested",
        name="RoCEv2 400GbE (PFC Pause-Frame / ECN Contention)",
        scope="inter_node",
        raw_unidir_gb_s=50.0,
        raw_bidir_gb_s=100.0,
        effective_unidir_gb_s=24.0,  # PFC pause storms & head-of-line blocking
        base_latency_us=14.0,
        tail_p99_multiplier=4.80,
        supports_gpudirect_rdma=True,
        supports_nvls_sharp=False,
        notes="Mistuned ECN thresholds trigger PFC pause frames and severe decode jitter.",
    ),
    "tcp_socket_100g": InterconnectSpec(
        key="tcp_socket_100g",
        name="TCP/IP Socket Fallback (100GbE, No GPUDirect RDMA)",
        scope="inter_node",
        raw_unidir_gb_s=12.5,
        raw_bidir_gb_s=25.0,
        effective_unidir_gb_s=7.2,  # GPU->Host->Kernel TCP->NIC copy path
        base_latency_us=42.0,
        tail_p99_multiplier=3.20,
        supports_gpudirect_rdma=False,
        supports_nvls_sharp=False,
        notes="Silent NCCL socket fallback: 6.3x slower than NDR RDMA and 33x higher latency.",
    ),
}

# Link quality ranking from best to worst for topology comparisons
LINK_RANK: Dict[str, int] = {
    "X": 0,
    "NV18": 1,
    "NV12": 2,
    "NV8": 3,
    "NV6": 4,
    "NV4": 5,
    "NV2": 6,
    "NV1": 7,
    "PIX": 10,
    "PXB": 20,
    "PHB": 30,
    "NODE": 40,
    "SYS": 50,
}

GDR_LEVEL_RANK: Dict[str, int] = {
    "LOC": 0,
    "PIX": 10,
    "PXB": 20,
    "PHB": 30,
    "NODE": 40,
    "SYS": 50,
}


def link_rank(link_code: str) -> int:
    """Return numeric distance rank for an nvidia-smi topo link code (lower is closer)."""
    code = link_code.strip().upper()
    if code in LINK_RANK:
        return LINK_RANK[code]
    if code.startswith("NV"):
        return 8
    raise ValueError(f"Unrecognised nvidia-smi topo link code: {link_code!r}")


@dataclass
class TopologyMatrix:
    """Parsed representation of `nvidia-smi topo -m` output."""

    gpus: List[str]
    nics: List[str]
    gpu_to_gpu: Dict[Tuple[str, str], str]
    gpu_to_nic: Dict[Tuple[str, str], str]
    gpu_numa: Dict[str, int]
    nic_numa: Dict[str, int] = field(default_factory=dict)

    def link_between(self, a: str, b: str) -> str:
        if (a, b) in self.gpu_to_gpu:
            return self.gpu_to_gpu[(a, b)]
        if (a, b) in self.gpu_to_nic:
            return self.gpu_to_nic[(a, b)]
        raise KeyError(f"No topology entry for pair ({a}, {b})")

    def best_nic_for_gpu(self, gpu: str) -> Optional[Tuple[str, str]]:
        """Return (nic_name, link_code) for the topologically closest NIC to `gpu`."""
        candidates = [(nic, self.gpu_to_nic[(gpu, nic)]) for nic in self.nics if (gpu, nic) in self.gpu_to_nic]
        if not candidates:
            return None
        candidates.sort(key=lambda item: (link_rank(item[1]), item[0]))
        return candidates[0]


def parse_nvidia_smi_topo(text: str) -> TopologyMatrix:
    """Parse a standard `nvidia-smi topo -m` table into a structured TopologyMatrix.

    Supports GPU rows (GPU0..GPUk), NIC columns (NIC0..NICm or mlx5_k), and trailing
    CPU Affinity / NUMA Affinity columns. Stops before the `Legend:` section.
    """
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    header_idx: Optional[int] = None
    for i, ln in enumerate(lines):
        tokens = ln.split()
        if tokens and tokens[0].startswith("GPU"):
            header_idx = i
            break
    if header_idx is None:
        raise ValueError("Could not locate GPU header line in nvidia-smi topo -m output.")

    header_tokens = lines[header_idx].split()
    device_cols: List[str] = []
    for tok in header_tokens:
        if tok.startswith("GPU") or tok.startswith("NIC") or tok.startswith("mlx5"):
            device_cols.append(tok)
        else:
            break
    if not device_cols:
        raise ValueError("No GPU or NIC columns found in topology header.")

    gpus = [c for c in device_cols if c.startswith("GPU")]
    nics = [c for c in device_cols if not c.startswith("GPU")]
    n_cols = len(device_cols)

    gpu_to_gpu: Dict[Tuple[str, str], str] = {}
    gpu_to_nic: Dict[Tuple[str, str], str] = {}
    gpu_numa: Dict[str, int] = {}
    nic_numa: Dict[str, int] = {}

    for ln in lines[header_idx + 1 :]:
        if ln.startswith("Legend:") or ln.startswith("---"):
            break
        parts = ln.split()
        if not parts:
            continue
        row_dev = parts[0]
        if not (row_dev.startswith("GPU") or row_dev.startswith("NIC") or row_dev.startswith("mlx5")):
            continue
        if len(parts) < 1 + n_cols:
            raise ValueError(f"Malformed topology row for {row_dev}: expected at least {1 + n_cols} fields, got {len(parts)}")

        cells = parts[1 : 1 + n_cols]
        trailing = parts[1 + n_cols :]

        # Extract NUMA node from trailing metadata if present (e.g., "0-31 0 N/A" -> NUMA 0)
        numa_id = 0
        for tok in trailing:
            if tok.isdigit():
                numa_id = int(tok)
                break

        if row_dev.startswith("GPU"):
            gpu_numa[row_dev] = numa_id
            for col_dev, cell in zip(device_cols, cells):
                link_rank(cell)  # validate link code
                if col_dev.startswith("GPU"):
                    gpu_to_gpu[(row_dev, col_dev)] = cell
                else:
                    gpu_to_nic[(row_dev, col_dev)] = cell
        else:
            nic_numa[row_dev] = numa_id
            for col_dev, cell in zip(device_cols, cells):
                if col_dev.startswith("GPU"):
                    gpu_to_nic.setdefault((col_dev, row_dev), cell)

    if len(gpu_numa) != len(gpus):
        raise ValueError(f"Expected {len(gpus)} GPU rows, parsed {len(gpu_numa)}.")

    return TopologyMatrix(
        gpus=gpus,
        nics=nics,
        gpu_to_gpu=gpu_to_gpu,
        gpu_to_nic=gpu_to_nic,
        gpu_numa=gpu_numa,
        nic_numa=nic_numa,
    )


@dataclass
class NCCLAuditFinding:
    """A single diagnostic finding from topology or NCCL environment validation."""

    severity: str  # "CRITICAL", "WARNING", "INFO"
    code: str
    message: str
    impact_factor: float = 1.0  # slowdown multiplier (>1.0 degrades throughput)
    remediation: str = ""


@dataclass
class NCCLAuditReport:
    """Combined hardware topology and NCCL runtime configuration audit result."""

    passed: bool
    intra_node_fabric: str
    inter_node_fabric: str
    expected_intra_busbw_gb_s: float
    achieved_intra_busbw_gb_s: float
    expected_inter_busbw_gb_s: float
    achieved_inter_busbw_gb_s: float
    intra_degradation_factor: float
    inter_degradation_factor: float
    rail_aligned: bool
    findings: List[NCCLAuditFinding] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "passed": self.passed,
            "intra_node_fabric": self.intra_node_fabric,
            "inter_node_fabric": self.inter_node_fabric,
            "expected_intra_busbw_gb_s": round(self.expected_intra_busbw_gb_s, 2),
            "achieved_intra_busbw_gb_s": round(self.achieved_intra_busbw_gb_s, 2),
            "expected_inter_busbw_gb_s": round(self.expected_inter_busbw_gb_s, 2),
            "achieved_inter_busbw_gb_s": round(self.achieved_inter_busbw_gb_s, 2),
            "intra_degradation_factor": round(self.intra_degradation_factor, 2),
            "inter_degradation_factor": round(self.inter_degradation_factor, 2),
            "rail_aligned": self.rail_aligned,
            "findings": [asdict(f) for f in self.findings],
        }


def validate_topology(
    topo: TopologyMatrix,
    expected_nvlink: bool = True,
    require_rail_pix: bool = True,
) -> List[NCCLAuditFinding]:
    """Check intra-node GPU-to-GPU interconnect uniformity and GPU-to-NIC rail affinity."""
    findings: List[NCCLAuditFinding] = []
    worst_gpu_link = "NV18" if expected_nvlink else "PIX"
    worst_gpu_rank = 0

    for i, g1 in enumerate(topo.gpus):
        for g2 in topo.gpus[i + 1 :]:
            code = topo.gpu_to_gpu[(g1, g2)]
            r = link_rank(code)
            if r > worst_gpu_rank:
                worst_gpu_rank = r
                worst_gpu_link = code

    if expected_nvlink and worst_gpu_rank >= LINK_RANK["PIX"]:
        findings.append(
            NCCLAuditFinding(
                severity="CRITICAL",
                code="NVLINK_DEGRADED",
                message=(
                    f"Expected full NVLink fabric, but worst GPU-to-GPU pair uses {worst_gpu_link}. "
                    "A missing or faulted NVLink lane forces collective traffic down to PCIe or host bridge."
                ),
                impact_factor=7.4 if worst_gpu_link in ("PIX", "PXB") else 22.0,
                remediation="Inspect `nvidia-smi nvlink -s`, drain node, check NVSwitch/FM daemon (nvidia-fabricmanager).",
            )
        )
    elif not expected_nvlink and worst_gpu_rank >= LINK_RANK["SYS"]:
        findings.append(
            NCCLAuditFinding(
                severity="WARNING",
                code="CROSS_NUMA_GPU_GROUP",
                message=(
                    f"GPU group spans CPU sockets across {worst_gpu_link}; intra-node AllReduce "
                    "will bottleneck on UPI/xGMI host interconnect."
                ),
                impact_factor=2.97,
                remediation="Keep TP replicas within a single PCIe switch/NUMA domain, or use NVLink nodes for TP >= 4.",
            )
        )

    # Check GPU-to-NIC rail alignment
    if topo.nics:
        used_pix_nics: Dict[str, List[str]] = {}
        for g in topo.gpus:
            best = topo.best_nic_for_gpu(g)
            if best is None:
                continue
            nic, link = best
            if require_rail_pix and link_rank(link) > LINK_RANK["PIX"]:
                findings.append(
                    NCCLAuditFinding(
                        severity="CRITICAL" if link in ("SYS", "NODE") else "WARNING",
                        code="NIC_RAIL_MISALIGNED",
                        message=(
                            f"{g} closest NIC is {nic} via {link} (expected PIX). "
                            "GPUDirect RDMA must traverse root complex or cross-NUMA bridge."
                        ),
                        impact_factor=2.5 if link in ("SYS", "NODE") else 1.45,
                        remediation="Align each GPU with a co-located NIC under the same PCIe switch and NUMA node.",
                    )
                )
            else:
                used_pix_nics.setdefault(nic, []).append(g)

        for nic, sharing_gpus in used_pix_nics.items():
            if len(sharing_gpus) > 2:
                findings.append(
                    NCCLAuditFinding(
                        severity="WARNING",
                        code="NIC_OVERSUBSCRIBED",
                        message=f"NIC {nic} is shared by {len(sharing_gpus)} GPUs ({', '.join(sharing_gpus)}); rail bandwidth is split.",
                        impact_factor=float(len(sharing_gpus)),
                        remediation="Provision 1:1 GPU-to-NIC rail ratio for high-concurrency inter-node collectives.",
                    )
                )

    return findings


def audit_nccl_config(
    topo: TopologyMatrix,
    env: Mapping[str, str],
    expected_intra_fabric: str = "nvlink4_h100",
    expected_inter_fabric: str = "ib_ndr_400g",
    multi_node: bool = True,
) -> NCCLAuditReport:
    """Audit topology + NCCL environment variables to detect silent PCIe/socket fallbacks."""
    if expected_intra_fabric not in INTERCONNECT_CATALOG:
        raise ValueError(f"Unknown intra-node fabric: {expected_intra_fabric}")
    if expected_inter_fabric not in INTERCONNECT_CATALOG:
        raise ValueError(f"Unknown inter-node fabric: {expected_inter_fabric}")

    intra_spec = INTERCONNECT_CATALOG[expected_intra_fabric]
    inter_spec = INTERCONNECT_CATALOG[expected_inter_fabric]

    expected_nvlink = expected_intra_fabric.startswith("nvlink")
    findings = validate_topology(topo, expected_nvlink=expected_nvlink, require_rail_pix=multi_node)

    achieved_intra = intra_spec.effective_unidir_gb_s
    achieved_inter = inter_spec.effective_unidir_gb_s
    actual_intra_key = expected_intra_fabric
    actual_inter_key = expected_inter_fabric

    # Apply hardware topology penalties first
    for f in findings:
        if f.code == "NVLINK_DEGRADED":
            achieved_intra = min(achieved_intra, INTERCONNECT_CATALOG["pcie5_x16_pix"].effective_unidir_gb_s)
            if f.impact_factor > 10.0:
                achieved_intra = INTERCONNECT_CATALOG["cross_numa_sys"].effective_unidir_gb_s
                actual_intra_key = "cross_numa_sys"
            else:
                actual_intra_key = "pcie5_x16_pix"
        elif f.code == "CROSS_NUMA_GPU_GROUP":
            achieved_intra = min(achieved_intra, INTERCONNECT_CATALOG["cross_numa_sys"].effective_unidir_gb_s)
            actual_intra_key = "cross_numa_sys"
        elif f.code == "NIC_RAIL_MISALIGNED" and multi_node:
            achieved_inter = min(achieved_inter, inter_spec.effective_unidir_gb_s / f.impact_factor)

    # 1. Check NCCL_P2P_DISABLE
    if env.get("NCCL_P2P_DISABLE", "0") == "1":
        fallback_bw = INTERCONNECT_CATALOG["cross_numa_sys"].effective_unidir_gb_s
        factor = achieved_intra / fallback_bw if fallback_bw > 0 else 1.0
        findings.append(
            NCCLAuditFinding(
                severity="CRITICAL",
                code="NCCL_P2P_DISABLED",
                message=(
                    "NCCL_P2P_DISABLE=1 forces all intra-node GPU traffic through host shared memory (SHM) "
                    f"instead of NVLink/PCIe P2P, collapsing effective busbw from {achieved_intra:.1f} GB/s to {fallback_bw:.1f} GB/s."
                ),
                impact_factor=round(factor, 2),
                remediation="Unset NCCL_P2P_DISABLE (or set to 0) and verify ACS is disabled in BIOS for PCIe P2P.",
            )
        )
        achieved_intra = min(achieved_intra, fallback_bw)
        actual_intra_key = "cross_numa_sys"

    # 2. Check multi-node RDMA / socket fallback variables
    if multi_node:
        if env.get("NCCL_IB_DISABLE", "0") == "1":
            tcp_bw = INTERCONNECT_CATALOG["tcp_socket_100g"].effective_unidir_gb_s
            factor = achieved_inter / tcp_bw
            findings.append(
                NCCLAuditFinding(
                    severity="CRITICAL",
                    code="NCCL_IB_DISABLED_SOCKET_FALLBACK",
                    message=(
                        "NCCL_IB_DISABLE=1 disables InfiniBand/RoCE RDMA and forces TCP/IP socket transport, "
                        f"slashing inter-node throughput by {factor:.1f}x ({achieved_inter:.1f} -> {tcp_bw:.1f} GB/s)."
                    ),
                    impact_factor=round(factor, 2),
                    remediation="Set NCCL_IB_DISABLE=0 and ensure RDMA verbs + mlx5 drivers are mounted into the container.",
                )
            )
            achieved_inter = min(achieved_inter, tcp_bw)
            actual_inter_key = "tcp_socket_100g"

        gdr_level = env.get("NCCL_NET_GDR_LEVEL", "PIX").strip().upper()
        if gdr_level == "LOC" or env.get("NCCL_NET_GDR_READ", "1") == "0":
            # Disabling GPUDirect RDMA forces GPU -> Host RAM -> NIC bounce
            host_bounce_bw = min(achieved_inter, INTERCONNECT_CATALOG["cross_numa_sys"].effective_unidir_gb_s)
            factor = achieved_inter / host_bounce_bw if host_bounce_bw < achieved_inter else 1.0
            findings.append(
                NCCLAuditFinding(
                    severity="CRITICAL",
                    code="GPUDIRECT_RDMA_DISABLED",
                    message=(
                        f"NCCL_NET_GDR_LEVEL={gdr_level} disables GPUDirect RDMA; every inter-node transfer "
                        f"stages through host DRAM, capping throughput at ~{host_bounce_bw:.1f} GB/s."
                    ),
                    impact_factor=round(max(factor, 2.2), 2),
                    remediation="Set NCCL_NET_GDR_LEVEL=PIX (or PHB if under same root complex) and load nvidia-peermem / DMA-BUF.",
                )
            )
            achieved_inter = min(achieved_inter, host_bounce_bw)

        # Check NCCL_IB_HCA against available NICs
        hca_cfg = env.get("NCCL_IB_HCA", "").strip()
        if hca_cfg:
            if hca_cfg.startswith("^"):
                excluded = {x.strip().split(":")[0] for x in hca_cfg[1:].split(",") if x.strip()}
                active_nics = [n for n in topo.nics if n not in excluded]
            else:
                requested = [x.strip().split(":")[0] for x in hca_cfg.split(",") if x.strip()]
                active_nics = [n for n in requested if n in topo.nics]
                missing = [n for n in requested if n not in topo.nics]
                if missing:
                    findings.append(
                        NCCLAuditFinding(
                            severity="CRITICAL",
                            code="NCCL_IB_HCA_NOT_FOUND",
                            message=f"NCCL_IB_HCA references non-existent device(s) {missing}; NCCL will silently fall back to TCP sockets.",
                            impact_factor=round(achieved_inter / INTERCONNECT_CATALOG["tcp_socket_100g"].effective_unidir_gb_s, 2),
                            remediation="Match NCCL_IB_HCA exactly to `ibstat -l` / `nvidia-smi topo -m` active RDMA interfaces.",
                        )
                    )
                    achieved_inter = min(achieved_inter, INTERCONNECT_CATALOG["tcp_socket_100g"].effective_unidir_gb_s)
                    actual_inter_key = "tcp_socket_100g"
            if topo.nics and len(active_nics) == 1 and len(topo.gpus) >= 4:
                # Single HCA pinned across all GPUs causes cross-NUMA + 4x contention
                findings.append(
                    NCCLAuditFinding(
                        severity="CRITICAL",
                        code="SINGLE_HCA_BOTTLENECK",
                        message=(
                            f"NCCL_IB_HCA restricts {len(topo.gpus)} GPUs to a single NIC ({active_nics[0]}), "
                            "destroying rail optimisation and forcing cross-NUMA DMA."
                        ),
                        impact_factor=float(len(topo.gpus)),
                        remediation="List all rail-aligned HCAs in NCCL_IB_HCA (e.g., mlx5_0,mlx5_1,mlx5_2,mlx5_3).",
                    )
                )
                achieved_inter = min(achieved_inter, achieved_inter / len(topo.gpus))

        if env.get("NCCL_ALGO", "").strip().upper() == "RING" and expected_nvlink:
            findings.append(
                NCCLAuditFinding(
                    severity="INFO",
                    code="NCCL_ALGO_FORCED_RING",
                    message=(
                        "NCCL_ALGO=Ring disables automatic Tree selection for latency-sensitive small decode payloads "
                        "and NVLS in-switch SHARP reductions on Hopper/Blackwell NVSwitch."
                    ),
                    impact_factor=1.35,
                    remediation="Leave NCCL_ALGO unset in production so NCCL's cost model chooses Tree/Ring/NVLS per message size.",
                )
            )

    intra_deg = intra_spec.effective_unidir_gb_s / achieved_intra if achieved_intra > 0 else float("inf")
    inter_deg = inter_spec.effective_unidir_gb_s / achieved_inter if achieved_inter > 0 else float("inf")
    rail_aligned = not any(f.code in ("NIC_RAIL_MISALIGNED", "SINGLE_HCA_BOTTLENECK", "NIC_OVERSUBSCRIBED") for f in findings)
    passed = not any(f.severity == "CRITICAL" for f in findings)

    return NCCLAuditReport(
        passed=passed,
        intra_node_fabric=actual_intra_key,
        inter_node_fabric=actual_inter_key,
        expected_intra_busbw_gb_s=intra_spec.effective_unidir_gb_s,
        achieved_intra_busbw_gb_s=achieved_intra,
        expected_inter_busbw_gb_s=inter_spec.effective_unidir_gb_s,
        achieved_inter_busbw_gb_s=achieved_inter,
        intra_degradation_factor=intra_deg,
        inter_degradation_factor=inter_deg,
        rail_aligned=rail_aligned,
        findings=findings,
    )


def aldermoor_h100_topo_text() -> str:
    """Synthetic `nvidia-smi topo -m` fixture for Aldermoor's healthy air-gapped 8x H100 SXM node."""
    return """\
        GPU0    GPU1    GPU2    GPU3    GPU4    GPU5    GPU6    GPU7    CPU Affinity    NUMA Affinity
GPU0     X      NV18    NV18    NV18    NV18    NV18    NV18    NV18    0-47            0
GPU1    NV18     X      NV18    NV18    NV18    NV18    NV18    NV18    0-47            0
GPU2    NV18    NV18     X      NV18    NV18    NV18    NV18    NV18    0-47            0
GPU3    NV18    NV18    NV18     X      NV18    NV18    NV18    NV18    0-47            0
GPU4    NV18    NV18    NV18    NV18     X      NV18    NV18    NV18    48-95           1
GPU5    NV18    NV18    NV18    NV18    NV18     X      NV18    NV18    48-95           1
GPU6    NV18    NV18    NV18    NV18    NV18    NV18     X      NV18    48-95           1
GPU7    NV18    NV18    NV18    NV18    NV18    NV18    NV18     X      48-95           1
Legend:
  X    = Self
  NV#  = Connection traversing a bonded set of # NVLinks
"""


def aldermoor_degraded_topo_text() -> str:
    """Synthetic fixture: Aldermoor 8x H100 node with Fabric Manager fault dropping NVLink to SYS/PHB."""
    return """\
        GPU0    GPU1    GPU2    GPU3    GPU4    GPU5    GPU6    GPU7    CPU Affinity    NUMA Affinity
GPU0     X      PIX     PHB     PHB     SYS     SYS     SYS     SYS     0-47            0
GPU1    PIX      X      PHB     PHB     SYS     SYS     SYS     SYS     0-47            0
GPU2    PHB     PHB      X      PIX     SYS     SYS     SYS     SYS     0-47            0
GPU3    PHB     PHB     PIX      X      SYS     SYS     SYS     SYS     0-47            0
GPU4    SYS     SYS     SYS     SYS      X      PIX     PHB     PHB     48-95           1
GPU5    SYS     SYS     SYS     SYS     PIX      X      PHB     PHB     48-95           1
GPU6    SYS     SYS     SYS     SYS     PHB     PHB      X      PIX     48-95           1
GPU7    SYS     SYS     SYS     SYS     PHB     PHB     PIX      X      48-95           1
Legend:
  X    = Self
  PIX  = Connection traversing at most a single PCIe bridge
  PHB  = Connection traversing PCIe as well as a PCIe Host Bridge
  SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes
"""


def saffron_rail_aligned_topo_text() -> str:
    """Synthetic fixture: Saffron Ledger 4-GPU node (1 of 2 nodes) with rail-optimised 1:1 PIX NICs."""
    return """\
        GPU0    GPU1    GPU2    GPU3    mlx5_0  mlx5_1  mlx5_2  mlx5_3  CPU Affinity    NUMA Affinity
GPU0     X      NV18    NV18    NV18    PIX     PXB     SYS     SYS     0-31            0
GPU1    NV18     X      NV18    NV18    PXB     PIX     SYS     SYS     0-31            0
GPU2    NV18    NV18     X      NV18    SYS     SYS     PIX     PXB     32-63           1
GPU3    NV18    NV18    NV18     X      SYS     SYS     PXB     PIX     32-63           1
Legend:
  X    = Self
  PIX  = Connection traversing at most a single PCIe bridge
  PXB  = Connection traversing multiple PCIe bridges
  SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes
  NV#  = Connection traversing a bonded set of # NVLinks
"""


def saffron_misaligned_topo_text() -> str:
    """Synthetic fixture: Miswired 4-GPU node where all NICs sit on NUMA 0 (GPU2/GPU3 cross SYS)."""
    return """\
        GPU0    GPU1    GPU2    GPU3    mlx5_0  mlx5_1  CPU Affinity    NUMA Affinity
GPU0     X      PIX     SYS     SYS     PIX     PXB     0-31            0
GPU1    PIX      X      SYS     SYS     PXB     PIX     0-31            0
GPU2    SYS     SYS      X      PIX     SYS     SYS     32-63           1
GPU3    SYS     SYS     PIX      X      SYS     SYS     32-63           1
Legend:
  X    = Self
  PIX  = Connection traversing at most a single PCIe bridge
  PXB  = Connection traversing multiple PCIe bridges
  SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes
"""
