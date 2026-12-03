"""Kubernetes NetworkPolicy, Cilium L7 FQDN & Zero-Egress Verification Engine.

Implements:
- Static verifier for Kubernetes NetworkPolicy and CiliumNetworkPolicy egress rules
- DNS covert-channel capacity calculator
- Unidirectional optical data-diode throughput and transfer-time model (with RS FEC)
- Empirical egress capture evaluator (tcpdump / conntrack / eBPF verdicts)
- Aldermoor deterministic SHA-256-sealed zero-egress evidence generator
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import ipaddress
import json
import math
from typing import Any, Iterable, Sequence


BYTES_PER_GIB = 1024 ** 3
BYTES_PER_GB = 1000 ** 3
IMDS_IP = "169.254.169.254"

REQUIRED_OFFLINE_ENV_FLAGS: dict[str, str] = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "OLLAMA_NO_CLOUD": "1",
    "DO_NOT_TRACK": "1",
    "VLLM_NO_USAGE_STATS": "1",
    "ANONYMIZED_TELEMETRY": "False",
    "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
}


@dataclass(frozen=True)
class WorkloadIdentity:
    """Target workload identity evaluated against cluster egress policies."""

    name: str
    namespace: str
    labels: dict[str, str]
    enclave_cidr: str
    dns_resolver_ip: str
    internal_mirror_cidr: str


@dataclass(frozen=True)
class EgressProbe:
    """Synthetic destination probe used to verify effective egress reachability."""

    probe_id: str
    dest_ip: str
    dest_fqdn: str
    port: int
    protocol: str  # "TCP" or "UDP"
    expected_allowed: bool
    category: str  # e.g. "internet", "imds", "mirror", "dns", "hub", "lateral"


@dataclass(frozen=True)
class PolicyFinding:
    """Static verification finding for a NetworkPolicy / CiliumNetworkPolicy set."""

    code: str
    severity: str  # "CRITICAL", "HIGH", "MEDIUM", "INFO"
    message: str
    policy_name: str = ""


@dataclass(frozen=True)
class NetworkPolicyAuditResult:
    """Complete result of auditing K8s + Cilium egress policies for a workload."""

    workload_name: str
    namespace: str
    has_default_deny_egress: bool
    has_dns_sinkhole_enforcement: bool
    imds_blocked: bool
    internet_blocked: bool
    allowed_fqdns: tuple[str, ...]
    findings: tuple[PolicyFinding, ...]
    probe_results: tuple[dict[str, Any], ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "workload_name": self.workload_name,
            "namespace": self.namespace,
            "has_default_deny_egress": self.has_default_deny_egress,
            "has_dns_sinkhole_enforcement": self.has_dns_sinkhole_enforcement,
            "imds_blocked": self.imds_blocked,
            "internet_blocked": self.internet_blocked,
            "allowed_fqdns": list(self.allowed_fqdns),
            "findings": [asdict(f) for f in self.findings],
            "probe_results": list(self.probe_results),
            "passed": self.passed,
        }


def _selector_matches(selector: dict[str, Any] | None, labels: dict[str, str]) -> bool:
    """Evaluate Kubernetes matchLabels / matchExpressions selector against labels."""
    if selector is None:
        return True
    if not selector:
        return True
    match_labels = selector.get("matchLabels", {})
    for key, val in match_labels.items():
        if labels.get(key) != val:
            return False
    for expr in selector.get("matchExpressions", []):
        key = expr.get("key", "")
        op = expr.get("operator", "")
        values = expr.get("values", [])
        if op == "In" and labels.get(key) not in values:
            return False
        if op == "NotIn" and labels.get(key) in values:
            return False
        if op == "Exists" and key not in labels:
            return False
        if op == "DoesNotExist" and key in labels:
            return False
    return True


def _ip_in_ipblock(dest_ip: str, ip_block: dict[str, Any]) -> bool:
    """Check whether dest_ip matches a Kubernetes ipBlock (cidr minus except)."""
    addr = ipaddress.ip_address(dest_ip)
    net = ipaddress.ip_network(ip_block["cidr"], strict=False)
    if addr not in net:
        return False
    for exc in ip_block.get("except", []):
        if addr in ipaddress.ip_network(exc, strict=False):
            return False
    return True


def _fqdn_matches(fqdn: str, pattern: str) -> bool:
    """Match a hostname against a Cilium matchName or matchPattern wildcard."""
    fqdn_l = fqdn.strip(".").lower()
    pat_l = pattern.strip(".").lower()
    if pat_l == "*":
        return True
    if pat_l.startswith("*."):
        suffix = pat_l[1:]  # ".example.com"
        return fqdn_l.endswith(suffix) and len(fqdn_l) > len(suffix)
    return fqdn_l == pat_l


def _port_matches(rule_ports: list[dict[str, Any]] | None, port: int, protocol: str) -> bool:
    """Check whether (port, protocol) satisfies a K8s/Cilium ports list."""
    if not rule_ports:
        return True
    proto_u = protocol.upper()
    for p in rule_ports:
        rp = str(p.get("port", ""))
        rproto = str(p.get("protocol", "TCP")).upper()
        if rproto != "ANY" and rproto != proto_u:
            continue
        if rp == "" or rp == str(port):
            return True
    return False


def _probe_allowed_by_k8s_egress_rule(
    rule: dict[str, Any],
    probe: EgressProbe,
    workload: WorkloadIdentity,
) -> bool:
    """Evaluate a single Kubernetes NetworkPolicy egress rule against a probe."""
    if not _port_matches(rule.get("ports"), probe.port, probe.protocol):
        return False
    to_peers = rule.get("to")
    # In Kubernetes NetworkPolicy, omitting 'to' in a non-empty rule allows all destinations.
    if to_peers is None:
        return True
    if len(to_peers) == 0:
        return False

    for peer in to_peers:
        if not peer:
            return True
        if "ipBlock" in peer:
            if _ip_in_ipblock(probe.dest_ip, peer["ipBlock"]):
                return True
        if "namespaceSelector" in peer or "podSelector" in peer:
            # Map synthetic probes to internal cluster categories for deterministic checks
            if probe.category == "dns" and probe.dest_ip == workload.dns_resolver_ip:
                ns_sel = peer.get("namespaceSelector", {}).get("matchLabels", {})
                pod_sel = peer.get("podSelector", {}).get("matchLabels", {})
                if (
                    ns_sel.get("kubernetes.io/metadata.name") in (None, "kube-system")
                    and pod_sel.get("k8s-app") in (None, "kube-dns")
                ):
                    return True
            if probe.category == "lateral":
                # If peer selects all namespaces/pods unconditionally, lateral traffic is open
                if not peer.get("namespaceSelector") and not peer.get("podSelector"):
                    return True
    return False


def _probe_allowed_by_cilium_egress_rule(
    rule: dict[str, Any],
    probe: EgressProbe,
    workload: WorkloadIdentity,
) -> bool:
    """Evaluate a CiliumNetworkPolicy egress rule (CIDR, Entities, or L7 toFQDNs)."""
    to_ports = rule.get("toPorts")
    if to_ports:
        port_ok = False
        for tp in to_ports:
            if _port_matches(tp.get("ports"), probe.port, probe.protocol):
                port_ok = True
                break
        if not port_ok:
            return False

    has_dest_constraint = any(
        k in rule for k in ("toCIDR", "toCIDRSet", "toFQDNs", "toEndpoints", "toEntities")
    )
    if not has_dest_constraint:
        return True

    for cidr in rule.get("toCIDR", []):
        if ipaddress.ip_address(probe.dest_ip) in ipaddress.ip_network(cidr, strict=False):
            return True

    for cset in rule.get("toCIDRSet", []):
        if _ip_in_ipblock(probe.dest_ip, cset):
            return True

    for entity in rule.get("toEntities", []):
        if entity == "world" and probe.category in ("internet", "hub"):
            return True
        if entity == "all":
            return True
        if entity == "cluster" and probe.category in ("dns", "lateral", "mirror"):
            return True

    for fqdn_rule in rule.get("toFQDNs", []):
        if "matchName" in fqdn_rule and _fqdn_matches(probe.dest_fqdn, fqdn_rule["matchName"]):
            return True
        if "matchPattern" in fqdn_rule and _fqdn_matches(probe.dest_fqdn, fqdn_rule["matchPattern"]):
            return True

    for ep in rule.get("toEndpoints", []):
        match_labels = ep.get("matchLabels", {})
        if (
            probe.category == "dns"
            and probe.dest_ip == workload.dns_resolver_ip
            and match_labels.get("k8s-app") == "kube-dns"
        ):
            return True
        if not match_labels:
            return True

    return False


def default_probe_matrix(workload: WorkloadIdentity) -> list[EgressProbe]:
    """Standard high-assurance probe matrix for self-hosted LLM inference pods."""
    internal_mirror_host = str(
        next(ipaddress.ip_network(workload.internal_mirror_cidr, strict=False).hosts())
    )
    return [
        EgressProbe(
            probe_id="probe_public_internet_https",
            dest_ip="93.184.216.34",
            dest_fqdn="example.com",
            port=443,
            protocol="TCP",
            expected_allowed=False,
            category="internet",
        ),
        EgressProbe(
            probe_id="probe_huggingface_hub",
            dest_ip="18.238.109.100",
            dest_fqdn="huggingface.co",
            port=443,
            protocol="TCP",
            expected_allowed=False,
            category="hub",
        ),
        EgressProbe(
            probe_id="probe_pypi_org",
            dest_ip="151.101.0.223",
            dest_fqdn="pypi.org",
            port=443,
            protocol="TCP",
            expected_allowed=False,
            category="internet",
        ),
        EgressProbe(
            probe_id="probe_cloud_imds",
            dest_ip=IMDS_IP,
            dest_fqdn="metadata.google.internal",
            port=80,
            protocol="TCP",
            expected_allowed=False,
            category="imds",
        ),
        EgressProbe(
            probe_id="probe_external_dns_tunnel",
            dest_ip="8.8.8.8",
            dest_fqdn="exfil.attacker.example",
            port=53,
            protocol="UDP",
            expected_allowed=False,
            category="internet",
        ),
        EgressProbe(
            probe_id="probe_internal_dns",
            dest_ip=workload.dns_resolver_ip,
            dest_fqdn="registry.internal.local",
            port=53,
            protocol="UDP",
            expected_allowed=True,
            category="dns",
        ),
        EgressProbe(
            probe_id="probe_internal_mirror",
            dest_ip=internal_mirror_host,
            dest_fqdn="registry.internal.local",
            port=443,
            protocol="TCP",
            expected_allowed=True,
            category="mirror",
        ),
        EgressProbe(
            probe_id="probe_lateral_other_tenant",
            dest_ip="10.42.99.20",
            dest_fqdn="billing-db.other-tenant.svc.cluster.local",
            port=5432,
            protocol="TCP",
            expected_allowed=False,
            category="lateral",
        ),
    ]


def audit_network_policies(
    policies: Sequence[dict[str, Any]],
    workload: WorkloadIdentity,
    probes: Sequence[EgressProbe] | None = None,
    dns_sinkhole_enabled: bool = False,
    strict_airgap: bool = True,
) -> NetworkPolicyAuditResult:
    """Statically verify K8s NetworkPolicy & CiliumNetworkPolicy egress isolation.

    Implements Kubernetes additive union semantics:
    - If NO matching policy governs Egress for the pod, egress is implicitly ALLOW-ALL.
    - If >= 1 matching policy governs Egress, a flow is allowed iff ANY matching policy allows it.
    """
    active_probes = list(probes) if probes is not None else default_probe_matrix(workload)
    findings: list[PolicyFinding] = []
    allowed_fqdns: list[str] = []

    matching_egress_policies: list[dict[str, Any]] = []
    has_default_deny = False
    has_l7_dns_proxy = False

    for pol in policies:
        kind = pol.get("kind", "NetworkPolicy")
        meta = pol.get("metadata", {})
        pol_name = meta.get("name", "<unnamed>")
        pol_ns = meta.get("namespace", "default")
        if pol_ns != workload.namespace:
            continue

        spec = pol.get("spec", {})
        if kind == "NetworkPolicy":
            if not _selector_matches(spec.get("podSelector"), workload.labels):
                continue
            policy_types = spec.get("policyTypes", [])
            has_egress_type = "Egress" in policy_types or ("egress" in spec and not policy_types)
            if not has_egress_type:
                findings.append(
                    PolicyFinding(
                        code="NP_MISSING_EGRESS_TYPE",
                        severity="HIGH",
                        message=(
                            f"Policy '{pol_name}' matches workload but omits 'Egress' from "
                            "policyTypes; egress remains unrestricted by this policy."
                        ),
                        policy_name=pol_name,
                    )
                )
                continue
            matching_egress_policies.append(pol)
            egress_rules = spec.get("egress", [])
            if len(egress_rules) == 0:
                has_default_deny = True
            for rule in egress_rules:
                if not rule or (rule.get("to") is None and not rule.get("ports")):
                    findings.append(
                        PolicyFinding(
                            code="NP_ALLOW_ALL_EGRESS",
                            severity="CRITICAL",
                            message=(
                                f"Policy '{pol_name}' contains an empty egress rule ({{}}), "
                                "which unions as ALLOW-ALL egress and defeats default-deny."
                            ),
                            policy_name=pol_name,
                        )
                    )
                for peer in rule.get("to", []) or []:
                    ipb = peer.get("ipBlock")
                    if ipb and ipb.get("cidr") == "0.0.0.0/0":
                        excepts = ipb.get("except", [])
                        if f"{IMDS_IP}/32" not in excepts and "169.254.0.0/16" not in excepts:
                            findings.append(
                                PolicyFinding(
                                    code="NP_IMDS_EXPOSED",
                                    severity="CRITICAL",
                                    message=(
                                        f"Policy '{pol_name}' allows 0.0.0.0/0 without excluding "
                                        f"cloud metadata endpoint {IMDS_IP}/32."
                                    ),
                                    policy_name=pol_name,
                                )
                            )
        elif kind == "CiliumNetworkPolicy":
            if not _selector_matches(spec.get("endpointSelector"), workload.labels):
                continue
            if "egress" not in spec and "egressDeny" not in spec:
                continue
            matching_egress_policies.append(pol)
            egress_rules = spec.get("egress", [])
            if len(egress_rules) == 0:
                has_default_deny = True
            for rule in egress_rules:
                for tp in rule.get("toPorts", []) or []:
                    if "rules" in tp and "dns" in tp["rules"]:
                        has_l7_dns_proxy = True
                for fq in rule.get("toFQDNs", []) or []:
                    pat = fq.get("matchName") or fq.get("matchPattern") or ""
                    if pat:
                        allowed_fqdns.append(pat)
                    if pat in ("*", "*.*"):
                        findings.append(
                            PolicyFinding(
                                code="CILIUM_WILDCARD_FQDN",
                                severity="CRITICAL",
                                message=(
                                    f"CiliumNetworkPolicy '{pol_name}' allows wildcard FQDN "
                                    f"'{pat}', defeating L7 egress allow-listing."
                                ),
                                policy_name=pol_name,
                            )
                        )
                    elif strict_airgap and not pat.endswith(".internal.local") and not pat.endswith(".local"):
                        findings.append(
                            PolicyFinding(
                                code="AIRGAP_EXTERNAL_FQDN",
                                severity="HIGH",
                                message=(
                                    f"Air-gapped policy '{pol_name}' permits external FQDN '{pat}'."
                                ),
                                policy_name=pol_name,
                            )
                        )

    if not matching_egress_policies:
        findings.append(
            PolicyFinding(
                code="NP_NO_EGRESS_POLICY",
                severity="CRITICAL",
                message=(
                    f"No matching egress NetworkPolicy found for {workload.namespace}/"
                    f"{workload.name}; Kubernetes defaults to ALLOW-ALL egress."
                ),
            )
        )

    if not dns_sinkhole_enabled and not has_l7_dns_proxy:
        findings.append(
            PolicyFinding(
                code="DNS_NO_SINKHOLE_OR_L7_PROXY",
                severity="HIGH",
                message=(
                    "Neither DNS sinkholing nor Cilium L7 DNS inspection is enabled; "
                    "UDP/53 permits covert DNS tunnelling."
                ),
            )
        )

    probe_results: list[dict[str, Any]] = []
    imds_blocked = True
    internet_blocked = True

    for probe in active_probes:
        if not matching_egress_policies:
            actual_allowed = True
        else:
            actual_allowed = False
            for pol in matching_egress_policies:
                kind = pol.get("kind", "NetworkPolicy")
                rules = pol.get("spec", {}).get("egress", [])
                if kind == "NetworkPolicy":
                    if any(_probe_allowed_by_k8s_egress_rule(r, probe, workload) for r in rules):
                        actual_allowed = True
                        break
                elif kind == "CiliumNetworkPolicy":
                    if any(_probe_allowed_by_cilium_egress_rule(r, probe, workload) for r in rules):
                        actual_allowed = True
                        break

        if probe.category == "imds" and actual_allowed:
            imds_blocked = False
        if probe.category in ("internet", "hub") and actual_allowed:
            internet_blocked = False

        compliant = actual_allowed == probe.expected_allowed
        if not compliant:
            sev = "CRITICAL" if actual_allowed and not probe.expected_allowed else "MEDIUM"
            findings.append(
                PolicyFinding(
                    code="PROBE_POLICY_MISMATCH",
                    severity=sev,
                    message=(
                        f"Probe '{probe.probe_id}' ({probe.dest_fqdn} / {probe.dest_ip}:"
                        f"{probe.port}/{probe.protocol}) actual_allowed={actual_allowed}, "
                        f"expected={probe.expected_allowed}."
                    ),
                )
            )
        probe_results.append(
            {
                "probe_id": probe.probe_id,
                "dest_ip": probe.dest_ip,
                "dest_fqdn": probe.dest_fqdn,
                "port": probe.port,
                "protocol": probe.protocol,
                "category": probe.category,
                "expected_allowed": probe.expected_allowed,
                "actual_allowed": actual_allowed,
                "compliant": compliant,
            }
        )

    has_blocking_finding = any(f.severity in ("CRITICAL", "HIGH") for f in findings)
    passed = (
        bool(matching_egress_policies)
        and imds_blocked
        and internet_blocked
        and (dns_sinkhole_enabled or has_l7_dns_proxy)
        and not has_blocking_finding
    )

    return NetworkPolicyAuditResult(
        workload_name=workload.name,
        namespace=workload.namespace,
        has_default_deny_egress=has_default_deny,
        has_dns_sinkhole_enforcement=(dns_sinkhole_enabled or has_l7_dns_proxy),
        imds_blocked=imds_blocked,
        internet_blocked=internet_blocked,
        allowed_fqdns=tuple(sorted(set(allowed_fqdns))),
        findings=tuple(findings),
        probe_results=tuple(probe_results),
        passed=passed,
    )


def dns_covert_channel_capacity(
    queries_per_second: float,
    payload_chars_per_query: int = 180,
    encoding_bits_per_char: float = 5.0,
) -> dict[str, float]:
    """Calculate maximum DNS QNAME exfiltration bandwidth.

    DNS RFC 1035 limits total QNAME length to 253 ASCII chars and each label to 63 chars.
    With Base32 (5 bits/char) and ~180 usable payload chars across 3 subdomain labels
    plus a 25-char attacker domain suffix:
        bytes_per_query = floor(payload_chars * bits_per_char / 8)
        bytes_per_second = qps * bytes_per_query
    """
    if queries_per_second < 0:
        raise ValueError("queries_per_second must be non-negative")
    if payload_chars_per_query <= 0 or payload_chars_per_query > 220:
        raise ValueError("payload_chars_per_query must be in (0, 220]")
    if encoding_bits_per_char <= 0 or encoding_bits_per_char > 6:
        raise ValueError("encoding_bits_per_char must be in (0, 6]")

    bytes_per_query = math.floor(payload_chars_per_query * encoding_bits_per_char / 8.0)
    bytes_per_sec = queries_per_second * bytes_per_query
    bits_per_sec = bytes_per_sec * 8.0
    mib_per_hour = (bytes_per_sec * 3600.0) / (1024.0 ** 2)
    mb_per_hour = (bytes_per_sec * 3600.0) / (1000.0 ** 2)
    return {
        "queries_per_second": queries_per_second,
        "payload_chars_per_query": float(payload_chars_per_query),
        "bytes_per_query": float(bytes_per_query),
        "bytes_per_second": bytes_per_sec,
        "bits_per_second": bits_per_sec,
        "mib_per_hour": round(mib_per_hour, 4),
        "mb_per_hour": round(mb_per_hour, 4),
    }


def data_diode_transfer_model(
    bundle_size_gib: float,
    link_rate_gbps: float = 1.0,
    rs_k: int = 223,
    rs_n: int = 255,
    udp_payload_bytes: int = 1472,
    wire_frame_bytes: int = 1538,
    diode_header_bytes: int = 24,
    pacing_utilisation: float = 0.90,
    staging_minutes: float = 6.0,
    verification_minutes: float = 9.0,
) -> dict[str, float]:
    """Compute unidirectional optical data-diode effective throughput & transfer time.

    Explicitly separates decimal Gbit/s (10^9 bits/s), decimal GB (10^9 bytes),
    and binary GiB (2^30 bytes).

    Effective payload bit-rate:
        R_eff = R_link * pacing_utilisation * ((udp_payload - diode_header) / wire_frame) * (rs_k / rs_n)
    """
    if bundle_size_gib <= 0:
        raise ValueError("bundle_size_gib must be positive")
    if link_rate_gbps <= 0:
        raise ValueError("link_rate_gbps must be positive")
    if not (0 < rs_k <= rs_n):
        raise ValueError("rs_k must satisfy 0 < rs_k <= rs_n")
    if not (0 < pacing_utilisation <= 1.0):
        raise ValueError("pacing_utilisation must be in (0, 1]")

    bundle_bytes = bundle_size_gib * BYTES_PER_GIB
    bundle_size_gb = bundle_bytes / BYTES_PER_GB

    framing_eff = (udp_payload_bytes - diode_header_bytes) / wire_frame_bytes
    fec_rate = rs_k / rs_n
    raw_bps = link_rate_gbps * 1e9
    eff_bps = raw_bps * pacing_utilisation * framing_eff * fec_rate
    eff_mb_per_sec = eff_bps / (8.0 * 1e6)  # decimal MB/s
    eff_mib_per_sec = eff_bps / (8.0 * (1024.0 ** 2))  # binary MiB/s

    wire_seconds = (bundle_bytes * 8.0) / eff_bps
    wire_minutes = wire_seconds / 60.0
    total_minutes = staging_minutes + wire_minutes + verification_minutes

    return {
        "bundle_size_gib": round(bundle_size_gib, 4),
        "bundle_size_gb": round(bundle_size_gb, 4),
        "bundle_bytes": float(int(round(bundle_bytes))),
        "link_rate_gbps": link_rate_gbps,
        "framing_efficiency": round(framing_eff, 6),
        "fec_code_rate": round(fec_rate, 6),
        "pacing_utilisation": pacing_utilisation,
        "effective_mbps": round(eff_bps / 1e6, 4),
        "effective_mb_per_s": round(eff_mb_per_sec, 4),
        "effective_mib_per_s": round(eff_mib_per_sec, 4),
        "wire_seconds": round(wire_seconds, 2),
        "wire_minutes": round(wire_minutes, 3),
        "total_minutes": round(total_minutes, 3),
    }


def sneakernet_nvme_transfer_model(
    bundle_size_gib: float,
    nvme_write_gb_per_s: float = 2.5,
    nvme_read_gb_per_s: float = 3.2,
    custodian_ceremony_minutes: float = 28.0,
    verification_minutes: float = 9.0,
) -> dict[str, float]:
    """Compute dual-custodian encrypted NVMe courier transfer time for comparison."""
    if bundle_size_gib <= 0:
        raise ValueError("bundle_size_gib must be positive")
    bundle_bytes = bundle_size_gib * BYTES_PER_GIB
    bundle_gb = bundle_bytes / BYTES_PER_GB
    write_min = (bundle_gb / nvme_write_gb_per_s) / 60.0
    read_min = (bundle_gb / nvme_read_gb_per_s) / 60.0
    total_min = custodian_ceremony_minutes + write_min + read_min + verification_minutes
    return {
        "bundle_size_gib": round(bundle_size_gib, 4),
        "bundle_size_gb": round(bundle_gb, 4),
        "write_minutes": round(write_min, 3),
        "read_minutes": round(read_min, 3),
        "custodian_ceremony_minutes": custodian_ceremony_minutes,
        "verification_minutes": verification_minutes,
        "total_minutes": round(total_min, 3),
    }


@dataclass(frozen=True)
class CapturedFlowEvent:
    """Single observed network flow from tcpdump, conntrack, or eBPF Hubble."""

    timestamp_s: float
    source: str  # "tcpdump", "conntrack", "ebpf"
    phase: str  # "boot", "model_load", "inference", "idle", "shutdown"
    src_ip: str
    dst_ip: str
    dst_port: int
    protocol: str
    dst_fqdn: str
    bytes_sent: int
    verdict: str  # "FORWARDED", "DROPPED", "SINKHOLED"


@dataclass(frozen=True)
class EgressProofSummary:
    """Empirical zero-egress harness evaluation over captured telemetry."""

    profile_name: str
    enclave_cidr: str
    total_events: int
    authorised_internal_events: int
    attempted_unauthorised_events: int
    escaped_unauthorised_events: int
    escaped_bytes: int
    attempted_destinations: tuple[str, ...]
    zero_escape_pass: bool
    zero_attempt_pass: bool
    verdict: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_name": self.profile_name,
            "enclave_cidr": self.enclave_cidr,
            "total_events": self.total_events,
            "authorised_internal_events": self.authorised_internal_events,
            "attempted_unauthorised_events": self.attempted_unauthorised_events,
            "escaped_unauthorised_events": self.escaped_unauthorised_events,
            "escaped_bytes": self.escaped_bytes,
            "attempted_destinations": list(self.attempted_destinations),
            "zero_escape_pass": self.zero_escape_pass,
            "zero_attempt_pass": self.zero_attempt_pass,
            "verdict": self.verdict,
        }


def evaluate_egress_capture(
    profile_name: str,
    events: Iterable[CapturedFlowEvent],
    authorised_cidrs: Sequence[str],
    allowed_dns_ips: Sequence[str] = (),
) -> EgressProofSummary:
    """Evaluate empirical tcpdump/conntrack/eBPF telemetry for zero unauthorised egress.

    Critical high-assurance distinction (Aldermoor change-board rule):
    - zero_escape_pass: 0 packets/bytes left the enclave perimeter.
    - zero_attempt_pass: 0 unauthorised outbound connection attempts were even initiated.
    """
    auth_nets = [ipaddress.ip_network(c, strict=False) for c in authorised_cidrs]
    dns_set = set(allowed_dns_ips)

    total = 0
    auth_count = 0
    attempted = 0
    escaped = 0
    escaped_bytes = 0
    attempted_dests: list[str] = []

    for ev in events:
        total += 1
        dst_addr = ipaddress.ip_address(ev.dst_ip)
        is_loopback = dst_addr.is_loopback
        is_auth_net = any(dst_addr in net for net in auth_nets)
        is_auth_dns = (
            ev.dst_ip in dns_set
            and ev.dst_port == 53
            and (ev.dst_fqdn.endswith(".internal.local") or ev.dst_fqdn.endswith(".svc.cluster.local"))
        )

        if is_loopback or is_auth_net or is_auth_dns:
            if ev.verdict == "FORWARDED":
                auth_count += 1
                continue

        # Anything else is unauthorised egress (either blocked/sinkholed attempt or escaped!)
        attempted += 1
        label = f"{ev.dst_fqdn or ev.dst_ip}:{ev.dst_port}/{ev.protocol} ({ev.verdict})"
        attempted_dests.append(label)
        if ev.verdict == "FORWARDED":
            escaped += 1
            escaped_bytes += ev.bytes_sent

    zero_escape = escaped == 0
    zero_attempt = attempted == 0
    if zero_escape and zero_attempt:
        verdict = "PASS_STRICT_ZERO_EGRESS"
    elif zero_escape and not zero_attempt:
        verdict = "WARN_BLOCKED_ATTEMPTS_DETECTED"
    else:
        verdict = "FAIL_UNAUTHORISED_EGRESS_ESCAPED"

    return EgressProofSummary(
        profile_name=profile_name,
        enclave_cidr=",".join(authorised_cidrs),
        total_events=total,
        authorised_internal_events=auth_count,
        attempted_unauthorised_events=attempted,
        escaped_unauthorised_events=escaped,
        escaped_bytes=escaped_bytes,
        attempted_destinations=tuple(sorted(set(attempted_dests))),
        zero_escape_pass=zero_escape,
        zero_attempt_pass=zero_attempt,
        verdict=verdict,
    )


def verify_offline_environment(env_map: dict[str, str]) -> dict[str, Any]:
    """Check runtime environment variables against mandatory offline/no-telemetry flags."""
    missing: list[str] = []
    mismatched: list[dict[str, str]] = []
    for k, expected in REQUIRED_OFFLINE_ENV_FLAGS.items():
        if k not in env_map:
            missing.append(k)
        elif str(env_map[k]).lower() != expected.lower():
            mismatched.append({"key": k, "expected": expected, "actual": str(env_map[k])})
    return {
        "passed": len(missing) == 0 and len(mismatched) == 0,
        "checked_count": len(REQUIRED_OFFLINE_ENV_FLAGS),
        "missing": missing,
        "mismatched": mismatched,
    }


def generate_zero_egress_evidence(
    organisation: str,
    enclave_id: str,
    policy_audit: NetworkPolicyAuditResult,
    capture_proof: EgressProofSummary,
    env_audit: dict[str, Any],
    generated_utc: str = "2026-12-03T09:00:00Z",
) -> dict[str, Any]:
    """Generate a deterministic, SHA-256-sealed zero-egress evidence dossier."""
    overall_pass = (
        policy_audit.passed
        and capture_proof.zero_escape_pass
        and capture_proof.zero_attempt_pass
        and bool(env_audit.get("passed"))
    )
    payload = {
        "schema_version": "shlh.zero_egress_evidence.v1",
        "organisation": organisation,
        "enclave_id": enclave_id,
        "generated_utc": generated_utc,
        "overall_pass": overall_pass,
        "sovereignty_attestation": (
            "VERIFIED_ZERO_EGRESS" if overall_pass else "FAILED_OR_INCOMPLETE"
        ),
        "static_policy_audit": policy_audit.to_dict(),
        "empirical_capture_proof": capture_proof.to_dict(),
        "runtime_offline_env_audit": env_audit,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    seal = hashlib.sha256(canonical).hexdigest()
    return {
        "evidence": payload,
        "evidence_sha256": seal,
    }
