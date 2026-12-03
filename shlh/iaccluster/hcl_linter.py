"""Terraform / OpenTofu HCL structural, layering, and security-policy linter (E5.13).

Pure-Python static analyser designed for Tier T0 CPU validation without external
binaries. Checks remote encrypted state, state locking, version pinning, hardcoded
secrets, layered state isolation, private API endpoints, etcd KMS encryption,
immutable node images, private GPU subnets, IMDSv2 enforcement, open ingress rules,
and FinOps tagging. Also validates the 5-layer OpenTofu module DAG.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from enum import Enum
import re
from typing import Dict, List, Optional, Set, Tuple


class Severity(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


@dataclass(frozen=True)
class LintFinding:
    rule_id: str
    severity: Severity
    file_path: str
    line: int
    message: str
    remediation: str

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["severity"] = self.severity.value
        return d


@dataclass(frozen=True)
class LayerGraphResult:
    valid: bool
    ordered_layers: List[str]
    cycles: List[List[str]]
    reverse_edges: List[Tuple[str, str]]
    blast_radius_by_layer: Dict[str, int]

    def to_dict(self) -> Dict[str, object]:
        return {
            "valid": self.valid,
            "ordered_layers": self.ordered_layers,
            "cycles": self.cycles,
            "reverse_edges": [list(e) for e in self.reverse_edges],
            "blast_radius_by_layer": self.blast_radius_by_layer,
        }


# Canonical 5-layer OpenTofu hierarchy for LLM inference clusters
CANONICAL_LAYER_RANK: Dict[str, int] = {
    "L1_network": 1,
    "L2_cluster": 2,
    "L3_gpu_nodepools": 3,
    "L4_platform_addons": 4,
    "L5_inference_workloads": 5,
}

# Resource-type prefixes mapped to their canonical layer (for monolith detection)
RESOURCE_LAYER_HINTS: Dict[str, str] = {
    "aws_vpc": "L1_network",
    "aws_subnet": "L1_network",
    "google_compute_network": "L1_network",
    "azurerm_virtual_network": "L1_network",
    "aws_eks_cluster": "L2_cluster",
    "google_container_cluster": "L2_cluster",
    "azurerm_kubernetes_cluster": "L2_cluster",
    "talos_machine_secrets": "L2_cluster",
    "aws_eks_node_group": "L3_gpu_nodepools",
    "google_container_node_pool": "L3_gpu_nodepools",
    "azurerm_kubernetes_cluster_node_pool": "L3_gpu_nodepools",
    "helm_release": "L4_platform_addons",
    "kubernetes_deployment": "L5_inference_workloads",
    "kubernetes_manifest": "L5_inference_workloads",
    "kubectl_manifest": "L5_inference_workloads",
}

SECRET_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("AWS Access Key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("Hugging Face Token", re.compile(r"hf_[A-Za-z0-9]{20,}")),
    ("API Bearer/SK Secret", re.compile(r"sk-[A-Za-z0-9_-]{20,}")),
    ("GitHub PAT", re.compile(r"ghp_[A-Za-z0-9]{20,}")),
    ("PEM Private Key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    (
        "Hardcoded Secret Assignment",
        re.compile(
            r"""(?i)\b(aws_secret_access_key|db_password|admin_password|hf_token|vault_token|api_key)\s*=\s*"(?!\$\{|var\.|local\.)[^"]{8,}" """.strip()
        ),
    ),
]

REQUIRED_TAGS: Set[str] = {"owner", "environment", "cost_centre", "data_classification"}


def _strip_comments(source: str) -> List[Tuple[int, str]]:
    """Return 1-indexed lines with full-line # and // comments removed, preserving line numbers."""
    out: List[Tuple[int, str]] = []
    in_block = False
    for idx, raw in enumerate(source.splitlines(), start=1):
        line = raw
        if in_block:
            end_pos = line.find("*/")
            if end_pos != -1:
                in_block = False
                line = line[end_pos + 2 :]
            else:
                out.append((idx, ""))
                continue
        if "/*" in line:
            start_pos = line.find("/*")
            end_pos = line.find("*/", start_pos + 2)
            if end_pos != -1:
                line = line[:start_pos] + line[end_pos + 2 :]
            else:
                in_block = True
                line = line[:start_pos]
        stripped = line.lstrip()
        if stripped.startswith("#") or stripped.startswith("//"):
            out.append((idx, ""))
        else:
            # Strip trailing inline # comment outside quotes (simple heuristic)
            if " #" in line:
                pre, _, _ = line.partition(" #")
                if pre.count('"') % 2 == 0:
                    line = pre
            out.append((idx, line))
    return out


def lint_hcl_source(
    source: str,
    file_path: str = "main.tf",
    check_state_backend: bool = True,
    check_cluster_security: bool = True,
) -> List[LintFinding]:
    """Lint a single Terraform/OpenTofu HCL source string against E5.13 rules."""
    findings: List[LintFinding] = []
    lines = _strip_comments(source)
    clean_text = "\n".join(text for _, text in lines)

    # IAC-004: Hardcoded secrets check (runs on raw lines so comments cannot hide PEM keys either,
    # while still skipping blank comment text via clean_text for assignments)
    for line_no, raw in enumerate(source.splitlines(), start=1):
        for label, pat in SECRET_PATTERNS:
            if pat.search(raw):
                findings.append(
                    LintFinding(
                        rule_id="IAC-004",
                        severity=Severity.CRITICAL,
                        file_path=file_path,
                        line=line_no,
                        message=f"Potential hardcoded secret detected ({label}).",
                        remediation="Remove literal credential from HCL; inject via KMS/ESO/Vault or OIDC workload identity.",
                    )
                )
                break

    # IAC-001 & IAC-002: Remote encrypted state & state locking (when terraform{} block exists)
    tf_block_match = re.search(r"\bterraform\s*\{", clean_text)
    if check_state_backend and tf_block_match:
        tf_line = clean_text[: tf_block_match.start()].count("\n") + 1
        backend_match = re.search(r'\bbackend\s+"([^"]+)"\s*\{([^}]*)\}', clean_text, re.DOTALL)
        if not backend_match:
            findings.append(
                LintFinding(
                    rule_id="IAC-001",
                    severity=Severity.CRITICAL,
                    file_path=file_path,
                    line=tf_line,
                    message="No remote state backend configured inside terraform{} block.",
                    remediation='Configure encrypted remote backend ("s3", "gcs", or "azurerm") with state locking.',
                )
            )
        else:
            backend_type = backend_match.group(1)
            backend_body = backend_match.group(2)
            b_line = clean_text[: backend_match.start()].count("\n") + 1
            if backend_type == "local":
                findings.append(
                    LintFinding(
                        rule_id="IAC-001",
                        severity=Severity.CRITICAL,
                        file_path=file_path,
                        line=b_line,
                        message='Local state backend ("local") is forbidden for shared or production clusters.',
                        remediation="Migrate state to encrypted S3/GCS/Azure Blob or OpenTofu client-side state encryption.",
                    )
                )
            elif backend_type == "s3":
                if not re.search(r"\bencrypt\s*=\s*true\b", backend_body):
                    findings.append(
                        LintFinding(
                            rule_id="IAC-001",
                            severity=Severity.CRITICAL,
                            file_path=file_path,
                            line=b_line,
                            message="S3 backend missing encrypt = true.",
                            remediation="Set encrypt = true and specify kms_key_id in S3 backend configuration.",
                        )
                    )
                has_lock = bool(
                    re.search(r"\buse_lockfile\s*=\s*true\b", backend_body)
                    or re.search(r"\bdynamodb_table\s*=", backend_body)
                )
                if not has_lock:
                    findings.append(
                        LintFinding(
                            rule_id="IAC-002",
                            severity=Severity.CRITICAL,
                            file_path=file_path,
                            line=b_line,
                            message="S3 backend missing state locking (use_lockfile = true or dynamodb_table).",
                            remediation="Enable native S3 lockfile (use_lockfile = true) or DynamoDB state locking.",
                        )
                    )

        # IAC-003: Version pinning
        if not re.search(r"\brequired_version\s*=", clean_text):
            findings.append(
                LintFinding(
                    rule_id="IAC-003",
                    severity=Severity.HIGH,
                    file_path=file_path,
                    line=tf_line,
                    message="Missing required_version constraint in terraform{} block.",
                    remediation='Pin OpenTofu/Terraform version with pessimistic constraint, e.g. required_version = "~> 1.9.0".',
                )
            )
        for m in re.finditer(r'\bversion\s*=\s*"([^"]+)"', clean_text):
            constraint = m.group(1).strip()
            if constraint.startswith(">=") and "<" not in constraint:
                v_line = clean_text[: m.start()].count("\n") + 1
                findings.append(
                    LintFinding(
                        rule_id="IAC-003",
                        severity=Severity.HIGH,
                        file_path=file_path,
                        line=v_line,
                        message=f'Unbounded provider version constraint "{constraint}".',
                        remediation='Use pessimistic constraint (e.g. "~> 5.80") or explicit upper bound to prevent silent breaking upgrades.',
                    )
                )

    # IAC-005: Layered state isolation (monolith detector)
    detected_layers: Set[str] = set()
    first_resource_line = 1
    for m in re.finditer(r'\bresource\s+"([^"]+)"\s+"[^"]+"', clean_text):
        rtype = m.group(1)
        if rtype in RESOURCE_LAYER_HINTS:
            if not detected_layers:
                first_resource_line = clean_text[: m.start()].count("\n") + 1
            detected_layers.add(RESOURCE_LAYER_HINTS[rtype])
    if len(detected_layers) >= 3:
        findings.append(
            LintFinding(
                rule_id="IAC-005",
                severity=Severity.HIGH,
                file_path=file_path,
                line=first_resource_line,
                message=f"Monolithic state detected spanning {len(detected_layers)} layers: {sorted(detected_layers)}.",
                remediation="Split root modules into isolated state layers (L1_network -> L2_cluster -> L3_gpu_nodepools -> L4_platform_addons -> L5_inference_workloads).",
            )
        )

    # IAC-006: Public Kubernetes API server exposed to 0.0.0.0/0
    pub_api = re.search(r"\bendpoint_public_access\s*=\s*true\b", clean_text)
    if check_cluster_security and pub_api:
        p_line = clean_text[: pub_api.start()].count("\n") + 1
        # Flag if public_access_cidrs includes 0.0.0.0/0 or is omitted
        cidrs_match = re.search(r"\bpublic_access_cidrs\s*=\s*\[([^\]]*)\]", clean_text, re.DOTALL)
        if cidrs_match is None or "0.0.0.0/0" in cidrs_match.group(1):
            findings.append(
                LintFinding(
                    rule_id="IAC-006",
                    severity=Severity.CRITICAL,
                    file_path=file_path,
                    line=p_line,
                    message="Kubernetes API endpoint is publicly accessible from 0.0.0.0/0.",
                    remediation="Set endpoint_public_access = false and endpoint_private_access = true (access via VPN/bastion/Tailscale/Zero-Trust).",
                )
            )

    # IAC-007: etcd KMS envelope encryption on managed cluster resources
    cluster_res = re.search(
        r'\bresource\s+"(aws_eks_cluster|google_container_cluster|azurerm_kubernetes_cluster)"',
        clean_text,
    )
    if check_cluster_security and cluster_res:
        c_line = clean_text[: cluster_res.start()].count("\n") + 1
        has_kms = bool(
            re.search(r"\b(encryption_config|database_encryption|kms_key_id|key_arn|disk_encryption_set_id)\b", clean_text)
        )
        if not has_kms:
            findings.append(
                LintFinding(
                    rule_id="IAC-007",
                    severity=Severity.CRITICAL,
                    file_path=file_path,
                    line=c_line,
                    message=f"Cluster resource {cluster_res.group(1)} lacks KMS envelope encryption for etcd secrets.",
                    remediation="Enable encryption_config / database_encryption backed by a customer-managed KMS key.",
                )
            )

    # IAC-008: Immutable image pinning & ban on SSH/remote-exec mutable provisioners
    for m in re.finditer(r'\bprovisioner\s+"(remote-exec|local-exec)"', clean_text):
        pr_line = clean_text[: m.start()].count("\n") + 1
        findings.append(
            LintFinding(
                rule_id="IAC-008",
                severity=Severity.HIGH,
                file_path=file_path,
                line=pr_line,
                message=f'Mutable provisioner "{m.group(1)}" causes configuration drift across GPU nodes.',
                remediation="Bake CUDA drivers, containerd, and kubelet into immutable golden images (Packer/ImageBuilder/Talos).",
            )
        )
    for m in re.finditer(r'\b(ami|image_id|os_image)\s*=\s*"([^"]*latest[^"]*)"', clean_text, re.IGNORECASE):
        im_line = clean_text[: m.start()].count("\n") + 1
        findings.append(
            LintFinding(
                rule_id="IAC-008",
                severity=Severity.HIGH,
                file_path=file_path,
                line=im_line,
                message=f'Unpinned mutable image tag "{m.group(2)}".',
                remediation="Pin immutable image digest or versioned AMI ID built by CI.",
            )
        )

    # IAC-009: Private-only GPU worker subnets
    for m in re.finditer(r"\b(associate_public_ip_address|map_public_ip_on_launch)\s*=\s*true\b", clean_text):
        s_line = clean_text[: m.start()].count("\n") + 1
        findings.append(
            LintFinding(
                rule_id="IAC-009",
                severity=Severity.HIGH,
                file_path=file_path,
                line=s_line,
                message=f"Public IP auto-assignment ({m.group(1)} = true) forbidden on inference/GPU subnets.",
                remediation="Deploy GPU nodes in private subnets with NAT/VPC endpoints or air-gap mirror routing.",
            )
        )

    # IAC-010: IMDSv2 enforcement on launch templates / instances
    if re.search(r'\bresource\s+"(aws_launch_template|aws_instance)"', clean_text):
        has_imdsv2 = bool(re.search(r'\bhttp_tokens\s*=\s*"required"', clean_text))
        if not has_imdsv2:
            lt_m = re.search(r'\bresource\s+"(aws_launch_template|aws_instance)"', clean_text)
            lt_line = clean_text[: lt_m.start()].count("\n") + 1 if lt_m else 1
            findings.append(
                LintFinding(
                    rule_id="IAC-010",
                    severity=Severity.MEDIUM,
                    file_path=file_path,
                    line=lt_line,
                    message="Compute launch template does not enforce IMDSv2 (http_tokens = \"required\").",
                    remediation='Add metadata_options { http_tokens = "required"; http_put_response_hop_limit = 1 }.',
                )
            )

    # IAC-011: Wide-open ingress on SSH or inference/API ports
    for m in re.finditer(r"\bingress\s*\{([^}]*)\}", clean_text, re.DOTALL):
        body = m.group(1)
        if "0.0.0.0/0" in body:
            port_m = re.search(r"\bfrom_port\s*=\s*(\d+)", body)
            port = int(port_m.group(1)) if port_m else -1
            if port in (0, 22, 6443, 8000, 8080, 11434, 9931):
                sg_line = clean_text[: m.start()].count("\n") + 1
                findings.append(
                    LintFinding(
                        rule_id="IAC-011",
                        severity=Severity.HIGH,
                        file_path=file_path,
                        line=sg_line,
                        message=f"Ingress rule exposes sensitive port {port} to 0.0.0.0/0.",
                        remediation="Restrict ingress CIDRs to private VPC/gateway security groups; terminate TLS at gateway.",
                    )
                )

    # IAC-012: Mandatory FinOps & compliance tags on resource blocks with tags = { ... }
    for m in re.finditer(r"\btags\s*=\s*\{([^}]*)\}", clean_text, re.DOTALL):
        body = m.group(1)
        present = set(re.findall(r'\b([a-zA-Z0-9_]+)\s*=', body))
        missing = sorted(REQUIRED_TAGS - present)
        if missing:
            t_line = clean_text[: m.start()].count("\n") + 1
            findings.append(
                LintFinding(
                    rule_id="IAC-012",
                    severity=Severity.MEDIUM,
                    file_path=file_path,
                    line=t_line,
                    message=f"Resource tags missing mandatory keys: {missing}.",
                    remediation=f"Include all mandatory FinOps/governance tags: {sorted(REQUIRED_TAGS)}.",
                )
            )

    return findings


def lint_hcl_project(files: Dict[str, str]) -> Dict[str, object]:
    """Lint a multi-file HCL project map {path: content} and return a structured report."""
    all_findings: List[LintFinding] = []
    for path, content in sorted(files.items()):
        all_findings.extend(lint_hcl_source(content, file_path=path))

    counts = {sev.value: 0 for sev in Severity}
    for f in all_findings:
        counts[f.severity.value] += 1

    passed = counts["CRITICAL"] == 0 and counts["HIGH"] == 0
    return {
        "passed": passed,
        "files_scanned": len(files),
        "finding_counts": counts,
        "total_findings": len(all_findings),
        "findings": [f.to_dict() for f in all_findings],
    }


def validate_layer_dag(dependencies: Dict[str, List[str]]) -> LayerGraphResult:
    """Validate an OpenTofu layered state DAG (layer -> list of upstream layers it reads).

    Verifies acyclicity, monotonic canonical ordering (no lower layer may depend on a
    higher layer), and computes downstream blast radius (number of layers impacted if
    a given layer suffers state corruption or breaking change).
    """
    nodes = sorted(set(dependencies.keys()) | {dep for deps in dependencies.values() for dep in deps})

    # Reverse edges: a lower-ranked layer depending on a higher-ranked layer
    reverse_edges: List[Tuple[str, str]] = []
    for layer, upstreams in dependencies.items():
        if layer in CANONICAL_LAYER_RANK:
            for up in upstreams:
                if up in CANONICAL_LAYER_RANK and CANONICAL_LAYER_RANK[layer] <= CANONICAL_LAYER_RANK[up]:
                    reverse_edges.append((layer, up))

    # Cycle detection via DFS
    visited: Set[str] = set()
    stack: List[str] = []
    in_stack: Set[str] = set()
    cycles: List[List[str]] = []

    def dfs(node: str) -> None:
        visited.add(node)
        stack.append(node)
        in_stack.add(node)
        for nxt in dependencies.get(node, []):
            if nxt not in visited:
                dfs(nxt)
            elif nxt in in_stack:
                idx = stack.index(nxt)
                cycles.append(stack[idx:] + [nxt])
        stack.pop()
        in_stack.remove(node)

    for n in nodes:
        if n not in visited:
            dfs(n)

    # Topological order (upstream -> downstream) using Kahn's algorithm
    in_deg: Dict[str, int] = {n: 0 for n in nodes}
    downstream_adj: Dict[str, List[str]] = {n: [] for n in nodes}
    for layer, upstreams in dependencies.items():
        for up in upstreams:
            downstream_adj[up].append(layer)
            in_deg[layer] += 1

    queue = sorted([n for n, d in in_deg.items() if d == 0])
    ordered: List[str] = []
    while queue:
        curr = queue.pop(0)
        ordered.append(curr)
        for nxt in sorted(downstream_adj[curr]):
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                queue.append(nxt)
                queue.sort()

    # Downstream blast radius (including self) via BFS on downstream_adj
    blast_radius: Dict[str, int] = {}
    for n in nodes:
        seen: Set[str] = {n}
        bfs_q = [n]
        while bfs_q:
            cur = bfs_q.pop(0)
            for child in downstream_adj[cur]:
                if child not in seen:
                    seen.add(child)
                    bfs_q.append(child)
        blast_radius[n] = len(seen)

    valid = len(cycles) == 0 and len(reverse_edges) == 0 and len(ordered) == len(nodes)
    return LayerGraphResult(
        valid=valid,
        ordered_layers=ordered,
        cycles=cycles,
        reverse_edges=reverse_edges,
        blast_radius_by_layer=blast_radius,
    )
