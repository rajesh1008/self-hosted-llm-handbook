"""Deterministic symptom-to-runbook diagnostic router and six GPU SRE runbooks.

Implements Unit 96 (Consolidated Chapter 23.3-23.4) incident triage and runbook catalogue:
- Symptom-based paging vs cause-based dashboards/tickets classifier
- Six battle-tested on-call runbooks for self-hosted LLM GPU estates:
  RB-01: KV-cache exhaustion & preemption storm
  RB-02: NVIDIA Xid/ECC GPU fault & node drain
  RB-03: Prefix-cache hit-rate collapse
  RB-04: Cold-start weight-pull timeout
  RB-05: Gateway 429 / retry cascade
  RB-06: CUDA graph / OOM crash loop
- Deterministic rule-based router returning primary runbook, confidence, matched rules,
  secondary compound-failure candidates, and exact containment commands.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Sequence, Tuple


# Critical NVIDIA Xid codes indicating hardware / ECC / bus faults requiring immediate drain.
CRITICAL_XID_CODES: Dict[int, str] = {
    48: "Double-bit ECC error (DBE) — uncorrectable GPU memory corruption",
    63: "ECC page retirement or row remapping recording event",
    64: "ECC page retirement or row remapping recording failure — GPU needs RMA/reset",
    74: "NVLink error — high-speed interconnect fault breaking tensor parallelism",
    79: "GPU has fallen off the PCIe/NVLink bus — unrecoverable without node reset",
    94: "Contained ECC error — affected CUDA context terminated",
    95: "Uncontained ECC error — GPU requires reset and node drain",
}


@dataclass(frozen=True)
class RunbookEntry:
    """Battle-tested on-call runbook for self-hosted LLM GPU infrastructure."""

    runbook_id: str
    slug: str
    title: str
    default_severity: str  # "sev1_page" or "sev2_page"
    primary_symptoms: Tuple[str, ...]
    root_cause_signature: str
    immediate_mitigation_steps: Tuple[str, ...]
    diagnostic_commands: Tuple[str, ...]
    verification_checks: Tuple[str, ...]
    escalation_criteria: str
    target_mttr_minutes: int

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


RUNBOOK_CATALOGUE: Dict[str, RunbookEntry] = {
    "RB-01": RunbookEntry(
        runbook_id="RB-01",
        slug="kv_cache_preemption_storm",
        title="KV-cache exhaustion and preemption storm",
        default_severity="sev1_page",
        primary_symptoms=("ttft_burn", "tpot_stall_burn"),
        root_cause_signature=(
            "KV-cache block utilisation >= 92%, num_preemptions_total climbing rapidly "
            "(> 5/min), waiting queue depth rising, and inter-token stall gaps > 2,000 ms "
            "as evicted sequences recompute or swap."
        ),
        immediate_mitigation_steps=(
            "1. Activate priority load shedding at the inference gateway: defer batch/eval traffic "
            "and cap XL (>16K token) concurrency to protect interactive triage and extraction.",
            "2. Reduce engine admission concurrency (lower max_num_seqs or max_num_batched_tokens) "
            "on hot replicas to halt preemption thrashing.",
            "3. Inspect longest active sequences; terminate runaway un-capped generation loops "
            "(e.g. missing stop tokens) that pin KV blocks.",
            "4. Scale out warm replicas or divert overflow traffic to the pre-qualified fallback tier.",
        ),
        diagnostic_commands=(
            "curl -s http://localhost:8000/metrics | grep -E 'gpu_cache_usage_perc|num_preemptions|num_requests_waiting'",
            "kubectl top pods -n inference -l app=llm-engine",
            "kubectl logs -n inference -l app=llm-engine --tail=200 | grep -i 'preempted'",
        ),
        verification_checks=(
            "gpu_cache_usage_perc falls below 82% and stabilises for 5 consecutive minutes.",
            "num_preemptions rate returns to 0/min and waiting queue drains to < 5 requests.",
            "5-minute short-window TTFT and stall-gap (>2 s) burn rates drop below 14.4x.",
        ),
        escalation_criteria=(
            "Escalate to Inference Platform Lead if KV utilisation stays > 90% after batch shedding "
            "or if workload growth exceeds cluster headroom for > 15 minutes."
        ),
        target_mttr_minutes=12,
    ),
    "RB-02": RunbookEntry(
        runbook_id="RB-02",
        slug="gpu_xid_ecc_drain",
        title="NVIDIA Xid/ECC GPU fault and node drain",
        default_severity="sev1_page",
        primary_symptoms=("availability_5xx_burn", "tpot_stall_burn"),
        root_cause_signature=(
            "Critical NVIDIA Xid event (48, 63, 64, 74, 79, 94, 95) in kernel dmesg or "
            "DCGM_FI_DEV_ECC_DBE_VOL_TOTAL > 0, causing CUDA context aborts, mid-stream 200 EOFs, "
            "or tensor-parallel NCCL hangs."
        ),
        immediate_mitigation_steps=(
            "1. Remove the affected node from inference gateway routing immediately via readiness failure "
            "or endpoint weight zeroing so no new streams land on the faulty GPU.",
            "2. Cordon the Kubernetes node (`kubectl cordon <node>`) and taint it (`gpu-fault=xid:NoSchedule`) "
            "to stop the scheduler placing new pods on the host.",
            "3. Gracefully drain surviving pods (`kubectl drain <node> --ignore-daemonsets --delete-emptydir-data`) "
            "and confirm healthy replicas absorb traffic.",
            "4. Capture DCGM diagnostics and kernel dmesg before initiating GPU reset, host reboot, "
            "or cloud instance replacement / hardware RMA.",
        ),
        diagnostic_commands=(
            "dmesg -T | grep -iE 'NVRM: Xid|SXid|nvlink'",
            "nvidia-smi -q -d ECC,ROW_REMAPPER,MEMORY",
            "dcgmi diag -r 2 --host <node>",
            "kubectl cordon <node> && kubectl taint nodes <node> hardware-fault=gpu-xid:NoSchedule",
        ),
        verification_checks=(
            "Zero requests routed to the tainted node in gateway telemetry.",
            "Cluster availability 5-minute burn rate drops below 14.4x within 5 minutes of drain.",
            "Node remains cordoned until DCGM level-3 diagnostics pass or hardware is replaced.",
        ),
        escalation_criteria=(
            "Escalate immediately to Infrastructure/DC Operations if > 1 node shows NVLink/Xid faults "
            "(rack power or cooling event) or if remaining capacity drops below N+1 redundancy."
        ),
        target_mttr_minutes=8,
    ),
    "RB-03": RunbookEntry(
        runbook_id="RB-03",
        slug="prefix_cache_collapse",
        title="Prefix-cache hit-rate collapse",
        default_severity="sev2_page",
        primary_symptoms=("ttft_burn",),
        root_cause_signature=(
            "Automatic prefix-cache hit rate drops by >= 25 percentage points below rolling baseline "
            "while decode TPOT remains normal, causing sudden TTFT p95/p99 spikes in medium and long "
            "prompt strata."
        ),
        immediate_mitigation_steps=(
            "1. Diff the first 64 tokens of recent system prompts against the last known-good release "
            "to detect injected per-request timestamps, trace IDs, or reordered JSON keys.",
            "2. Verify inference gateway routing mode: confirm prefix-aware / consistent-hash routing "
            "has not fallen back to round-robin across replicas.",
            "3. Roll back the offending prompt-template, chat-template, or gateway routing configuration change.",
            "4. If cache churn stems from multi-tenant eviction, isolate high-reuse system-prompt "
            "workloads (e.g. policy pack, invoice schema) onto dedicated replica pools.",
        ),
        diagnostic_commands=(
            "curl -s http://localhost:8000/metrics | grep -E 'prefix_cache_hit|prefix_cache_queries'",
            "kubectl get configmap -n inference gateway-routing -o yaml | grep -iE 'policy|hash|prefix'",
            "shlh-prompt-diff --baseline release-prev --current live-sample --head-tokens 128",
        ),
        verification_checks=(
            "Prefix-cache hit rate recovers within 5 percentage points of baseline.",
            "Uncached prompt token ratio returns to historical norm and stratified TTFT p95 clears.",
            "30-minute and 5-minute burn rates fall below alerting thresholds.",
        ),
        escalation_criteria=(
            "Escalate to Application Engineering Owner if the breaking prefix change came from an "
            "upstream client release requiring an emergency client rollback."
        ),
        target_mttr_minutes=15,
    ),
    "RB-04": RunbookEntry(
        runbook_id="RB-04",
        slug="cold_start_weight_pull_timeout",
        title="Cold-start weight-pull timeout",
        default_severity="sev2_page",
        primary_symptoms=("availability_5xx_burn", "ttft_burn"),
        root_cause_signature=(
            "Pod startup exceeds 180 s with weight transfer throughput < 200 MB/s, causing "
            "startupProbe kills during scale-out or failover while active pods saturate."
        ),
        immediate_mitigation_steps=(
            "1. Pause aggressive HPA/KEDA scale-down cooldowns immediately so healthy warm pods "
            "are not terminated during a pull bottleneck.",
            "2. Check local NVMe host-cache / shared PVC mount status on new GPU nodes; verify pods "
            "are not re-downloading 30-140 GB weights across a throttled WAN/NAT gateway.",
            "3. Switch image/weight source to the regional object-store mirror or enable parallel "
            "range-GET streaming (e.g. Tensorizer / Run:ai Model Streamer) with concurrency cap.",
            "4. Temporarily extend startupProbe failureThreshold while holding readinessProbe strict "
            "so half-loaded pods never receive live traffic.",
        ),
        diagnostic_commands=(
            "kubectl describe pod -n inference <pending-pod> | tail -n 40",
            "kubectl logs -n inference <pending-pod> -c weight-loader --tail=100",
            "df -h /mnt/nvme-model-cache && iostat -xz 1 3",
        ),
        verification_checks=(
            "Weight download throughput exceeds 800 MB/s (or local NVMe cache hit confirmed).",
            "New replicas pass readinessProbe within target cold-start budget (< 120 s).",
            "Queued requests drain and availability SLI returns above 99.9%.",
        ),
        escalation_criteria=(
            "Escalate to Cloud Networking / Storage team if regional object-store egress or "
            "VPC endpoint bandwidth is throttled across multiple nodes."
        ),
        target_mttr_minutes=20,
    ),
    "RB-05": RunbookEntry(
        runbook_id="RB-05",
        slug="gateway_429_retry_cascade",
        title="Gateway 429 and retry cascade",
        default_severity="sev1_page",
        primary_symptoms=("gateway_429_burn", "availability_5xx_burn"),
        root_cause_signature=(
            "HTTP 429 rate >= 5% accompanied by retry amplification ratio >= 1.8x as clients "
            "retry synchronously without jittered exponential backoff, creating metastable overload."
        ),
        immediate_mitigation_steps=(
            "1. Enforce a hard gateway-level retry budget (reject retries once retry traffic exceeds "
            "10% of base RPS) and emit explicit `Retry-After` headers with random jitter.",
            "2. Identify top offending API key or tenant driving retry amplification; apply per-tenant "
            "token-bucket throttling or trip its circuit breaker.",
            "3. Shed non-interactive workloads (evaluation replays, bulk batch jobs) at the gateway edge "
            "to preserve capacity for interactive client traffic.",
            "4. Once offered load drops below sustainable throughput, step rate limits back up gradually "
            "(20% every 3 minutes) to prevent a second synchronised retry wave.",
        ),
        diagnostic_commands=(
            "curl -s http://localhost:9090/metrics | grep -E 'gateway_http_429|gateway_retry_ratio'",
            "shlh-gateway-top --window 5m --group-by tenant_id --sort retry_ratio",
            "kubectl logs -n inference -l app=ai-gateway --tail=200 | grep ' 429 '",
        ),
        verification_checks=(
            "Retry amplification ratio falls below 1.15x and HTTP 429 rate drops below 0.5%.",
            "Backend GPU queue depth returns to steady state without re-triggering timeouts.",
            "Interactive workload availability 5-minute burn rate clears below 14.4x.",
        ),
        escalation_criteria=(
            "Escalate to Client Engineering Lead to deploy SDK jittered-backoff + client-side "
            "retry-budget fix; require post-incident verification before lifting tenant cap."
        ),
        target_mttr_minutes=10,
    ),
    "RB-06": RunbookEntry(
        runbook_id="RB-06",
        slug="cuda_graph_oom_crash_loop",
        title="CUDA graph and OOM crash loop",
        default_severity="sev1_page",
        primary_symptoms=("pod_crash_loop", "availability_5xx_burn"),
        root_cause_signature=(
            "Engine pods enter CrashLoopBackOff with >= 2 OOMKilled / CUDA OutOfMemoryError "
            "events in 15 minutes or fail during CUDA graph capture at startup."
        ),
        immediate_mitigation_steps=(
            "1. Halt the active rollout immediately (`kubectl rollout undo deployment/llm-engine`) "
            "to restore the last verified model and engine configuration.",
            "2. Lower `gpu_memory_utilization` (e.g. from 0.95 to 0.85) to leave explicit headroom "
            "for CUDA graph capture workspaces, PyTorch allocator fragmentation, and NCCL buffers.",
            "3. If immediate capacity is needed before retuning graph capture sizes, start with "
            "`--enforce-eager` on standby replicas (accepting modest small-batch decode overhead) "
            "while auditing exact weight + KV + activation memory in GiB vs GB.",
            "4. Verify no zombie GPU processes remain holding VRAM before restarting the pod.",
        ),
        diagnostic_commands=(
            "kubectl get pods -n inference -o wide | grep -E 'CrashLoop|OOMKilled'",
            "kubectl logs -n inference <pod> --previous --tail=150 | grep -iE 'OutOfMemory|CUDA graph|CUBLAS'",
            "nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv",
        ),
        verification_checks=(
            "Engine pod completes CUDA graph capture cleanly and passes readinessProbe with zero restarts for 15 minutes.",
            "Peak reserved VRAM stays <= 92% of physical GiB capacity under synthetic max-context load.",
            "Availability 5-minute burn rate returns below 14.4x.",
        ),
        escalation_criteria=(
            "Escalate to Model Serving / Performance Engineering if OOM occurs at previously validated "
            "settings (indicates driver, PyTorch, or container image regression)."
        ),
        target_mttr_minutes=12,
    ),
}


@dataclass(frozen=True)
class IncidentSignals:
    """Telemetry snapshot captured at alert firing time for deterministic triage."""

    symptom: str  # "ttft_burn", "tpot_stall_burn", "availability_5xx_burn", "gateway_429_burn", "schema_validity_burn", "pod_crash_loop"
    kv_cache_util_pct: float = 55.0
    preemptions_per_min: float = 0.0
    waiting_queue_depth: int = 0
    xid_errors: Tuple[int, ...] = ()
    ecc_uncorrected_volatile: int = 0
    prefix_cache_hit_rate: float = 0.60
    prefix_cache_baseline_hit_rate: float = 0.60
    pod_startup_seconds: float = 65.0
    weight_pull_mb_per_s: float = 1200.0
    http_429_rate: float = 0.001
    retry_amplification_ratio: float = 1.02
    oom_killed_count_15m: int = 0
    cuda_graph_capture_failed: bool = False


@dataclass(frozen=True)
class RoutingDecision:
    """Deterministic symptom-to-runbook routing result."""

    matched_runbook_id: str
    slug: str
    title: str
    severity: str
    confidence: float
    matched_rules: Tuple[str, ...]
    secondary_candidates: Tuple[Tuple[str, float], ...]
    immediate_mitigation_steps: Tuple[str, ...]
    diagnostic_commands: Tuple[str, ...]
    verification_checks: Tuple[str, ...]
    target_mttr_minutes: int

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["secondary_candidates"] = [
            {"runbook_id": rb, "score": sc} for rb, sc in self.secondary_candidates
        ]
        return d


def route_incident(signals: IncidentSignals) -> RoutingDecision:
    """Deterministically map observed LLM incident telemetry to the primary on-call runbook.

    Hardware faults (critical NVIDIA Xid / uncorrected ECC) take strict priority so on-call
    engineers drain faulty GPUs before chasing secondary queueing symptoms.
    """
    scores: Dict[str, float] = {rb_id: 0.0 for rb_id in RUNBOOK_CATALOGUE}
    reasons: Dict[str, List[str]] = {rb_id: [] for rb_id in RUNBOOK_CATALOGUE}

    # RB-02: Hardware Xid / ECC fault (strict hardware-first priority)
    crit_xids = [x for x in signals.xid_errors if x in CRITICAL_XID_CODES]
    if crit_xids:
        scores["RB-02"] += 0.90
        reasons["RB-02"].append(f"critical_xid_detected:{crit_xids}")
    if signals.ecc_uncorrected_volatile > 0:
        scores["RB-02"] += 0.85
        reasons["RB-02"].append(f"ecc_dbe_volatile:{signals.ecc_uncorrected_volatile}")
    if signals.symptom in ("availability_5xx_burn", "tpot_stall_burn") and scores["RB-02"] > 0:
        scores["RB-02"] += 0.10
        reasons["RB-02"].append(f"symptom_match:{signals.symptom}")

    # RB-06: CUDA graph / OOM crash loop
    if signals.cuda_graph_capture_failed:
        scores["RB-06"] += 0.70
        reasons["RB-06"].append("cuda_graph_capture_failed")
    if signals.oom_killed_count_15m >= 2:
        scores["RB-06"] += 0.65
        reasons["RB-06"].append(f"oom_killed_15m:{signals.oom_killed_count_15m}")
    elif signals.oom_killed_count_15m == 1:
        scores["RB-06"] += 0.30
        reasons["RB-06"].append("single_oom_kill")
    if signals.symptom == "pod_crash_loop":
        scores["RB-06"] += 0.25
        reasons["RB-06"].append("symptom_match:pod_crash_loop")

    # RB-05: Gateway 429 / retry cascade
    if signals.http_429_rate >= 0.05:
        scores["RB-05"] += 0.55
        reasons["RB-05"].append(f"http_429_rate:{signals.http_429_rate:.3f}")
    if signals.retry_amplification_ratio >= 1.8:
        scores["RB-05"] += 0.55
        reasons["RB-05"].append(f"retry_amplification:{signals.retry_amplification_ratio:.2f}x")
    elif signals.retry_amplification_ratio >= 1.4:
        scores["RB-05"] += 0.25
        reasons["RB-05"].append(f"elevated_retry_ratio:{signals.retry_amplification_ratio:.2f}x")
    if signals.symptom == "gateway_429_burn":
        scores["RB-05"] += 0.20
        reasons["RB-05"].append("symptom_match:gateway_429_burn")

    # RB-04: Cold-start weight-pull timeout
    if signals.pod_startup_seconds > 180.0:
        scores["RB-04"] += 0.55
        reasons["RB-04"].append(f"pod_startup_slow:{signals.pod_startup_seconds:.0f}s")
    if signals.weight_pull_mb_per_s < 200.0:
        scores["RB-04"] += 0.55
        reasons["RB-04"].append(f"weight_pull_throttled:{signals.weight_pull_mb_per_s:.0f}MB/s")
    if signals.symptom in ("availability_5xx_burn", "ttft_burn") and scores["RB-04"] > 0:
        scores["RB-04"] += 0.10
        reasons["RB-04"].append(f"symptom_match:{signals.symptom}")

    # RB-01: KV-cache exhaustion & preemption storm
    if signals.kv_cache_util_pct >= 92.0:
        scores["RB-01"] += 0.45
        reasons["RB-01"].append(f"kv_cache_util_high:{signals.kv_cache_util_pct:.1f}%")
    if signals.preemptions_per_min > 5.0:
        scores["RB-01"] += 0.50
        reasons["RB-01"].append(f"preemptions_per_min:{signals.preemptions_per_min:.1f}")
    if signals.waiting_queue_depth >= 25:
        scores["RB-01"] += 0.20
        reasons["RB-01"].append(f"waiting_queue_depth:{signals.waiting_queue_depth}")
    if signals.symptom in ("ttft_burn", "tpot_stall_burn") and scores["RB-01"] > 0:
        scores["RB-01"] += 0.10
        reasons["RB-01"].append(f"symptom_match:{signals.symptom}")

    # RB-03: Prefix-cache hit-rate collapse
    hit_drop = signals.prefix_cache_baseline_hit_rate - signals.prefix_cache_hit_rate
    if hit_drop >= 0.25:
        scores["RB-03"] += 0.70
        reasons["RB-03"].append(
            f"prefix_hit_drop:{signals.prefix_cache_baseline_hit_rate:.2f}->{signals.prefix_cache_hit_rate:.2f}"
        )
    elif hit_drop >= 0.15:
        scores["RB-03"] += 0.35
        reasons["RB-03"].append(f"moderate_prefix_hit_drop:{hit_drop:.2f}")
    if signals.symptom == "ttft_burn" and scores["RB-03"] > 0:
        scores["RB-03"] += 0.20
        reasons["RB-03"].append("symptom_match:ttft_burn")
    if signals.preemptions_per_min <= 1.0 and hit_drop >= 0.25:
        scores["RB-03"] += 0.10
        reasons["RB-03"].append("no_preemption_storm_confirms_prefix_miss")

    # Deterministic tie-breaking order: hardware -> crashloop -> retry storm -> KV storm -> cold-start -> prefix
    priority_order = ("RB-02", "RB-06", "RB-05", "RB-01", "RB-04", "RB-03")
    ranked = sorted(
        priority_order,
        key=lambda rb_id: (-scores[rb_id], priority_order.index(rb_id)),
    )

    best_id = ranked[0]
    best_score = scores[best_id]

    # Fallback if zero specific cause markers fired (route by symptom default)
    if best_score <= 0.0:
        symptom_defaults = {
            "ttft_burn": "RB-01",
            "tpot_stall_burn": "RB-01",
            "availability_5xx_burn": "RB-02",
            "gateway_429_burn": "RB-05",
            "pod_crash_loop": "RB-06",
            "schema_validity_burn": "RB-03",
        }
        best_id = symptom_defaults.get(signals.symptom, "RB-01")
        reasons[best_id].append(f"fallback_symptom_default:{signals.symptom}")
        confidence = 0.35
    else:
        confidence = min(0.99, round(best_score / (best_score + 0.25) * 1.15, 3))

    secondary = tuple(
        (rb_id, round(scores[rb_id], 3))
        for rb_id in ranked[1:]
        if scores[rb_id] >= 0.30
    )

    entry = RUNBOOK_CATALOGUE[best_id]
    return RoutingDecision(
        matched_runbook_id=entry.runbook_id,
        slug=entry.slug,
        title=entry.title,
        severity=entry.default_severity,
        confidence=confidence,
        matched_rules=tuple(reasons[best_id]),
        secondary_candidates=secondary,
        immediate_mitigation_steps=entry.immediate_mitigation_steps,
        diagnostic_commands=entry.diagnostic_commands,
        verification_checks=entry.verification_checks,
        target_mttr_minutes=entry.target_mttr_minutes,
    )


SYMPTOM_VS_CAUSE_AUDIT: Tuple[Dict[str, str], ...] = (
    {
        "signal": "Availability MWMBR burn >= 14.4x (non-5xx + complete stream)",
        "classification": "symptom",
        "action": "Page (Sev-1)",
        "rationale": "Users are experiencing failed or truncated generations right now.",
    },
    {
        "signal": "Prompt-stratified TTFT p95 MWMBR burn >= 14.4x",
        "classification": "symptom",
        "action": "Page (Sev-1)",
        "rationale": "Interactive wait time exceeds stratum SLO independent of prompt-length mix.",
    },
    {
        "signal": "Stream inter-token stall gap (> 2,000 ms) MWMBR burn >= 6x",
        "classification": "symptom",
        "action": "Page (Sev-2)",
        "rationale": "Live users perceive frozen output streams; distinguishes pauses from mean TPOT.",
    },
    {
        "signal": "Structured output schema-validity MWMBR burn >= 1x (6h/3d)",
        "classification": "symptom",
        "action": "Ticket (business hours)",
        "rationale": "Downstream JSON parsers are rejecting replies; threatens extraction reliability.",
    },
    {
        "signal": "GPU KV-cache utilisation > 85%",
        "classification": "cause",
        "action": "Dashboard only (never page)",
        "rationale": "High KV occupancy is desirable utilisation until preemptions or TTFT burn breach SLO.",
    },
    {
        "signal": "GPU SM utilisation > 95% or power near TDP",
        "classification": "cause",
        "action": "Dashboard only (never page)",
        "rationale": "Healthy saturated inference pods run hot; paging on utilisation penalises efficiency.",
    },
    {
        "signal": "Prefix-cache hit rate drops 15 pp without TTFT breach",
        "classification": "cause",
        "action": "Dashboard / Ticket",
        "rationale": "Increases compute cost and reduces headroom; investigate in business hours unless TTFT burns.",
    },
    {
        "signal": "Single pod OOMKilled while N+1 replicas serve within SLO",
        "classification": "cause",
        "action": "Ticket + auto-restart",
        "rationale": "Redundancy absorbed the fault; page only if crash loop erodes fleet availability or latency.",
    },
    {
        "signal": "NVIDIA Xid 48/79 on an isolated node with automated cordon + N+1 headroom",
        "classification": "cause",
        "action": "Ticket (auto-drain) / Page if N+1 lost",
        "rationale": "Automated node drain isolates single-host faults; page humans if redundancy or availability drops.",
    },
    {
        "signal": "Gateway 429 rate >= 5% causing availability burn >= 14.4x",
        "classification": "symptom",
        "action": "Page (Sev-1)",
        "rationale": "Active user requests are being rejected; invoke RB-05 to break retry cascade.",
    },
)
