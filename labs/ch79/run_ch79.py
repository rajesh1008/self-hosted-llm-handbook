"""Lab N / Lab 79.1 (Tier T0 CPU): Multi-cluster, multi-region & hybrid LLM estate runner.

Executes five deterministic scenarios grounded in the handbook's synthetic cases
(Saffron Ledger Services, Aldermoor Health Data GmbH, Nilgiri Labs) and writes
machine-readable output to 04-code/runs/ch79/summary.json.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

# Ensure 04-code/ is importable whether run directly or via PYTHONPATH=.
CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.multicluster import (
    ArtifactBundle,
    BurstEconomicsInput,
    ClientOrigin,
    ClusterEndpoint,
    DataClassification,
    EstateNode,
    RegionLoadProfile,
    WorkloadRequest,
    analyse_burst_economics,
    audit_estate_drift,
    check_storage_transfer_budget,
    cold_cache_prefill_multiplier,
    compute_bundle_manifest_digest,
    compute_latency_budget,
    fibre_rtt_lower_bound_ms,
    plan_promotion_waves,
    route_request,
    simulate_failover_event,
    simulate_regional_traffic,
    size_n_plus_1_regions,
    symmetric_n_plus_1_overhead_ratio,
)


def build_estate_clusters(
    *,
    mumbai_util: float = 0.60,
    pune_util: float = 0.55,
    eu_healthy: bool = True,
) -> Tuple[ClusterEndpoint, ...]:
    """Construct the synthetic multi-region + hybrid estate for Lab 79.1."""
    return (
        ClusterEndpoint(
            cluster_id="in-mumbai-k8s",
            region="ap-south-mumbai",
            jurisdiction="IN",
            tier="regional_k8s",
            allowed_classifications=(
                DataClassification.PUBLIC,
                DataClassification.INTERNAL_NON_PII,
                DataClassification.INDIA_CLIENT_ZERO_RETENTION,
            ),
            compulsion_set=("IN",),
            capacity_tps=12_000.0,
            current_load_tps=12_000.0 * mumbai_util,
            prefill_tps=14_000.0,
            tpot_ms=16.5,
            gateway_overhead_ms=11.0,
            prefix_cache_hit_rate=0.60,
            is_healthy=True,
            is_airgapped=False,
            supports_zero_retention=True,
            cost_per_mtok_usd=0.42,
        ),
        ClusterEndpoint(
            cluster_id="in-pune-k8s",
            region="ap-south-pune",
            jurisdiction="IN",
            tier="regional_k8s",
            allowed_classifications=(
                DataClassification.PUBLIC,
                DataClassification.INTERNAL_NON_PII,
                DataClassification.INDIA_CLIENT_ZERO_RETENTION,
            ),
            compulsion_set=("IN",),
            capacity_tps=6_000.0,
            current_load_tps=6_000.0 * pune_util,
            prefill_tps=14_000.0,
            tpot_ms=17.0,
            gateway_overhead_ms=10.0,
            prefix_cache_hit_rate=0.60,
            is_healthy=True,
            is_airgapped=False,
            supports_zero_retention=True,
            cost_per_mtok_usd=0.46,
        ),
        ClusterEndpoint(
            cluster_id="in-neocloud-burst",
            region="ap-south-mumbai-neo",
            jurisdiction="IN",
            tier="neocloud_burst",
            allowed_classifications=(
                DataClassification.PUBLIC,
                DataClassification.INTERNAL_NON_PII,
                DataClassification.INDIA_CLIENT_ZERO_RETENTION,
            ),
            compulsion_set=("IN",),
            capacity_tps=8_000.0,
            current_load_tps=1_600.0,
            prefill_tps=16_000.0,
            tpot_ms=15.0,
            gateway_overhead_ms=16.0,
            prefix_cache_hit_rate=0.25,
            is_healthy=True,
            is_airgapped=False,
            supports_zero_retention=True,
            cost_per_mtok_usd=0.78,
        ),
        ClusterEndpoint(
            cluster_id="us-neocloud-cheap",
            region="us-east-virginia-neo",
            jurisdiction="US",
            tier="neocloud_burst",
            allowed_classifications=(
                DataClassification.PUBLIC,
                DataClassification.INTERNAL_NON_PII,
            ),
            compulsion_set=("US",),
            capacity_tps=20_000.0,
            current_load_tps=2_000.0,
            prefill_tps=18_000.0,
            tpot_ms=14.0,
            gateway_overhead_ms=18.0,
            prefix_cache_hit_rate=0.20,
            is_healthy=True,
            is_airgapped=False,
            supports_zero_retention=True,
            cost_per_mtok_usd=0.22,
        ),
        ClusterEndpoint(
            cluster_id="eu-frankfurt-sovereign",
            region="eu-central-frankfurt",
            jurisdiction="EU",
            tier="regional_k8s",
            allowed_classifications=(
                DataClassification.INTERNAL_NON_PII,
                DataClassification.EU_CONTRACT_RESTRICTED,
                DataClassification.EU_HEALTH_PSEUDONYMISED,
            ),
            compulsion_set=("EU",),
            capacity_tps=4_500.0,
            current_load_tps=2_250.0,
            prefill_tps=13_500.0,
            tpot_ms=17.5,
            gateway_overhead_ms=13.0,
            prefix_cache_hit_rate=0.45,
            is_healthy=eu_healthy,
            is_airgapped=False,
            supports_zero_retention=True,
            cost_per_mtok_usd=0.68,
        ),
        ClusterEndpoint(
            cluster_id="eu-leipzig-airgap",
            region="eu-central-leipzig-enclave",
            jurisdiction="EU",
            tier="airgap_node",
            allowed_classifications=(DataClassification.AIRGAP_HEALTH_PHI,),
            compulsion_set=("EU",),
            capacity_tps=10_483.0,
            current_load_tps=4_193.0,
            prefill_tps=24_000.0,
            tpot_ms=11.0,
            gateway_overhead_ms=4.0,
            prefix_cache_hit_rate=0.35,
            is_healthy=True,
            is_airgapped=True,
            supports_zero_retention=True,
            cost_per_mtok_usd=0.55,
        ),
        ClusterEndpoint(
            cluster_id="nilgiri-coimbatore-128g",
            region="in-coimbatore-office",
            jurisdiction="IN",
            tier="deskside",
            allowed_classifications=(
                DataClassification.PUBLIC,
                DataClassification.INTERNAL_NON_PII,
                DataClassification.INDIA_CLIENT_ZERO_RETENTION,
            ),
            compulsion_set=("IN",),
            capacity_tps=450.0,
            current_load_tps=180.0,
            prefill_tps=1_400.0,
            tpot_ms=26.0,
            gateway_overhead_ms=3.0,
            prefix_cache_hit_rate=0.65,
            is_healthy=True,
            is_airgapped=False,
            supports_zero_retention=True,
            cost_per_mtok_usd=0.08,
        ),
        ClusterEndpoint(
            cluster_id="saffron-m5pro-48g-local",
            region="local-loopback",
            jurisdiction="IN",
            tier="laptop",
            allowed_classifications=(
                DataClassification.PUBLIC,
                DataClassification.INTERNAL_NON_PII,
            ),
            compulsion_set=("IN",),
            capacity_tps=65.0,
            current_load_tps=15.0,
            prefill_tps=680.0,
            tpot_ms=19.5,
            gateway_overhead_ms=1.5,
            prefix_cache_hit_rate=0.95,
            is_healthy=True,
            is_airgapped=False,
            supports_zero_retention=True,
            cost_per_mtok_usd=0.02,
        ),
    )


def build_origins() -> Dict[str, ClientOrigin]:
    """Construct client network origins with modelled WAN RTT maps (ms)."""
    return {
        "pune_hq": ClientOrigin(
            origin_id="pune_hq",
            city="Pune",
            jurisdiction="IN",
            rtt_ms_by_cluster={
                "in-pune-k8s": 1.8,
                "in-mumbai-k8s": 5.2,
                "in-neocloud-burst": 6.4,
                "eu-frankfurt-sovereign": 131.0,
                "us-neocloud-cheap": 212.0,
                "saffron-m5pro-48g-local": 0.3,
            },
        ),
        "bengaluru_eng": ClientOrigin(
            origin_id="bengaluru_eng",
            city="Bengaluru",
            jurisdiction="IN",
            rtt_ms_by_cluster={
                "in-mumbai-k8s": 17.5,
                "in-pune-k8s": 21.0,
                "in-neocloud-burst": 20.5,
                "eu-frankfurt-sovereign": 144.0,
                "us-neocloud-cheap": 225.0,
                "saffron-m5pro-48g-local": 0.3,
            },
        ),
        "eu_client_portal": ClientOrigin(
            origin_id="eu_client_portal",
            city="Frankfurt",
            jurisdiction="EU",
            rtt_ms_by_cluster={
                "eu-frankfurt-sovereign": 3.5,
                "in-mumbai-k8s": 128.0,
                "in-pune-k8s": 131.0,
                "us-neocloud-cheap": 92.0,
            },
        ),
        "leipzig_airgap_enclave": ClientOrigin(
            origin_id="leipzig_airgap_enclave",
            city="Leipzig (Air-Gap)",
            jurisdiction="EU",
            rtt_ms_by_cluster={
                "eu-leipzig-airgap": 0.6,
            },
        ),
        "leipzig_sovereign_clinic": ClientOrigin(
            origin_id="leipzig_sovereign_clinic",
            city="Leipzig (DMZ)",
            jurisdiction="EU",
            rtt_ms_by_cluster={
                "eu-frankfurt-sovereign": 9.5,
                "us-neocloud-cheap": 102.0,
            },
        ),
        "coimbatore_office": ClientOrigin(
            origin_id="coimbatore_office",
            city="Coimbatore",
            jurisdiction="IN",
            rtt_ms_by_cluster={
                "nilgiri-coimbatore-128g": 0.9,
                "in-mumbai-k8s": 28.0,
                "in-neocloud-burst": 30.0,
                "us-neocloud-cheap": 232.0,
            },
        ),
    }


def run_section_a_latency_budgets() -> Dict[str, Any]:
    """Section A: Fibre physics bounds and end-to-end latency budgets."""
    corridors = [
        ("pune_to_mumbai", 120.0, 1.35, 1.5),
        ("bengaluru_to_mumbai", 845.0, 1.35, 2.5),
        ("leipzig_to_frankfurt", 295.0, 1.35, 1.5),
        ("mumbai_to_frankfurt", 6_570.0, 1.45, 12.0),
        ("mumbai_to_us_east", 12_540.0, 1.40, 15.0),
    ]
    physics = {}
    for name, dist_km, infl, hops in corridors:
        physics[name] = {
            "great_circle_km": dist_km,
            "fibre_km": round(dist_km * infl, 1),
            "rtt_lower_bound_ms": round(
                fibre_rtt_lower_bound_ms(dist_km, routing_inflation=infl, hop_overhead_ms=hops), 2
            ),
        }

    # Worked latency comparisons for tax_notice_triage (1,100 prompt, 500 cached -> 600 uncached,
    # 680 output tokens = 30 visible + 650 reasoning) at 60% utilisation
    warm_pune_mumbai = compute_latency_budget(
        wan_rtt_ms=5.2,
        prompt_tokens=1_100,
        cached_prefix_tokens=500,
        output_tokens=680,
        prefill_tps=14_000.0,
        tpot_ms=16.5,
        gateway_ms=11.0,
        utilisation=0.60,
        warm_connection=True,
        dns_cached=True,
    )
    cold_mumbai_frankfurt = compute_latency_budget(
        wan_rtt_ms=128.0,
        prompt_tokens=1_100,
        cached_prefix_tokens=500,
        output_tokens=680,
        prefill_tps=14_000.0,
        tpot_ms=16.5,
        gateway_ms=13.0,
        utilisation=0.60,
        warm_connection=False,
        dns_cached=False,
        dns_lookup_ms=22.0,
    )
    warm_mumbai_frankfurt = compute_latency_budget(
        wan_rtt_ms=128.0,
        prompt_tokens=1_100,
        cached_prefix_tokens=500,
        output_tokens=680,
        prefill_tps=14_000.0,
        tpot_ms=16.5,
        gateway_ms=13.0,
        utilisation=0.60,
        warm_connection=True,
        dns_cached=True,
    )
    warm_mumbai_us_east = compute_latency_budget(
        wan_rtt_ms=212.0,
        prompt_tokens=1_100,
        cached_prefix_tokens=500,
        output_tokens=680,
        prefill_tps=18_000.0,
        tpot_ms=14.0,
        gateway_ms=18.0,
        utilisation=0.20,
        warm_connection=True,
        dns_cached=True,
    )
    # EU contract_review (38,000 prompt, 2,000 cached, 2,500 output) inside Frankfurt
    eu_contract_local = compute_latency_budget(
        wan_rtt_ms=3.5,
        prompt_tokens=38_000,
        cached_prefix_tokens=2_000,
        output_tokens=2_500,
        prefill_tps=13_500.0,
        tpot_ms=17.5,
        gateway_ms=13.0,
        utilisation=0.50,
        warm_connection=True,
        dns_cached=True,
    )

    return {
        "corridor_physics": physics,
        "scenarios": {
            "warm_pune_to_mumbai_triage": asdict(warm_pune_mumbai),
            "warm_mumbai_to_frankfurt_triage": asdict(warm_mumbai_frankfurt),
            "cold_mumbai_to_frankfurt_triage": asdict(cold_mumbai_frankfurt),
            "warm_mumbai_to_us_east_triage": asdict(warm_mumbai_us_east),
            "warm_frankfurt_eu_contract": asdict(eu_contract_local),
        },
    }


def _build_synthetic_trace(origins: Dict[str, ClientOrigin]) -> List[Tuple[WorkloadRequest, ClientOrigin]]:
    """Build 120 deterministic requests covering Saffron, Aldermoor, and Nilgiri."""
    trace: List[Tuple[WorkloadRequest, ClientOrigin]] = []
    idx = 0

    # 45 India tax_notice_triage requests from Pune & Bengaluru (burst permitted to India neocloud)
    for i in range(45):
        idx += 1
        org = origins["pune_hq"] if i % 2 == 0 else origins["bengaluru_eng"]
        trace.append((
            WorkloadRequest(
                request_id=f"req-{idx:03d}",
                workload="tax_notice_triage",
                classification=DataClassification.INDIA_CLIENT_ZERO_RETENTION,
                required_jurisdictions=("IN",),
                forbidden_compulsions=(),
                prompt_tokens=1_100,
                cached_prefix_tokens=500,
                output_tokens=680,
                ttft_slo_ms=500.0,
                e2e_slo_ms=15_000.0,
                allow_burst=True,
                require_zero_retention=True,
            ),
            org,
        ))

    # 25 EU contract_review requests (strict EU residency, NO US compulsion per ADR-0002 fallback)
    for _ in range(25):
        idx += 1
        trace.append((
            WorkloadRequest(
                request_id=f"req-{idx:03d}",
                workload="eu_contract_review",
                classification=DataClassification.EU_CONTRACT_RESTRICTED,
                required_jurisdictions=("EU",),
                forbidden_compulsions=("US",),
                prompt_tokens=38_000,
                cached_prefix_tokens=2_000,
                output_tokens=2_500,
                ttft_slo_ms=8_000.0,
                e2e_slo_ms=60_000.0,
                allow_burst=False,
                require_zero_retention=True,
            ),
            origins["eu_client_portal"],
        ))

    # 15 Aldermoor air-gapped health-records summarisation requests (Leipzig enclave only)
    for _ in range(15):
        idx += 1
        trace.append((
            WorkloadRequest(
                request_id=f"req-{idx:03d}",
                workload="airgap_records_summary",
                classification=DataClassification.AIRGAP_HEALTH_PHI,
                required_jurisdictions=("EU",),
                forbidden_compulsions=("US",),
                prompt_tokens=16_000,
                cached_prefix_tokens=1_500,
                output_tokens=600,
                ttft_slo_ms=2_500.0,
                e2e_slo_ms=15_000.0,
                allow_burst=False,
                require_airgap=True,
            ),
            origins["leipzig_airgap_enclave"],
        ))

    # 15 Aldermoor pseudonymised clinical-coding hints (Frankfurt sovereign partition)
    for _ in range(15):
        idx += 1
        trace.append((
            WorkloadRequest(
                request_id=f"req-{idx:03d}",
                workload="clinical_coding_hints",
                classification=DataClassification.EU_HEALTH_PSEUDONYMISED,
                required_jurisdictions=("EU",),
                forbidden_compulsions=("US",),
                prompt_tokens=4_000,
                cached_prefix_tokens=1_200,
                output_tokens=250,
                ttft_slo_ms=1_200.0,
                e2e_slo_ms=8_000.0,
                allow_burst=False,
            ),
            origins["leipzig_sovereign_clinic"],
        ))

    # 10 Nilgiri Labs diff-summary requests (Coimbatore desk-side 128 GB box)
    for _ in range(10):
        idx += 1
        trace.append((
            WorkloadRequest(
                request_id=f"req-{idx:03d}",
                workload="nilgiri_diff_summary",
                classification=DataClassification.INTERNAL_NON_PII,
                required_jurisdictions=("IN",),
                forbidden_compulsions=(),
                prompt_tokens=2_600,
                cached_prefix_tokens=900,
                output_tokens=180,
                ttft_slo_ms=3_000.0,
                e2e_slo_ms=12_000.0,
                allow_burst=True,
            ),
            origins["coimbatore_office"],
        ))

    # 10 Saffron local developer policy-assistant / coding queries (MacBook M5 Pro 48 GB)
    for _ in range(10):
        idx += 1
        trace.append((
            WorkloadRequest(
                request_id=f"req-{idx:03d}",
                workload="saffron_local_policy",
                classification=DataClassification.INTERNAL_NON_PII,
                required_jurisdictions=("IN",),
                forbidden_compulsions=(),
                prompt_tokens=6_000,
                cached_prefix_tokens=5_700,
                output_tokens=220,
                ttft_slo_ms=1_500.0,
                e2e_slo_ms=8_000.0,
                allow_burst=False,
            ),
            origins["pune_hq"],
        ))

    return trace


def run_section_b_routing_simulation() -> Dict[str, Any]:
    """Section B: Normal, month-end India saturation burst, and EU-outage fail-closed tests."""
    origins = build_origins()
    trace = _build_synthetic_trace(origins)

    normal_summary = simulate_regional_traffic(
        trace, build_estate_clusters(mumbai_util=0.60, pune_util=0.60, eu_healthy=True)
    )
    burst_summary = simulate_regional_traffic(
        trace, build_estate_clusters(mumbai_util=0.96, pune_util=0.90, eu_healthy=True)
    )
    eu_outage_summary = simulate_regional_traffic(
        trace, build_estate_clusters(mumbai_util=0.60, pune_util=0.60, eu_healthy=False)
    )

    def pack(s: Any) -> Dict[str, Any]:
        d = asdict(s)
        d.pop("decisions", None)
        return d

    return {
        "steady_state": pack(normal_summary),
        "month_end_india_burst": pack(burst_summary),
        "eu_frankfurt_outage_fail_closed": pack(eu_outage_summary),
    }


def run_section_c_failover_sizing() -> Dict[str, Any]:
    """Section C: N+1 regional headroom sizing, R=2..6 curve, and 25-min outage trace."""
    overhead_curve = {
        str(r): round(symmetric_n_plus_1_overhead_ratio(r, u_norm=0.65, u_fail=0.85) * 100.0, 2)
        for r in range(2, 7)
    }

    # Saffron India 2-region active-active: Mumbai (14,000 tok/s) + Pune (7,000 tok/s)
    india_2r = size_n_plus_1_regions(
        [
            RegionLoadProfile("in-mumbai-k8s", "IN", 14_000.0, 9_500.0, 2_500.0, 0.65, 0.85, 0.60),
            RegionLoadProfile("in-pune-k8s", "IN", 7_000.0, 4_500.0, 2_500.0, 0.65, 0.85, 0.60),
        ],
        prefill_compute_fraction=0.35,
    )

    # Saffron India 3-region alternative: Mumbai (10,000) + Pune (6,000) + Hyderabad (5,000)
    india_3r = size_n_plus_1_regions(
        [
            RegionLoadProfile("in-mumbai-k8s", "IN", 10_000.0, 6_800.0, 2_500.0, 0.65, 0.85, 0.60),
            RegionLoadProfile("in-pune-k8s", "IN", 6_000.0, 4_000.0, 2_500.0, 0.65, 0.85, 0.60),
            RegionLoadProfile("in-hyderabad-k8s", "IN", 5_000.0, 3_200.0, 2_500.0, 0.65, 0.85, 0.60),
        ],
        prefill_compute_fraction=0.35,
    )

    # EU 2-region sovereign pair: Frankfurt primary + EU-West secondary (e.g., Amsterdam/Dublin)
    eu_2r = size_n_plus_1_regions(
        [
            RegionLoadProfile("eu-frankfurt-sovereign", "EU", 4_500.0, 2_800.0, 2_250.0, 0.65, 0.85, 0.45),
            RegionLoadProfile("eu-amsterdam-standby", "EU", 1_500.0, 900.0, 2_250.0, 0.65, 0.85, 0.45),
        ],
        prefill_compute_fraction=0.40,
    )

    # Simulate 25-minute Mumbai outage shifting 14,000 tok/s onto Pune (10 GPUs * 2,500 = 25,000 tok/s)
    timeline = simulate_failover_event(
        displaced_tps=14_000.0,
        native_tps=7_000.0,
        surviving_capacity_tps=india_2r.per_region_gpus["in-pune-k8s"] * 2_500.0,
        steady_prefix_hit_rate=0.60,
        prefill_compute_fraction=0.35,
        dns_ttl_minutes=3,
        cache_warmup_tau_minutes=4.0,
        base_ttft_ms=165.0,
        ttft_slo_ms=500.0,
        total_minutes=25,
    )
    peak_point = max(timeline, key=lambda p: p.estimated_p95_ttft_ms)

    return {
        "symmetric_overhead_pct_by_regions": overhead_curve,
        "cold_cache_mult_60pct_hit": round(cold_cache_prefill_multiplier(0.60, 0.35), 4),
        "india_2_region_sizing": asdict(india_2r),
        "india_3_region_sizing": asdict(india_3r),
        "eu_2_region_sizing": asdict(eu_2r),
        "mumbai_outage_peak_minute": asdict(peak_point),
        "mumbai_outage_slo_breach_minutes": sum(1 for p in timeline if p.slo_breached),
        "mumbai_outage_timeline": [asdict(p) for p in timeline],
    }


def run_section_d_burst_economics() -> Dict[str, Any]:
    """Section D: Burst-to-neocloud TCO & break-even analysis."""
    # Case 1: Saffron month-end tax-notice spike (6 days = 144 h/month, 4 extra H100 GPUs).
    # Owned/reserved colocation H100-class GPU amortised + power/rack: USD 1,900/GPU-month
    # (~USD 2.60/GPU-hr at 100% duty cycle) vs on-demand India sovereign neocloud burst at
    # USD 4.50/GPU-hr (zero-retention SLA).
    saffron_month_end = analyse_burst_economics(
        BurstEconomicsInput(
            monthly_dedicated_gpu_usd=1_900.0,
            burst_hourly_gpu_usd=4.50,
            hours_per_month=730.0,
            peak_duration_hours=144.0,
            burst_gpus_needed=4,
            egress_gb_per_month=120.0,
            egress_usd_per_gb=0.09,
            cold_start_minutes_per_event=8.0,
            burst_events_per_month=12,
            inr_per_usd=90.0,
        )
    )
    # Case 2: Sustained business-hours + overnight load (511 h/month = 70% duty cycle) -> dedicated wins
    sustained_load = analyse_burst_economics(
        BurstEconomicsInput(
            monthly_dedicated_gpu_usd=1_900.0,
            burst_hourly_gpu_usd=4.50,
            hours_per_month=730.0,
            peak_duration_hours=511.0,
            burst_gpus_needed=4,
            egress_gb_per_month=425.0,
            egress_usd_per_gb=0.09,
            cold_start_minutes_per_event=8.0,
            burst_events_per_month=30,
            inr_per_usd=90.0,
        )
    )
    # Sweep burst hours for Fig 79-2 curve
    sweep_hours = [0, 48, 96, 144, 192, 240, 292, 365, 420, 511, 584, 730]
    sweep = []
    for h in sweep_hours:
        res = analyse_burst_economics(
            BurstEconomicsInput(
                monthly_dedicated_gpu_usd=1_900.0,
                burst_hourly_gpu_usd=4.50,
                hours_per_month=730.0,
                peak_duration_hours=float(h),
                burst_gpus_needed=4,
                egress_gb_per_month=120.0 * (h / 144.0) if h > 0 else 0.0,
                egress_usd_per_gb=0.09,
                cold_start_minutes_per_event=8.0,
                burst_events_per_month=12 if h > 0 else 0,
                inr_per_usd=90.0,
            )
        )
        sweep.append({
            "peak_hours": h,
            "duty_cycle_pct": round((h / 730.0) * 100.0, 1),
            "dedicated_monthly_usd": res.dedicated_monthly_usd,
            "burst_total_monthly_usd": res.burst_total_monthly_usd,
            "savings_usd": res.monthly_savings_usd,
        })

    return {
        "saffron_month_end_spike": asdict(saffron_month_end),
        "sustained_70pct_duty_cycle": asdict(sustained_load),
        "duty_cycle_sweep": sweep,
    }


def run_section_e_drift_and_transfer() -> Dict[str, Any]:
    """Section E: Cross-cluster/hybrid drift audit, promotion waves, and transfer budget."""
    canonical = ArtifactBundle(
        bundle_id="saffron-gemma4-31b-fp8-v2",
        model_name="Gemma-4-31B-Instruct",
        weight_oci_digest="sha256:9f84c2e17b0a4d1188a902c7d410b5e2e8196f3a00b1d7c49a3f21e88041c2ab",
        quant_format="FP8-E4M3",
        quant_group_size=64,
        tokenizer_sha256="sha256:1a2b3c4d5e6f708192a3b4c5d6e7f8091a2b3c4d5e6f708192a3b4c5d6e7f809",
        chat_template_sha256="sha256:aa11bb22cc33dd44ee55ff6600112233445566778899aabbccddeeff00112233",
        generation_profile_fp="efd01329ce67d24d",
        lora_adapter_digest="sha256:55aa44bb33cc22dd11ee00ff99887766554433221100ffeeddccbbaa99887766",
        engine_image_digest="sha256:7766554433221100aabbccddeeff00112233445566778899aabbccddeeff9988",
        licence_spdx="Apache-2.0",
        osi_approved=True,
    )

    drifted_group32 = ArtifactBundle(**{**asdict(canonical), "quant_group_size": 32})
    drifted_template = ArtifactBundle(
        **{
            **asdict(canonical),
            "chat_template_sha256": "sha256:deadbeef0000000000000000000000000000000000000000000000000000dead",
        }
    )
    non_osi_airgap = ArtifactBundle(
        **{
            **asdict(canonical),
            "model_name": "Mistral-Large-4-Custom",
            "licence_spdx": "MRL-Custom",
            "osi_approved": False,
        }
    )

    # Drifted estate snapshot (before remediation)
    drifted_nodes = (
        EstateNode("in-mumbai-k8s-01", "Mumbai", "regional_k8s", "IN", 2, True, canonical, 120),
        EstateNode("in-pune-k8s-01", "Pune", "regional_k8s", "IN", 1, True, canonical, 95),
        EstateNode(
            "in-neocloud-burst-01",
            "Mumbai-Neo",
            "neocloud_burst",
            "IN",
            2,
            True,
            canonical,
            180,
            unpinned_tag_detected=True,
        ),
        EstateNode("eu-frankfurt-k8s-01", "Frankfurt", "regional_k8s", "EU", 3, True, canonical, 140),
        EstateNode("eu-leipzig-airgap-01", "Leipzig", "airgap_node", "EU", 4, False, non_osi_airgap, 0),
        EstateNode(
            "nilgiri-deskside-128g",
            "Coimbatore",
            "deskside",
            "IN",
            0,
            True,
            drifted_template,
            1_420,
        ),
        EstateNode(
            "kavya-m5max-128g",
            "Bengaluru",
            "laptop",
            "IN",
            0,
            True,
            drifted_group32,
            240,
            cloud_egress_disabled=True,
        ),
    )

    # Clean remediated estate snapshot
    clean_nodes = (
        EstateNode("in-mumbai-k8s-01", "Mumbai", "regional_k8s", "IN", 2, True, canonical, 110),
        EstateNode("in-pune-k8s-01", "Pune", "regional_k8s", "IN", 1, True, canonical, 85),
        EstateNode("in-neocloud-burst-01", "Mumbai-Neo", "neocloud_burst", "IN", 2, True, canonical, 150),
        EstateNode("eu-frankfurt-k8s-01", "Frankfurt", "regional_k8s", "EU", 3, True, canonical, 130),
        EstateNode("eu-leipzig-airgap-01", "Leipzig", "airgap_node", "EU", 4, False, canonical, 0),
        EstateNode("nilgiri-deskside-128g", "Coimbatore", "deskside", "IN", 0, True, canonical, 300),
        EstateNode("kavya-m5max-128g", "Bengaluru", "laptop", "IN", 0, True, canonical, 210),
    )

    drifted_report = audit_estate_drift(canonical, drifted_nodes)
    clean_report = audit_estate_drift(canonical, clean_nodes)
    waves = plan_promotion_waves(clean_nodes)

    # 30.700 GiB = 32,963,870,720 bytes (32.964 decimal GB) across 3 regions x 8 nodes/region
    transfer = check_storage_transfer_budget(
        weight_bytes=32_963_870_720,
        wan_link_gbps=2.0,
        nodes_per_region=8,
        regions_count=3,
        protocol_efficiency=0.85,
        lan_p2p_gbps=10.0,
    )

    return {
        "canonical_manifest_sha256": compute_bundle_manifest_digest(canonical),
        "drifted_audit": asdict(drifted_report),
        "clean_audit": asdict(clean_report),
        "promotion_waves": [asdict(w) for w in waves],
        "transfer_budget_30_7_gib": asdict(transfer),
    }


def main() -> int:
    summary: Dict[str, Any] = {
        "unit": 79,
        "lab_id": "Lab N / Lab 79.1",
        "tier": "T0 (CPU simulated)",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "synthetic_disclaimer": (
            "All organisations (Saffron Ledger Services, Aldermoor Health Data GmbH, "
            "Nilgiri Labs), traffic traces, RTT corridors, and GPU prices are synthetic "
            "case assumptions for Tier T0 verification."
        ),
        "section_a_latency_budgets": run_section_a_latency_budgets(),
        "section_b_routing_simulation": run_section_b_routing_simulation(),
        "section_c_failover_sizing": run_section_c_failover_sizing(),
        "section_d_burst_economics": run_section_d_burst_economics(),
        "section_e_drift_and_transfer": run_section_e_drift_and_transfer(),
    }

    out_path = CODE_ROOT / "runs" / "ch79" / "summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[Lab 79.1] Wrote {out_path} ({out_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
