"""Reference Architecture 20 — 12-Month Saffron Ledger Workload-by-Workload P&L Reconciler.

All figures for Saffron Ledger Services, Nilgiri Labs, and Aldermoor Health Data GmbH are
synthetic and fictional, reconciled against the Chapter 1 baseline ledger
(04-code/runs/ch01/summary.json: USD 68,376.50/month in October 2026 at INR 90/USD).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

# Planning and unit constants (decimal GB vs binary GiB kept explicit throughout)
INR_PER_USD: float = 90.0
INR_PER_LAKH: float = 100_000.0
INR_PER_CRORE: float = 10_000_000.0
HOURS_PER_MONTH: float = 730.0
BYTES_PER_GB: int = 1_000_000_000
BYTES_PER_GIB: int = 1_073_741_824

# Saffron Ledger baseline facts (reconciled to 04-code/runs/ch01/summary.json)
OCT_2026_SEVEN_WORKLOAD_USD: float = 68_376.50
OCT_2026_TOKEN_USD: float = 66_216.50
OCT_2026_AUDIO_USD: float = 2_160.00
STEADY_STATE_FTES: float = 4.5
FTE_FULLY_LOADED_MONTHLY_USD: float = 3_200.0  # Blended 1 Staff + 2 Senior + 1.5 Mid India loaded
AMORTISATION_MONTHS: int = 36

# Year-1 monthly FTE ramp (Nov 2026 = M1 .. Oct 2027 = M12)
YEAR1_FTE_RAMP: tuple[float, ...] = (
    1.5, 2.5, 3.5, 4.0, 4.5, 4.5, 4.5, 4.5, 4.5, 4.5, 4.5, 4.5
)

# Monthly organic volume growth (+1.2%/month) + Indian tax/audit seasonal multipliers (M5 Mar close, M11 Sep ITR/audit)
YEAR1_MONTHLY_GROWTH_RATE: float = 0.012
YEAR1_SEASONAL_FACTORS: tuple[float, ...] = (
    1.00, 1.00, 1.02, 1.00, 1.12, 0.98, 1.00, 1.00, 1.04, 1.02, 1.10, 1.02
)

MONTH_LABELS: tuple[str, ...] = (
    "M01 (Nov 26)",
    "M02 (Dec 26)",
    "M03 (Jan 27)",
    "M04 (Feb 27)",
    "M05 (Mar 27)",
    "M06 (Apr 27)",
    "M07 (May 27)",
    "M08 (Jun 27)",
    "M09 (Jul 27)",
    "M10 (Aug 27)",
    "M11 (Sep 27)",
    "M12 (Oct 27)",
)


@dataclass(frozen=True)
class WorkloadPnlSpec:
    """One enterprise AI workload in Saffron Ledger's Year-1 portfolio."""

    name: str
    display_name: str
    disposition: str  # SELF_HOSTED_DEDICATED, SELF_HOSTED_SHARED_MULTILORA, SELF_HOSTED_BATCH, HYBRID_LOCAL_M5_PLUS_API, RETAINED_COMMERCIAL_API
    oct_2026_api_usd: float  # Baseline Oct 2026 monthly spend (0.0 if launched later)
    steady_counterfactual_api_usd: float  # Flat-volume monthly counterfactual API spend once active
    audio_component_usd: float  # Non-token audio transcription component within counterfactual
    active_from_month: int  # 1-indexed month workload begins production traffic
    cutover_month: int | None  # 1-indexed month moved to target Ref Arch 20 state (None if retained)
    ramp_months: int  # Months of progressive traffic shift (1 = instant cutover)
    monthly_tokens_millions: float  # Total billed+generated Mtok/month at flat baseline
    retained_api_fraction: float  # Fraction of counterfactual LLM API spend retained in steady state
    serverless_burst_usd: float  # Steady-state monthly serverless open-weight burst overflow
    standby_insurance_usd: float  # Steady-state monthly sovereignty standby cost (e.g., ADR-0002)
    direct_gpu_alloc_usd: float  # Allocated steady-state GPU rent from Pune/Mumbai K8s pool
    direct_infra_alloc_usd: float  # Allocated networking, storage, RAG CPU, or laptop amortisation
    peak_to_mean_ratio: float
    daily_cv: float
    error_cost_usd: float
    serving_tier_summary: str
    economic_rationale: str


@dataclass(frozen=True)
class FleetLineItem:
    """Physical or cloud infrastructure component in Reference Architecture 20."""

    component_id: str
    category: str  # gpu_compute, networking_gateway, storage_audit, local_m5_fleet
    description: str
    quantity: int
    unit_vram_gb: float  # Decimal GB (0 if CPU/network/storage)
    unit_vram_gib: float  # Binary GiB (0 if CPU/network/storage)
    hourly_rate_usd: float  # 0 if flat monthly amortisation
    monthly_steady_usd: float
    active_from_month: int
    mean_utilisation_pct: float
    peak_utilisation_pct: float


@dataclass(frozen=True)
class NonRecurringEvent:
    """One-time migration expenditure or failed-experiment write-off during Year 1."""

    event_id: str
    month: int
    category: str  # migration_setup, failed_experiment
    workload: str
    title: str
    amount_usd: float
    root_cause_or_purpose: str
    framework_lesson: str


@dataclass(frozen=True)
class FrameworkAuditRow:
    """Year-end audit mapping each of Frameworks 1-12 onto Reference Architecture 20."""

    framework_number: int
    name: str
    primary_chapter: str
    saffron_year1_decision: str
    quantified_impact_usd_annual: float
    audit_status: str


def usd_to_inr_lakh(usd: float, fx: float = INR_PER_USD) -> float:
    """Convert USD to Indian rupees in lakhs (1 lakh = 100,000 INR)."""
    return round((usd * fx) / INR_PER_LAKH, 2)


def usd_to_inr_crore(usd: float, fx: float = INR_PER_USD) -> float:
    """Convert USD to Indian rupees in crores (1 crore = 10,000,000 INR)."""
    return round((usd * fx) / INR_PER_CRORE, 3)


def default_saffron_workloads() -> list[WorkloadPnlSpec]:
    """Return all eight enterprise workloads in Saffron Ledger's Year-1 reconciliation.

    The first seven sum to exactly USD 68,376.50/month (reconciling 04-code/runs/ch01/summary.json).
    The eighth (executive_research) launches in Month 4 (Feb 2027) at USD 3,623.50/month
    counterfactual API spend, yielding a flat-volume 8-workload baseline of USD 72,000.00/month.
    """
    return [
        WorkloadPnlSpec(
            name="knowledge_assistant",
            display_name="Enterprise Knowledge Assistant (Citation RAG)",
            disposition="SELF_HOSTED_DEDICATED",
            oct_2026_api_usd=27_739.00,
            steady_counterfactual_api_usd=27_739.00,
            audio_component_usd=0.0,
            active_from_month=1,
            cutover_month=4,
            ramp_months=2,
            monthly_tokens_millions=2_066.4,
            retained_api_fraction=0.06,  # 6% confidence-cascade to frontier API
            serverless_burst_usd=0.0,
            standby_insurance_usd=0.0,
            direct_gpu_alloc_usd=3_431.00,  # Pool A: 2x H100 80 GB active-active
            direct_infra_alloc_usd=1_325.00,  # Qdrant/pgvector, Redis semantic cache, AI Gateway slice
            peak_to_mean_ratio=2.60,
            daily_cv=0.049,
            error_cost_usd=18.0,
            serving_tier_summary="2x H100 80 GB FP8 (Pune/Mumbai K8s) + Hybrid RAG + 6% frontier cascade",
            economic_rationale=(
                "High steady weekday volume (40.6% of Oct 2026 bill) with 800 hidden reasoning "
                "tokens billed at USD 50/Mtok; dedicated FP8 pool + semantic cache cuts direct "
                "variable spend by 76.9% while escalating only the hardest 6% of multi-jurisdiction queries."
            ),
        ),
        WorkloadPnlSpec(
            name="coding_assistant",
            display_name="Engineering Coding Assistant (45 Engineers)",
            disposition="HYBRID_LOCAL_M5_PLUS_API",
            oct_2026_api_usd=22_776.25,
            steady_counterfactual_api_usd=22_776.25,
            audio_component_usd=0.0,
            active_from_month=1,
            cutover_month=2,
            ramp_months=3,
            monthly_tokens_millions=4_610.0,
            retained_api_fraction=0.28,  # 72% absorbed locally on M5 laptops; 28% hard refactors on frontier API
            serverless_burst_usd=0.0,
            standby_insurance_usd=0.0,
            direct_gpu_alloc_usd=0.0,
            direct_infra_alloc_usd=900.00,  # Incremental M5 RAM/Max pilot amortisation + model-lock distribution
            peak_to_mean_ratio=2.40,
            daily_cv=0.192,
            error_cost_usd=12.0,
            serving_tier_summary="40x MacBook Pro M5 Pro 48 GB + 5x M5 Max 128 GB (72% local) + 28% frontier API",
            economic_rationale=(
                "Exploits unified-memory laptops already in the hardware refresh cycle to absorb "
                "72% of routine autocomplete, test generation, and diff-review tokens at near-zero "
                "marginal cost, while honestly keeping complex multi-file refactors on frontier APIs."
            ),
        ),
        WorkloadPnlSpec(
            name="invoice_extraction",
            display_name="Multimodal GST & Supplier Invoice Extraction",
            disposition="SELF_HOSTED_DEDICATED",
            oct_2026_api_usd=6_328.25,
            steady_counterfactual_api_usd=6_328.25,
            audio_component_usd=0.0,
            active_from_month=1,
            cutover_month=3,
            ramp_months=1,
            monthly_tokens_millions=2_569.4,
            retained_api_fraction=0.0,
            serverless_burst_usd=0.0,
            standby_insurance_usd=0.0,
            direct_gpu_alloc_usd=1_387.00,  # 2x L40S 48 GB active-active vision pool
            direct_infra_alloc_usd=445.00,  # Queue, object store, egress-gated pipeline slice
            peak_to_mean_ratio=2.10,
            daily_cv=0.050,
            error_cost_usd=0.37,
            serving_tier_summary="2x L40S 48 GB FP8 Vision (Gemma 4 31B/26B-A4B) + vLLM guided JSON",
            economic_rationale=(
                "1.2M structured vision calls/month with low weekday CV (0.050); guided JSON "
                "decoding eliminates the 6% schema-retry waste and passes 2,000-invoice golden set."
            ),
        ),
        WorkloadPnlSpec(
            name="contract_review",
            display_name="Legal Contract Review (40% EU Regulated)",
            disposition="RETAINED_COMMERCIAL_API",
            oct_2026_api_usd=4_350.00,
            steady_counterfactual_api_usd=4_350.00,
            audio_component_usd=0.0,
            active_from_month=1,
            cutover_month=None,
            ramp_months=1,
            monthly_tokens_millions=277.7,
            retained_api_fraction=1.00,
            serverless_burst_usd=0.0,
            standby_insurance_usd=260.00,  # ADR-0002 EU standby: USD 100.40 H100 drill + USD 159.60 EU API retainer
            direct_gpu_alloc_usd=0.0,
            direct_infra_alloc_usd=120.00,  # AI Gateway EU-region pinning & audit logging slice
            peak_to_mean_ratio=2.30,
            daily_cv=0.060,
            error_cost_usd=400.0,
            serving_tier_summary="100% Commercial Frontier API (EU region) + ADR-0002 4-day EU standby",
            economic_rationale=(
                "HONESTLY RETAINED ON COMMERCIAL API: break-even quality gap g* = 0.118 pp needs "
                "~2,553 lawyer-graded contracts (vs 300 budget), error cost is USD 400/clause, and "
                "6,000 calls/month leaves dedicated long-context H100s below 9% utilisation."
            ),
        ),
        WorkloadPnlSpec(
            name="tax_notice_triage",
            display_name="Tax Notice Triage & Routing (EN/HI/MR)",
            disposition="SELF_HOSTED_SHARED_MULTILORA",
            oct_2026_api_usd=3_381.00,
            steady_counterfactual_api_usd=3_381.00,
            audio_component_usd=0.0,
            active_from_month=1,
            cutover_month=2,  # ADR-0001 serverless in M2, shared K8s multi-LoRA in M6
            ramp_months=1,
            monthly_tokens_millions=712.0,
            retained_api_fraction=0.0,
            serverless_burst_usd=210.00,  # Days 25-31 2.2x filing spike overflows to managed serverless open-weight
            standby_insurance_usd=0.0,
            direct_gpu_alloc_usd=555.00,  # 40% share of 2x L40S shared multi-LoRA pool
            direct_infra_alloc_usd=165.00,  # Gateway, persona lint, golden-set telemetry
            peak_to_mean_ratio=3.80,
            daily_cv=0.431,
            error_cost_usd=3.0,
            serving_tier_summary="Shared 2x L40S Multi-LoRA (gpt-oss-20b, budget 512) + Serverless Burst (Days 25-31)",
            economic_rationale=(
                "Turning off accidental 650-token default reasoning and capping budget at 512 "
                "paired with shared multi-LoRA hosting + serverless month-end overflow avoids "
                "paying 24/7 GPU rent for a 6-day filing surge."
            ),
        ),
        WorkloadPnlSpec(
            name="meeting_summaries",
            display_name="Client & Audit Meeting ASR + Summaries",
            disposition="SELF_HOSTED_BATCH",
            oct_2026_api_usd=2_999.00,  # USD 839.00 text + USD 2,160.00 audio transcription
            steady_counterfactual_api_usd=2_999.00,
            audio_component_usd=2_160.00,
            active_from_month=1,
            cutover_month=5,
            ramp_months=1,
            monthly_tokens_millions=352.8,
            retained_api_fraction=0.0,
            serverless_burst_usd=0.0,
            standby_insurance_usd=0.0,
            direct_gpu_alloc_usd=624.00,  # Off-peak / async share of 2x L40S pool (Whisper-v3-turbo + summary LoRA)
            direct_infra_alloc_usd=185.00,  # Encrypted audio staging + 30-day purge retention
            peak_to_mean_ratio=1.80,
            daily_cv=0.048,
            error_cost_usd=4.5,
            serving_tier_summary="Batch Whisper-large-v3-turbo + Shared L40S Summary LoRA (15-min async SLA)",
            economic_rationale=(
                "6,000 audio hours/month billed USD 2,160/month in commercial ASR alone; running "
                "async batch transcription + summarisation on off-peak L40S capacity captures "
                "73% direct infrastructure savings without dedicated GPUs."
            ),
        ),
        WorkloadPnlSpec(
            name="email_drafting",
            display_name="Internal & Client Routine Email Drafting",
            disposition="SELF_HOSTED_SHARED_MULTILORA",
            oct_2026_api_usd=803.00,
            steady_counterfactual_api_usd=803.00,
            audio_component_usd=0.0,
            active_from_month=1,
            cutover_month=6,
            ramp_months=1,
            monthly_tokens_millions=349.8,
            retained_api_fraction=0.0,
            serverless_burst_usd=0.0,
            standby_insurance_usd=0.0,
            direct_gpu_alloc_usd=208.00,  # 15% co-resident multi-LoRA slice (saffron/drafter:v2)
            direct_infra_alloc_usd=85.00,  # Guardrail & audit log slice
            peak_to_mean_ratio=2.20,
            daily_cv=0.054,
            error_cost_usd=1.5,
            serving_tier_summary="Co-resident Multi-LoRA (saffron/drafter:v2) on shared L40S pool (0 dedicated GPUs)",
            economic_rationale=(
                "Standalone self-hosting would lose money violently on an USD 803/month bill; "
                "viable solely as a zero-marginal-GPU co-resident LoRA tenant riding on capacity "
                "already justified by invoice extraction and tax triage."
            ),
        ),
        WorkloadPnlSpec(
            name="executive_research",
            display_name="Executive & Partner Regulatory Deep Research",
            disposition="RETAINED_COMMERCIAL_API",
            oct_2026_api_usd=0.00,  # Launched Month 4 (Feb 2027)
            steady_counterfactual_api_usd=3_623.50,
            audio_component_usd=0.0,
            active_from_month=4,
            cutover_month=None,
            ramp_months=1,
            monthly_tokens_millions=117.4,
            retained_api_fraction=1.00,
            serverless_burst_usd=0.0,
            standby_insurance_usd=0.0,
            direct_gpu_alloc_usd=0.0,
            direct_infra_alloc_usd=125.00,  # AI Gateway DLP/egress gate & budget guardrails
            peak_to_mean_ratio=6.50,
            daily_cv=0.880,
            error_cost_usd=250.0,
            serving_tier_summary="100% Commercial Frontier API behind Saffron AI Gateway + DLP Egress Gate",
            economic_rationale=(
                "HONESTLY RETAINED ON COMMERCIAL API: extreme burstiness (PMR 6.5x, CV 0.88) "
                "before Union Budget and partner pitches means dedicated frontier-class GPUs sit "
                "85%+ idle (>USD 14,000/month vs USD 3,623.50 API); open 8B/32B models also failed "
                "blind partner review by 4.8 pp on cross-border DTAA treaty questions."
            ),
        ),
    ]


def default_ref_arch_20_fleet() -> list[FleetLineItem]:
    """Return Reference Architecture 20 hardware & platform bill of materials.

    Sums to:
      - Dedicated GPUs: USD 6,205.00/mo (2x H100 + 4x L40S)
      - Networking / Gateway / RAG CPU / Observability: USD 1,830.00/mo
      - Storage / Signed Registry / Audit Persistence: USD 620.00/mo
      - Local MacBook Pro M5 Developer Fleet Incremental Amortisation: USD 900.00/mo
      - Total Non-FTE Infrastructure: USD 9,555.00/mo
    Notice this matches sum(direct_gpu_alloc_usd) = 6,205.00 and sum(direct_infra_alloc_usd) = 3,350.00!
    """
    return [
        FleetLineItem(
            component_id="gpu-pool-a-h100",
            category="gpu_compute",
            description="Pool A: 2x H100 80 GB SXM/PCIe active-active across Mumbai/Pune AZs (1-yr reserved)",
            quantity=2,
            unit_vram_gb=80.0,
            unit_vram_gib=round((80.0 * BYTES_PER_GB) / BYTES_PER_GIB, 2),
            hourly_rate_usd=2.35,
            monthly_steady_usd=3_431.00,
            active_from_month=3,
            mean_utilisation_pct=54.0,
            peak_utilisation_pct=83.0,
        ),
        FleetLineItem(
            component_id="gpu-pool-b-l40s-vision",
            category="gpu_compute",
            description="Pool B1: 2x L40S 48 GB active-active vision extraction (1-yr reserved)",
            quantity=2,
            unit_vram_gb=48.0,
            unit_vram_gib=round((48.0 * BYTES_PER_GB) / BYTES_PER_GIB, 2),
            hourly_rate_usd=0.95,
            monthly_steady_usd=1_387.00,
            active_from_month=3,
            mean_utilisation_pct=58.0,
            peak_utilisation_pct=86.0,
        ),
        FleetLineItem(
            component_id="gpu-pool-b-l40s-shared",
            category="gpu_compute",
            description="Pool B2: 2x L40S 48 GB shared multi-LoRA (triage, email) + off-peak batch Whisper/summaries",
            quantity=2,
            unit_vram_gb=48.0,
            unit_vram_gib=round((48.0 * BYTES_PER_GB) / BYTES_PER_GIB, 2),
            hourly_rate_usd=0.95,
            monthly_steady_usd=1_387.00,
            active_from_month=5,
            mean_utilisation_pct=62.0,
            peak_utilisation_pct=88.0,
        ),
        FleetLineItem(
            component_id="k8s-gateway-rag-net",
            category="networking_gateway",
            description="HA K8s control plane, AI Gateway (Envoy/LiteLLM), DLP egress gate, Qdrant/pgvector, Redis semantic cache, Prometheus/OTel, PrivateLink",
            quantity=1,
            unit_vram_gb=0.0,
            unit_vram_gib=0.0,
            hourly_rate_usd=0.0,
            monthly_steady_usd=1_830.00,
            active_from_month=2,
            mean_utilisation_pct=48.0,
            peak_utilisation_pct=74.0,
        ),
        FleetLineItem(
            component_id="storage-registry-audit",
            category="storage_audit",
            description="NVMe local weight caches, signed OCI/S3 model registry + KMS, RAG index snapshots, immutable audit & golden-set archive",
            quantity=1,
            unit_vram_gb=0.0,
            unit_vram_gib=0.0,
            hourly_rate_usd=0.0,
            monthly_steady_usd=620.00,
            active_from_month=2,
            mean_utilisation_pct=65.0,
            peak_utilisation_pct=78.0,
        ),
        FleetLineItem(
            component_id="local-m5-dev-fleet",
            category="local_m5_fleet",
            description="Incremental 36-mo amortisation: 5x M5 Max 128 GB pilots + 40x M5 Pro 48 GB RAM delta + MDM model-lock tooling",
            quantity=45,
            unit_vram_gb=48.0,
            unit_vram_gib=round((48.0 * BYTES_PER_GB) / BYTES_PER_GIB, 2),
            hourly_rate_usd=0.0,
            monthly_steady_usd=900.00,
            active_from_month=2,
            mean_utilisation_pct=38.0,
            peak_utilisation_pct=72.0,
        ),
    ]


def default_non_recurring_events() -> list[NonRecurringEvent]:
    """Return Saffron Ledger's honest Year-1 one-time migration & failed-experiments ledger.

    Planned migration setup: USD 80,200.00
    Failed experiments write-off: USD 31,600.00
    Combined Year-1 non-recurring cash spend: USD 111,800.00 (USD 3,105.56/mo over 36 mo).
    """
    return [
        NonRecurringEvent(
            event_id="MIG-01",
            month=1,
            category="migration_setup",
            workload="platform_wide",
            title="Legal licence review (Ch 6: 27 h @ USD 300/h) & EU DPA sovereignty audit prep",
            amount_usd=14_500.00,
            root_cause_or_purpose="Clear OSI vs custom model licences and negotiate EU 30-working-day continuity addendum with Tomás Ferreira.",
            framework_lesson="Framework 3 & Ch 6 legal review prevents downstream model-pull liability.",
        ),
        NonRecurringEvent(
            event_id="MIG-02",
            month=2,
            category="migration_setup",
            workload="platform_wide",
            title="Domain-expert golden-set annotation (2,000 invoices, 2,000 tax notices, 1,200 RAG, 300 contracts)",
            amount_usd=24_000.00,
            root_cause_or_purpose="Chartered accountants, tax specialists, and external counsel labelled paired non-inferiority benchmarks.",
            framework_lesson="Framework 6: golden sets are capital assets reused across every model and quantisation upgrade.",
        ),
        NonRecurringEvent(
            event_id="MIG-03",
            month=3,
            category="migration_setup",
            workload="platform_wide",
            title="Pune/Mumbai K8s IaC, AI Gateway, DLP egress proof & CISO penetration test",
            amount_usd=22_500.00,
            root_cause_or_purpose="Zero-egress firewall verification, signed weight manifests, mTLS gateway, and red-team sign-off for Daniel Okafor.",
            framework_lesson="Framework 3 & 10: security and egress proof must precede production traffic.",
        ),
        NonRecurringEvent(
            event_id="MIG-04",
            month=4,
            category="migration_setup",
            workload="platform_wide",
            title="Parallel shadow-run double billing across M2-M6 cutovers",
            amount_usd=19_200.00,
            root_cause_or_purpose="Ran commercial APIs and self-hosted clusters simultaneously during 30-day shadow parity proofs before cutover.",
            framework_lesson="Framework 12: safe promotion gates require paying for dual-run proof.",
        ),
        NonRecurringEvent(
            event_id="FAIL-01",
            month=2,
            category="failed_experiment",
            workload="contract_review",
            title="Abandoned EU 4x H100 self-host pilot for legal contract review",
            amount_usd=11_400.00,
            root_cause_or_purpose="Failed 300-contract golden set by 2.4 pp on indemnity carve-out clauses; mathematically unverifiable under g* = 0.118 pp.",
            framework_lesson="Framework 2 & 6: do not rent GPUs before proving statistical verifiability and error-cost break-even.",
        ),
        NonRecurringEvent(
            event_id="FAIL-02",
            month=3,
            category="failed_experiment",
            workload="invoice_extraction",
            title="Rolled-back AWQ W4A16 4-bit quantisation on vision invoice extractor",
            amount_usd=6_800.00,
            root_cause_or_purpose="Unprotected vision-projector quantisation caused 1.9% GSTIN & decimal tax-rate digit drift; reverted to FP8.",
            framework_lesson="Framework 9: perplexity hides numeric precision collapse on structured financial extraction.",
        ),
        NonRecurringEvent(
            event_id="FAIL-03",
            month=5,
            category="failed_experiment",
            workload="knowledge_assistant",
            title="Scrapped speculative-decoding draft-model serving path for 9k-token RAG",
            amount_usd=8_300.00,
            root_cause_or_purpose="Under 8-16 concurrent RAG streams, mixed-domain tax terminology dropped draft acceptance and reduced throughput 11% vs FP8 continuous batching.",
            framework_lesson="Framework 5: speculative decoding helps low-batch latency, not memory-saturated high-concurrency RAG.",
        ),
        NonRecurringEvent(
            event_id="FAIL-04",
            month=7,
            category="failed_experiment",
            workload="executive_research",
            title="Rejected fine-tuned 8B open model for partner regulatory deep research",
            amount_usd=5_100.00,
            root_cause_or_purpose="Scored 4.8 pp worse than commercial frontier reasoning in blind partner review on cross-border DTAA treaties.",
            framework_lesson="Framework 7 & 8: narrow SFT cannot bridge open-ended frontier synthesis gaps.",
        ),
    ]


def audit_twelve_frameworks() -> list[FrameworkAuditRow]:
    """Map all 12 handbook Decision Frameworks to Saffron Ledger's Year-End audit."""
    return [
        FrameworkAuditRow(
            1,
            "Token bill decomposition",
            "Ch 1 (§1.1-1.2)",
            "Uncovered USD 19,941/mo hidden spend (reasoning tokens left on in triage, 6% invoice retries, 12% eval replay, 80% resent coding history).",
            156_000.0,
            "PASS — verified monthly via AI Gateway telemetry",
        ),
        FrameworkAuditRow(
            2,
            "Self-host decision ledger",
            "Ch 3 (§1.4-1.5)",
            "Blocked premature dedicated GPU rental for contract_review and email_drafting; gated every migration on people + error-cost arithmetic.",
            94_200.0,
            "PASS — prevented >USD 94k/yr negative-ROI GPU lock-in",
        ),
        FrameworkAuditRow(
            3,
            "Sovereignty control map",
            "Ch 4 (§1.6)",
            "Preserved EU client renewal (Tomás Ferreira) via ADR-0002 4-day EU standby (USD 260/mo) rather than premature USD 1,081+/mo full EU relocation.",
            48_000.0,
            "PASS — quarterly 8-GPU-hr EU drill executed; exit 4d <= 30d SLA",
        ),
        FrameworkAuditRow(
            4,
            "Memory budget equation",
            "Ch 22 (§4.4-4.5)",
            "Sized exact FP8 weight + KV-cache concurrency in binary GiB (74.51 GiB per H100, 44.70 GiB per L40S), cutting vendor's 16-GPU pitch to 6 GPUs.",
            210_000.0,
            "PASS — zero production OOM incidents across M3-M12",
        ),
        FrameworkAuditRow(
            5,
            "Capacity envelope",
            "Ch 23 (§4.6-4.7)",
            "Sized Pune/Mumbai pools for diurnal IST/EU peaks and routed tax_notice_triage Days 25-31 2.2x surge to serverless burst instead of idle GPUs.",
            33_288.0,
            "PASS — p95 TTFT & TPOT within SLO; scrapped RAG spec-decode cleanly",
        ),
        FrameworkAuditRow(
            6,
            "Golden set and acceptance contract",
            "Ch 29 (§22.1)",
            "Enforced McNemar paired non-inferiority across 5,500 domain-labelled examples; stopped contract_review and executive_research regressions before launch.",
            120_000.0,
            "PASS — zero client-facing quality incidents post-cutover",
        ),
        FrameworkAuditRow(
            7,
            "Model size ladder",
            "Ch 33 & 61 (§2.6, §18.1)",
            "Matched task complexity to tier: 20B LoRA for triage/email, 26B-31B FP8 for vision/RAG, 35B MoE locally on M5 laptops, frontier API for law/research.",
            142_000.0,
            "PASS — optimal capability-per-watt across 8 workloads",
        ),
        FrameworkAuditRow(
            8,
            "Specialisation ladder",
            "Ch 53 (§16.1)",
            "Used guided JSON + prompt engineering + hybrid RAG + multi-LoRA adapters instead of expensive full pre-training or unnecessary SFT.",
            68_000.0,
            "PASS — 3 LoRA adapters co-resident on 2x L40S with zero extra GPUs",
        ),
        FrameworkAuditRow(
            9,
            "Quantisation risk card",
            "Ch 46 (§12.3-12.5)",
            "Caught 1.9% GSTIN digit drift in AWQ W4A16 on invoice_extraction and mandated FP8 for financial extraction and pinned g64 MLX/Q4_K_M locally.",
            44_000.0,
            "PASS — model lock enforces sha256 + tensor-table + recipe digests",
        ),
        FrameworkAuditRow(
            10,
            "Routing and egress policy",
            "Ch 66-67 (§18.5-18.6)",
            "Single AI Gateway enforces 72/28 local/API coding split, 6% RAG frontier cascade, EU region pinning, DLP redaction, and OLLAMA_NO_CLOUD=1.",
            118_500.0,
            "PASS — 0 egress policy violations across 12-month audit",
        ),
        FrameworkAuditRow(
            11,
            "Honest cost per million tokens",
            "Ch 25 (§24.2)",
            "Includes all 4.5 FTEs (USD 14,400/mo), networking, storage, laptop amortisation, migration & USD 31.6k failed experiments in every CFO report.",
            0.0,
            "PASS — governance truth-serum (eliminated 36-pp phantom savings illusion)",
        ),
        FrameworkAuditRow(
            12,
            "Promotion and rollback gate",
            "Ch 97 (§23.5)",
            "30-day shadow parity runs and instant gateway route-back allowed FAIL-02 and FAIL-03 rollbacks in under 4 minutes with zero client SLA breach.",
            29_500.0,
            "PASS — mean rollback time 3.4 min; 99.94% gateway availability",
        ),
    ]


def _workload_migration_fraction(w: WorkloadPnlSpec, month: int) -> float:
    """Return fraction of workload migrated to target Ref Arch 20 architecture in `month` (1..12)."""
    if w.cutover_month is None or month < w.cutover_month:
        return 0.0
    elapsed = month - w.cutover_month + 1
    return min(1.0, elapsed / max(1, w.ramp_months))


def reconcile_twelve_month_pnl(
    workloads: list[WorkloadPnlSpec] | None = None,
    fleet: list[FleetLineItem] | None = None,
    events: list[NonRecurringEvent] | None = None,
    monthly_volume_growth: float = YEAR1_MONTHLY_GROWTH_RATE,
    include_seasonality: bool = True,
    fte_monthly_usd: float = FTE_FULLY_LOADED_MONTHLY_USD,
) -> dict[str, Any]:
    """Compute complete 12-month Year-1 P&L, workload-by-workload reconciliation, and Year-2 run rate.

    Returns both:
      - `flat_steady_state`: apples-to-apples flat Oct 2026 volume (+ Workload #8) steady-state monthly P&L
      - `year1_monthly`: exact month-by-month actual cash and accrual P&L for Months 1..12
      - `year1_totals`: 12-month actuals vs counterfactual commercial API spend
      - `workload_reconciliation`: per-workload Year-1 and Year-2 steady-state breakdown
      - `year2_projected_monthly`: Year-2 steady-state monthly run rate at Month-12 exit volume
    """
    workloads = workloads or default_saffron_workloads()
    fleet = fleet or default_ref_arch_20_fleet()
    events = events or default_non_recurring_events()

    # Verify fleet vs workload allocation consistency on default config
    steady_gpu_total = sum(f.monthly_steady_usd for f in fleet if f.category == "gpu_compute")
    steady_net_total = sum(f.monthly_steady_usd for f in fleet if f.category == "networking_gateway")
    steady_storage_total = sum(f.monthly_steady_usd for f in fleet if f.category == "storage_audit")
    steady_laptop_total = sum(f.monthly_steady_usd for f in fleet if f.category == "local_m5_fleet")
    steady_infra_total = steady_gpu_total + steady_net_total + steady_storage_total + steady_laptop_total
    steady_fte_total = STEADY_STATE_FTES * fte_monthly_usd

    migration_setup_total = sum(e.amount_usd for e in events if e.category == "migration_setup")
    failed_experiments_total = sum(e.amount_usd for e in events if e.category == "failed_experiment")
    non_recurring_total = migration_setup_total + failed_experiments_total
    monthly_amortisation_usd = non_recurring_total / AMORTISATION_MONTHS

    # 1. Flat-volume steady-state monthly P&L (apples-to-apples against Oct 2026 baseline + Workload #8)
    flat_counterfactual_7 = sum(w.oct_2026_api_usd for w in workloads)
    flat_counterfactual_8 = sum(w.steady_counterfactual_api_usd for w in workloads)
    flat_retained_api = sum(
        (w.steady_counterfactual_api_usd - w.audio_component_usd) * w.retained_api_fraction
        for w in workloads
    )
    flat_serverless_burst = sum(w.serverless_burst_usd for w in workloads)
    flat_standby = sum(w.standby_insurance_usd for w in workloads)
    flat_commercial_and_burst = flat_retained_api + flat_serverless_burst + flat_standby

    flat_steady_cash_run_rate = steady_infra_total + steady_fte_total + flat_commercial_and_burst
    flat_steady_accrual_run_rate = flat_steady_cash_run_rate + monthly_amortisation_usd
    flat_steady_monthly_savings_cash = flat_counterfactual_8 - flat_steady_cash_run_rate
    flat_steady_monthly_savings_accrual = flat_counterfactual_8 - flat_steady_accrual_run_rate

    # 2. Month-by-month Year-1 reconciliation (Months 1..12)
    monthly_rows: list[dict[str, Any]] = []
    wl_year1_counterfactual: dict[str, float] = {w.name: 0.0 for w in workloads}
    wl_year1_actual_direct: dict[str, float] = {w.name: 0.0 for w in workloads}
    wl_year1_api_paid: dict[str, float] = {w.name: 0.0 for w in workloads}

    cum_cash_net_savings = 0.0
    for idx in range(12):
        month = idx + 1
        growth_mult = (1.0 + monthly_volume_growth) ** idx
        seasonal_mult = YEAR1_SEASONAL_FACTORS[idx] if include_seasonality else 1.0
        vol_mult = growth_mult * seasonal_mult

        # Active fleet costs in this month
        m_gpu = sum(f.monthly_steady_usd for f in fleet if f.category == "gpu_compute" and month >= f.active_from_month)
        m_net = sum(f.monthly_steady_usd for f in fleet if f.category == "networking_gateway" and month >= f.active_from_month)
        m_stor = sum(f.monthly_steady_usd for f in fleet if f.category == "storage_audit" and month >= f.active_from_month)
        m_lap = sum(f.monthly_steady_usd for f in fleet if f.category == "local_m5_fleet" and month >= f.active_from_month)
        m_fte_count = YEAR1_FTE_RAMP[idx]
        m_fte_usd = m_fte_count * fte_monthly_usd

        # Workload API counterfactual and actual commercial API / burst / standby spend
        m_counterfactual = 0.0
        m_retained_api = 0.0
        m_burst = 0.0
        m_standby = 0.0
        for w in workloads:
            if month < w.active_from_month:
                continue
            cf_w = w.steady_counterfactual_api_usd * vol_mult
            m_counterfactual += cf_w
            wl_year1_counterfactual[w.name] += cf_w

            mig_frac = _workload_migration_fraction(w, month)
            # Before migration, pay 100% commercial API; after migration, pay retained_api_fraction of token spend
            token_cf = (w.steady_counterfactual_api_usd - w.audio_component_usd) * vol_mult
            audio_cf = w.audio_component_usd * vol_mult
            api_w = (1.0 - mig_frac) * (token_cf + audio_cf) + mig_frac * (token_cf * w.retained_api_fraction)
            burst_w = mig_frac * w.serverless_burst_usd * vol_mult
            # ADR-0002 standby starts in Month 2 after Ch 4 sign-off
            standby_w = w.standby_insurance_usd if (w.standby_insurance_usd > 0 and month >= 2) else 0.0

            m_retained_api += api_w
            m_burst += burst_w
            m_standby += standby_w
            wl_year1_api_paid[w.name] += api_w + burst_w + standby_w

            # Direct infra allocation proportional to active status
            direct_gpu_w = w.direct_gpu_alloc_usd if (w.direct_gpu_alloc_usd > 0 and month >= (w.cutover_month or 99) - 1) else 0.0
            direct_inf_w = w.direct_infra_alloc_usd if month >= 2 else 0.0
            wl_year1_actual_direct[w.name] += api_w + burst_w + standby_w + direct_gpu_w + direct_inf_w

        m_mig_setup = sum(e.amount_usd for e in events if e.month == month and e.category == "migration_setup")
        m_failed_exp = sum(e.amount_usd for e in events if e.month == month and e.category == "failed_experiment")
        m_non_rec = m_mig_setup + m_failed_exp

        m_recurring_spend = m_gpu + m_net + m_stor + m_lap + m_fte_usd + m_retained_api + m_burst + m_standby
        m_total_cash_spend = m_recurring_spend + m_non_rec
        m_net_cash_savings = m_counterfactual - m_total_cash_spend
        cum_cash_net_savings += m_net_cash_savings

        monthly_rows.append(
            {
                "month": month,
                "label": MONTH_LABELS[idx],
                "volume_multiplier": round(vol_mult, 4),
                "fte_count": m_fte_count,
                "counterfactual_api_usd": round(m_counterfactual, 2),
                "gpu_usd": round(m_gpu, 2),
                "networking_gateway_usd": round(m_net, 2),
                "storage_audit_usd": round(m_stor, 2),
                "local_m5_amort_usd": round(m_lap, 2),
                "platform_fte_usd": round(m_fte_usd, 2),
                "retained_api_usd": round(m_retained_api, 2),
                "serverless_burst_usd": round(m_burst, 2),
                "standby_insurance_usd": round(m_standby, 2),
                "migration_setup_usd": round(m_mig_setup, 2),
                "failed_experiments_usd": round(m_failed_exp, 2),
                "recurring_spend_usd": round(m_recurring_spend, 2),
                "total_cash_spend_usd": round(m_total_cash_spend, 2),
                "net_cash_savings_usd": round(m_net_cash_savings, 2),
                "cumulative_net_cash_usd": round(cum_cash_net_savings, 2),
            }
        )

    # 3. Year-1 totals
    y1_cf_total = sum(r["counterfactual_api_usd"] for r in monthly_rows)
    y1_recurring_total = sum(r["recurring_spend_usd"] for r in monthly_rows)
    y1_cash_total = sum(r["total_cash_spend_usd"] for r in monthly_rows)
    y1_net_cash_savings = y1_cf_total - y1_cash_total
    y1_net_operating_savings = y1_cf_total - y1_recurring_total
    y1_accrual_total = y1_recurring_total + (monthly_amortisation_usd * 12)
    y1_net_accrual_savings = y1_cf_total - y1_accrual_total

    # 4. Workload-by-workload steady-state & Year-1 table (with honest FTE allocation across self-hosted/hybrid workloads)
    # Platform FTEs (USD 14,400/mo) allocated across the 8 workloads by operational complexity weight
    fte_weights = {
        "knowledge_assistant": 0.30,
        "invoice_extraction": 0.20,
        "coding_assistant": 0.16,
        "tax_notice_triage": 0.12,
        "meeting_summaries": 0.08,
        "email_drafting": 0.05,
        "contract_review": 0.05,  # EU standby drills + gateway governance
        "executive_research": 0.04,  # Gateway DLP + routing governance
    }
    assert abs(sum(fte_weights.values()) - 1.0) < 1e-9

    workload_rows: list[dict[str, Any]] = []
    for w in workloads:
        w_fte_alloc = steady_fte_total * fte_weights[w.name]
        w_amort_alloc = monthly_amortisation_usd * fte_weights[w.name]
        w_retained_api = (w.steady_counterfactual_api_usd - w.audio_component_usd) * w.retained_api_fraction
        w_steady_direct = (
            w.direct_gpu_alloc_usd
            + w.direct_infra_alloc_usd
            + w_retained_api
            + w.serverless_burst_usd
            + w.standby_insurance_usd
        )
        w_steady_fully_loaded = w_steady_direct + w_fte_alloc
        w_steady_with_amort = w_steady_fully_loaded + w_amort_alloc

        w_savings_direct = w.steady_counterfactual_api_usd - w_steady_direct
        w_savings_fully_loaded = w.steady_counterfactual_api_usd - w_steady_fully_loaded
        w_savings_pct = (w_savings_fully_loaded / w.steady_counterfactual_api_usd) * 100.0

        api_cost_per_mtok = w.steady_counterfactual_api_usd / w.monthly_tokens_millions
        fully_loaded_per_mtok = w_steady_fully_loaded / w.monthly_tokens_millions

        workload_rows.append(
            {
                "name": w.name,
                "display_name": w.display_name,
                "disposition": w.disposition,
                "oct_2026_api_usd": round(w.oct_2026_api_usd, 2),
                "steady_counterfactual_api_usd": round(w.steady_counterfactual_api_usd, 2),
                "steady_gpu_usd": round(w.direct_gpu_alloc_usd, 2),
                "steady_infra_usd": round(w.direct_infra_alloc_usd, 2),
                "steady_retained_api_usd": round(w_retained_api, 2),
                "steady_burst_and_standby_usd": round(w.serverless_burst_usd + w.standby_insurance_usd, 2),
                "steady_fte_alloc_usd": round(w_fte_alloc, 2),
                "steady_amort_alloc_usd": round(w_amort_alloc, 2),
                "steady_direct_cost_usd": round(w_steady_direct, 2),
                "steady_fully_loaded_usd": round(w_steady_fully_loaded, 2),
                "steady_with_amort_usd": round(w_steady_with_amort, 2),
                "steady_net_savings_direct_usd": round(w_savings_direct, 2),
                "steady_net_savings_fully_loaded_usd": round(w_savings_fully_loaded, 2),
                "steady_savings_pct": round(w_savings_pct, 2),
                "api_usd_per_mtok": round(api_cost_per_mtok, 2),
                "fully_loaded_usd_per_mtok": round(fully_loaded_per_mtok, 2),
                "year1_counterfactual_usd": round(wl_year1_counterfactual[w.name], 2),
                "year1_api_and_burst_paid_usd": round(wl_year1_api_paid[w.name], 2),
                "peak_to_mean_ratio": w.peak_to_mean_ratio,
                "daily_cv": w.daily_cv,
                "serving_tier_summary": w.serving_tier_summary,
                "economic_rationale": w.economic_rationale,
            }
        )

    # 5. Year-2 Projected Steady-State Run Rate (at Month-12 exit volume = +14.0% over Oct 2026 base)
    y2_exit_vol_mult = (1.0 + monthly_volume_growth) ** 12  # ~1.1539 (+15.4% above Oct 2026 base)
    y2_cf_monthly = flat_counterfactual_8 * y2_exit_vol_mult
    y2_retained_api_monthly = flat_retained_api * y2_exit_vol_mult
    y2_burst_monthly = flat_serverless_burst * y2_exit_vol_mult
    # Dedicated GPUs + infra + 4.5 FTEs absorb +15.4% growth within peak headroom (83-88% -> ~92%, still inside SLO)
    y2_cash_run_rate_monthly = (
        steady_infra_total + steady_fte_total + y2_retained_api_monthly + y2_burst_monthly + flat_standby
    )
    y2_savings_monthly = y2_cf_monthly - y2_cash_run_rate_monthly

    return {
        "fx_inr_per_usd": INR_PER_USD,
        "oct_2026_baseline_7_workloads_usd": round(flat_counterfactual_7, 2),
        "oct_2026_baseline_7_workloads_inr_lakh": usd_to_inr_lakh(flat_counterfactual_7),
        "flat_steady_state": {
            "counterfactual_8_workloads_usd": round(flat_counterfactual_8, 2),
            "counterfactual_8_workloads_inr_lakh": usd_to_inr_lakh(flat_counterfactual_8),
            "gpu_compute_usd": round(steady_gpu_total, 2),
            "networking_gateway_usd": round(steady_net_total, 2),
            "storage_audit_usd": round(steady_storage_total, 2),
            "local_m5_amort_usd": round(steady_laptop_total, 2),
            "total_infra_usd": round(steady_infra_total, 2),
            "platform_fte_count": STEADY_STATE_FTES,
            "platform_fte_usd": round(steady_fte_total, 2),
            "retained_commercial_api_usd": round(flat_retained_api, 2),
            "serverless_burst_usd": round(flat_serverless_burst, 2),
            "standby_insurance_usd": round(flat_standby, 2),
            "total_commercial_and_burst_usd": round(flat_commercial_and_burst, 2),
            "cash_run_rate_monthly_usd": round(flat_steady_cash_run_rate, 2),
            "cash_run_rate_monthly_inr_lakh": usd_to_inr_lakh(flat_steady_cash_run_rate),
            "monthly_amortisation_36m_usd": round(monthly_amortisation_usd, 2),
            "accrual_run_rate_monthly_usd": round(flat_steady_accrual_run_rate, 2),
            "net_monthly_savings_cash_usd": round(flat_steady_monthly_savings_cash, 2),
            "net_monthly_savings_cash_inr_lakh": usd_to_inr_lakh(flat_steady_monthly_savings_cash),
            "net_monthly_savings_accrual_usd": round(flat_steady_monthly_savings_accrual, 2),
            "true_net_reduction_cash_pct": round((flat_steady_monthly_savings_cash / flat_counterfactual_8) * 100.0, 2),
            "true_net_reduction_accrual_pct": round((flat_steady_monthly_savings_accrual / flat_counterfactual_8) * 100.0, 2),
        },
        "non_recurring_year1": {
            "migration_setup_usd": round(migration_setup_total, 2),
            "failed_experiments_usd": round(failed_experiments_total, 2),
            "total_non_recurring_usd": round(non_recurring_total, 2),
            "total_non_recurring_inr_lakh": usd_to_inr_lakh(non_recurring_total),
            "monthly_amortisation_36m_usd": round(monthly_amortisation_usd, 2),
            "events": [asdict(e) for e in events],
        },
        "year1_totals": {
            "counterfactual_api_usd": round(y1_cf_total, 2),
            "counterfactual_api_inr_crore": usd_to_inr_crore(y1_cf_total),
            "recurring_spend_usd": round(y1_recurring_total, 2),
            "non_recurring_spend_usd": round(non_recurring_total, 2),
            "total_all_in_cash_spend_usd": round(y1_cash_total, 2),
            "total_all_in_cash_spend_inr_crore": usd_to_inr_crore(y1_cash_total),
            "net_cash_savings_usd": round(y1_net_cash_savings, 2),
            "net_cash_savings_inr_lakh": usd_to_inr_lakh(y1_net_cash_savings),
            "net_operating_savings_ex_capex_usd": round(y1_net_operating_savings, 2),
            "total_accrual_spend_usd": round(y1_accrual_total, 2),
            "net_accrual_savings_usd": round(y1_net_accrual_savings, 2),
            "year1_cash_reduction_pct": round((y1_net_cash_savings / y1_cf_total) * 100.0, 2),
            "month12_exit_recurring_usd": monthly_rows[-1]["recurring_spend_usd"],
            "month12_exit_counterfactual_usd": monthly_rows[-1]["counterfactual_api_usd"],
            "month12_exit_savings_usd": monthly_rows[-1]["net_cash_savings_usd"],
        },
        "year2_projected_monthly": {
            "volume_multiplier_vs_oct2026": round(y2_exit_vol_mult, 4),
            "counterfactual_api_usd": round(y2_cf_monthly, 2),
            "cash_run_rate_usd": round(y2_cash_run_rate_monthly, 2),
            "cash_run_rate_inr_lakh": usd_to_inr_lakh(y2_cash_run_rate_monthly),
            "net_monthly_savings_usd": round(y2_savings_monthly, 2),
            "net_annual_savings_usd": round(y2_savings_monthly * 12.0, 2),
            "net_annual_savings_inr_crore": usd_to_inr_crore(y2_savings_monthly * 12.0),
            "net_reduction_pct": round((y2_savings_monthly / y2_cf_monthly) * 100.0, 2),
        },
        "year1_monthly": monthly_rows,
        "workload_reconciliation": workload_rows,
        "fleet_bom": [asdict(f) for f in fleet],
        "framework_audit": [asdict(r) for r in audit_twelve_frameworks()],
    }


def cross_case_reconciliation() -> dict[str, Any]:
    """Compare Saffron Ledger's Year-End economics against Nilgiri Labs and Aldermoor Health Data GmbH."""
    # Nilgiri Labs: 6 staff, Coimbatore, Oct 2026 spend USD 1,900/mo
    # Desk-side 128 GB unified-memory box (USD 4,900 capex / 36 mo = USD 136.11/mo + USD 22 power)
    # + serverless open-weight overflow USD 195/mo + retained frontier coding API USD 420/mo + 0.05 FTE ops USD 140/mo
    nilgiri_cf = 1_900.00
    nilgiri_actual = 136.11 + 22.00 + 195.00 + 420.00 + 140.00  # USD 913.11/mo
    nilgiri_bad_cluster = 1_387.00 + 11_315.00 + 420.00  # 2x L40S + 4-person on-call rota = USD 13,122/mo

    # Aldermoor Health Data GmbH: Leipzig EU air-gapped 8x H100 node (sovereignty mandatory)
    # Capex amortised over 48 mo: USD 285,000 / 48 = USD 5,937.50/mo + colocation/power USD 2,850/mo
    # + 2.0 FTE German healthcare MLOps/change-board @ USD 9,200/mo = USD 18,400/mo -> USD 27,187.50/mo
    # Processes 420,000 clinical records/mo -> USD 0.0647 per record
    aldermoor_monthly = 5_937.50 + 2_850.00 + 18_400.00  # USD 27,187.50/mo
    aldermoor_records_per_month = 420_000
    aldermoor_cost_per_record = aldermoor_monthly / aldermoor_records_per_month

    return {
        "nilgiri_labs": {
            "org_profile": "6-person startup, Coimbatore; 4x M5 Pro 24 GB + 1x 128 GB desk-side box; no platform team",
            "oct_2026_api_usd": nilgiri_cf,
            "year1_steady_monthly_usd": round(nilgiri_actual, 2),
            "monthly_savings_usd": round(nilgiri_cf - nilgiri_actual, 2),
            "savings_pct": round(((nilgiri_cf - nilgiri_actual) / nilgiri_cf) * 100.0, 2),
            "deskside_capex_usd": 4_900.00,
            "simple_payback_months": round(4_900.00 / (nilgiri_cf - nilgiri_actual), 2),
            "counterfactual_dedicated_k8s_monthly_usd": round(nilgiri_bad_cluster, 2),
            "verdict": "Hybrid desk-side + serverless wins cleanly (5.0-mo payback); dedicated K8s + on-call rota would multiply costs 6.9x.",
        },
        "aldermoor_health": {
            "org_profile": "EU health-records processor, Leipzig; air-gapped 8x H100 node; OSI-only rule",
            "monthly_all_in_usd": round(aldermoor_monthly, 2),
            "records_per_month": aldermoor_records_per_month,
            "cost_per_clinical_record_usd": round(aldermoor_cost_per_record, 4),
            "commercial_api_allowed": False,
            "verdict": "Commercial API is legally inadmissible inside the air gap; economics is measured as sovereign cost per record (USD 0.0647) vs manual coding (USD 4.80/record).",
        },
    }
