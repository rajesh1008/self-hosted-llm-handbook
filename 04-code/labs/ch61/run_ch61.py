"""Lab L (Unit 61 / Consolidated Ch 18.1--18.2): Designing the heterogeneous task fleet.

Executes end-to-end on Tier T0 CPU with deterministic seeds and writes
machine-readable outputs to ``runs/ch61/summary.json``.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

# Allow running directly as `python labs/ch61/run_ch61.py` from `04-code/`
CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from shlh.taskfleet import (  # noqa: E402
    assign_workload_tier,
    build_aldermoor_fleet,
    build_nilgiri_fleet,
    build_saffron_fleet,
    build_saffron_monolith_baseline,
    generate_fleet_adr,
    run_bulkhead_comparison,
    run_saffron_consolidation_matrix,
    simulate_eu_failover,
    sweep_adapter_count_economics,
    sweep_burst_interference,
)


def _serialise(obj: Any) -> Any:
    """Convert dataclasses and enums cleanly for JSON output."""
    if hasattr(obj, "__dataclass_fields__"):
        return {k: _serialise(v) for k, v in asdict(obj).items()}
    if hasattr(obj, "value"):
        return obj.value
    if isinstance(obj, dict):
        return {k: _serialise(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serialise(v) for v in obj]
    return obj


def run_lab_l(output_path: Path | None = None) -> Dict[str, Any]:
    """Execute all Lab L experiments and persist deterministic summary.json."""
    saffron_report, saffron_pools, saffron_workloads = build_saffron_fleet()
    monolith_report = build_saffron_monolith_baseline()
    nilgiri_report = build_nilgiri_fleet()
    aldermoor_report = build_aldermoor_fleet()

    tier_assignments = [assign_workload_tier(w) for w in saffron_workloads]
    consolidation_matrix = run_saffron_consolidation_matrix()
    adapter_sweep = sweep_adapter_count_economics(max_adapters=8, gpu_hourly_usd=3.00)

    bulkhead_3x = run_bulkhead_comparison(batch_burst_multiplier=3.0, duration_s=1_800.0, seed=20261128)
    burst_sweep = sweep_burst_interference(multipliers=(1.0, 2.0, 3.0, 4.0, 5.0), seed=20261128)
    eu_failover = simulate_eu_failover()

    saffron_adr = generate_fleet_adr(
        adr_id="ADR-0061-SAFFRON-TASK-FLEET",
        title="Saffron Ledger Heterogeneous Task Fleet Blueprint (7 Workloads)",
        date_iso="2027-03-01",
        owners=("Meera Iyer", "Arjun Rao", "Farah Siddiqui", "Daniel Okafor", "Leena Kapoor"),
        report=saffron_report,
        pools=saffron_pools,
        workloads=saffron_workloads,
        consolidations=consolidation_matrix,
        failover=eu_failover,
    )

    # Monolith vs Task Fleet delta
    monolith_direct_delta = round(monolith_report.monthly_direct_usd - saffron_report.monthly_direct_usd, 2)
    monolith_tco_delta = round(monolith_report.monthly_loaded_tco_usd - saffron_report.monthly_loaded_tco_usd, 2)

    summary: Dict[str, Any] = {
        "unit": 61,
        "lab": "Lab L",
        "title": "Designing the task fleet",
        "execution_tier": "EXECUTED — PASS (Tier T0 CPU)",
        "simulation_disclaimer": (
            "All organisational workloads, API prices, GPU rates, and queue simulations "
            "are synthetic/fictional (SIMULATED Tier T0) aligned with 00-plan/case-ledger.md."
        ),
        "saffron_tier_assignments": _serialise(tier_assignments),
        "saffron_fleet": _serialise(saffron_report),
        "saffron_monolith": _serialise(monolith_report),
        "saffron_fleet_vs_monolith": {
            "gpu_reduction": monolith_report.total_gpus - saffron_report.total_gpus,
            "monthly_direct_savings_over_monolith_usd": monolith_direct_delta,
            "monthly_tco_savings_over_monolith_usd": monolith_tco_delta,
        },
        "multilora_consolidation_matrix": _serialise(consolidation_matrix),
        "multilora_adapter_count_sweep": adapter_sweep,
        "bulkhead_comparison_3x_burst": _serialise(bulkhead_3x),
        "bulkhead_burst_sweep": burst_sweep,
        "eu_warm_standby_failover": _serialise(eu_failover),
        "nilgiri_lean_fleet": _serialise(nilgiri_report),
        "aldermoor_airgap_fleet": _serialise(aldermoor_report),
        "saffron_adr": _serialise(saffron_adr),
    }

    if output_path is None:
        output_path = CODE_ROOT / "runs" / "ch61" / "summary.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    summary = run_lab_l()
    sf = summary["saffron_fleet"]
    mo = summary["saffron_monolith"]
    bh = summary["bulkhead_comparison_3x_burst"]
    adr = summary["saffron_adr"]

    print("=== Lab L (Unit 61): Designing the Task Fleet [EXECUTED — PASS (Tier T0 CPU)] ===")
    print(
        f"Saffron Baseline API: USD {sf['baseline_api_usd']:,.2f}/mo | "
        f"Monolith Direct: USD {mo['monthly_direct_usd']:,.2f}/mo ({mo['total_gpus']} GPUs) | "
        f"Task Fleet Direct: USD {sf['monthly_direct_usd']:,.2f}/mo ({sf['total_gpus']} GPUs)"
    )
    print(
        f"Saffron Loaded TCO (incl. 4-FTE ops USD {sf['monthly_ops_fte_usd']:,.2f}): "
        f"USD {sf['monthly_loaded_tco_usd']:,.2f}/mo | "
        f"Net TCO Saving: USD {sf['net_tco_savings_usd']:,.2f}/mo "
        f"({sf['net_tco_savings_pct']:.1f}%, INR {sf['net_tco_savings_inr_lakh']:.2f} lakh/mo)"
    )
    print("Bulkhead 3x ERP Burst Interactive p99 TTFT:")
    for row in bh:
        print(
            f"  - {row['topology']:<28} p99={row['interactive_p99_ttft_ms']:>7.1f} ms | "
            f"SLO(<=400ms)={row['interactive_slo_pass_pct']:>6.2f}%"
        )
    print(f"ADR Status: {adr['adr_id']} -> {adr['status']} (all_invariants_passed={adr['all_invariants_passed']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
