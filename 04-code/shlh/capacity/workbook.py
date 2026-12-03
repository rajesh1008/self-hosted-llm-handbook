"""Multi-quarter capacity planning workbook generator for FinOps and platform engineering."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence


@dataclass(frozen=True)
class CapacityWorkbookRow:
    """One monthly row in the corrected multi-quarter capacity plan workbook."""

    month: int
    quarter: str
    total_tokens_billions: float
    mean_demand_gpus: float
    p99_demand_gpus: float
    par_p99: float
    active_serving_gpus: int
    n1_headroom_gpus: int
    total_physical_gpus: int
    mean_physical_util_pct: float
    burst_gpu_hours: float
    burst_share_pct: float
    reserved_usd: float
    burst_usd: float
    ops_usd: float
    total_all_in_usd: float
    total_all_in_inr: float
    usd_per_mtok_all_in: float
    p95_ttft_ms: float
    slo_breach_hours: float


def build_capacity_workbook(
    saffron_sim: Dict[str, object],
    inr_per_usd: float = 90.0,
) -> Dict[str, object]:
    """Assemble monthly rows, quarterly rollups, and decision triggers from simulation output."""
    portfolio: Sequence[Dict[str, object]] = saffron_sim["portfolio"]  # type: ignore[assignment]
    strat_d_months: Sequence[Dict[str, float]] = saffron_sim["strategies"]["D_corrected_base_burst"]["months"]  # type: ignore[index]

    monthly_rows: List[CapacityWorkbookRow] = []
    for p_row, d_row in zip(portfolio, strat_d_months):
        m = int(p_row["month"])
        q_label = f"Q{(m - 1) // 3 + 1} 2027"
        tot_tok = float(p_row["total_tokens"])
        par_stats: Dict[str, float] = p_row["par_stats"]  # type: ignore[assignment]
        phys = int(round(d_row["physical_gpus"]))
        active = int(round(d_row["n1_safe_serving_gpus"]))
        headroom = max(0, phys - active)
        all_in_usd = float(d_row["total_all_in_usd"])
        usd_per_mtok = all_in_usd / (tot_tok / 1e6) if tot_tok > 0 else 0.0

        monthly_rows.append(
            CapacityWorkbookRow(
                month=m,
                quarter=q_label,
                total_tokens_billions=tot_tok / 1e9,
                mean_demand_gpus=float(d_row["mean_demand_slo_gpus"]),
                p99_demand_gpus=float(d_row["p99_demand_slo_gpus"]),
                par_p99=float(par_stats["par_empirical_p99"]),
                active_serving_gpus=active,
                n1_headroom_gpus=headroom,
                total_physical_gpus=phys,
                mean_physical_util_pct=float(d_row["mean_physical_util_pct"]),
                burst_gpu_hours=float(d_row["burst_gpu_hours"]),
                burst_share_pct=float(d_row["burst_share_pct"]),
                reserved_usd=float(d_row["reserved_usd"]),
                burst_usd=float(d_row["burst_usd"]),
                ops_usd=float(d_row["ops_usd"]),
                total_all_in_usd=all_in_usd,
                total_all_in_inr=all_in_usd * inr_per_usd,
                usd_per_mtok_all_in=usd_per_mtok,
                p95_ttft_ms=float(d_row["p95_ttft_ms"]),
                slo_breach_hours=float(d_row["slo_breach_hours"]),
            )
        )

    quarterly_rollups: List[Dict[str, object]] = []
    for q in range(1, 5):
        q_rows = [r for r in monthly_rows if (r.month - 1) // 3 + 1 == q]
        q_tokens_b = sum(r.total_tokens_billions for r in q_rows)
        q_all_in = sum(r.total_all_in_usd for r in q_rows)
        quarterly_rollups.append(
            {
                "quarter": f"Q{q} 2027",
                "physical_gpus": q_rows[0].total_physical_gpus,
                "active_serving_gpus": q_rows[0].active_serving_gpus,
                "n1_headroom_gpus": q_rows[0].n1_headroom_gpus,
                "total_tokens_billions": q_tokens_b,
                "mean_demand_gpus": sum(r.mean_demand_gpus for r in q_rows) / len(q_rows),
                "max_p99_demand_gpus": max(r.p99_demand_gpus for r in q_rows),
                "mean_physical_util_pct": sum(r.mean_physical_util_pct for r in q_rows) / len(q_rows),
                "total_burst_gpu_hours": sum(r.burst_gpu_hours for r in q_rows),
                "reserved_usd": sum(r.reserved_usd for r in q_rows),
                "burst_usd": sum(r.burst_usd for r in q_rows),
                "ops_usd": sum(r.ops_usd for r in q_rows),
                "total_all_in_usd": q_all_in,
                "total_all_in_inr": q_all_in * inr_per_usd,
                "blended_usd_per_mtok": q_all_in / (q_tokens_b * 1_000.0) if q_tokens_b > 0 else 0.0,
                "slo_breach_hours": sum(r.slo_breach_hours for r in q_rows),
            }
        )

    return {
        "currency_inr_per_usd": inr_per_usd,
        "monthly": [asdict(r) for r in monthly_rows],
        "quarterly": quarterly_rollups,
    }


def format_workbook_markdown(workbook: Dict[str, object]) -> str:
    """Render quarterly capacity workbook summary as a clean Markdown table."""
    lines = [
        "| Quarter | Phys GPUs (Active+N+1) | Mean GPUs | P99 GPUs | Util (%) | Reserved (USD) | Burst (USD) | Ops (USD) | Total All-In (USD) | USD/Mtok | SLO Breaches (h) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for q in workbook["quarterly"]:  # type: ignore[union-attr]
        lines.append(
            f"| {q['quarter']} | {q['physical_gpus']} ({q['active_serving_gpus']}+{q['n1_headroom_gpus']}) "
            f"| {q['mean_demand_gpus']:.2f} | {q['max_p99_demand_gpus']:.2f} "
            f"| {q['mean_physical_util_pct']:.1f}% | {q['reserved_usd']:,.0f} "
            f"| {q['burst_usd']:,.0f} | {q['ops_usd']:,.0f} | {q['total_all_in_usd']:,.0f} "
            f"| {q['blended_usd_per_mtok']:.3f} | {q['slo_breach_hours']:.1f} |"
        )
    return "\n".join(lines)
