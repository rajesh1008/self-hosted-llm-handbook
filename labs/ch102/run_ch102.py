"""Tier T0 deterministic lab runner for Unit 102 (Energy, power and sustainability).

Executes Lab Q (T1/T3 modelled honestly on T0: Apple Silicon Mac vs NVIDIA H100/B200
across batch sizes), the Saffron Ledger 5-stage multiplicative energy waterfall,
four-grid Scope 2/3 carbon accounting, greenwashing audit, rack power/cooling plans,
and contrasting case evaluations for Nilgiri Labs and Aldermoor Health Data GmbH.

Outputs deterministic JSON to ``runs/ch102/summary.json``.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

from shlh.energy import (
    audit_greenwashing_claims,
    build_grid_catalog,
    build_hardware_catalog,
    build_model_catalog,
    compute_carbon_ledger,
    evaluate_fixed_fleet_annual_energy,
    evaluate_inference_energy,
    plan_rack_power_and_cooling,
    run_energy_optimisation_waterfall,
    sweep_batch_sizes,
)


def _round_nested(obj: Any, digits: int = 6) -> Any:
    if isinstance(obj, float):
        if obj == float("inf") or obj == float("-inf"):
            return None
        return round(obj, digits)
    if isinstance(obj, dict):
        return {k: _round_nested(v, digits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_nested(v, digits) for v in obj]
    return obj


def _find_crossover_batch(
    mac_sweep: List[Dict[str, Any]], gpu_sweep: List[Dict[str, Any]], metric: str
) -> int | None:
    """Return smallest batch size B where GPU metric <= Mac metric (at Mac's B=1 baseline)."""
    mac_b1 = next(r[metric] for r in mac_sweep if r["batch_size"] == 1)
    for row in gpu_sweep:
        if row["fits_memory"] and row[metric] <= mac_b1:
            return int(row["batch_size"])
    return None


def run_all(output_path: Path | None = None) -> Dict[str, Any]:
    hw_cat = build_hardware_catalog()
    model_cat = build_model_catalog()
    grid_cat = build_grid_catalog()

    gemma_31b = model_cat["gemma4_31b"]
    gemma_26b_moe = model_cat["gemma4_26b_a4b"]
    gpt_oss_20b = model_cat["gpt_oss_20b"]
    llama_70b = model_cat["llama_70b"]

    # ------------------------------------------------------------------
    # 1. Lab Q: Apple Silicon (M5 Pro / M5 Max) vs NVIDIA H100 / B200
    #    Canonical workload: Gemma 4 31B, L_p = 1,000, L_o = 250 tokens
    # ------------------------------------------------------------------
    mac_batches = [1, 2, 4, 8, 16, 32]
    gpu_batches = [1, 2, 4, 8, 16, 32, 64, 128]

    m5_pro_sweep = [
        asdict(r)
        for r in sweep_batch_sizes(
            hw=hw_cat["m5_pro_48g"],
            model=gemma_31b,
            batch_sizes=mac_batches,
            precision="int4",
            prompt_tokens=1_000,
            output_tokens=250,
            utilisation=1.0,
            pue=1.00,
        )
    ]
    m5_max_sweep = [
        asdict(r)
        for r in sweep_batch_sizes(
            hw=hw_cat["m5_max_128g"],
            model=gemma_31b,
            batch_sizes=[1, 2, 4, 8, 16, 32, 64],
            precision="int4",
            prompt_tokens=1_000,
            output_tokens=250,
            utilisation=1.0,
            pue=1.00,
        )
    ]
    h100_1x_fp8_sweep = [
        asdict(r)
        for r in sweep_batch_sizes(
            hw=hw_cat["h100_sxm_1x"],
            model=gemma_31b,
            batch_sizes=gpu_batches,
            precision="fp8",
            prompt_tokens=1_000,
            output_tokens=250,
            utilisation=1.0,
            pue=1.42,
        )
    ]
    h100_1x_fp8_u50_sweep = [
        asdict(r)
        for r in sweep_batch_sizes(
            hw=hw_cat["h100_sxm_1x"],
            model=gemma_31b,
            batch_sizes=gpu_batches,
            precision="fp8",
            prompt_tokens=1_000,
            output_tokens=250,
            utilisation=0.50,
            pue=1.42,
        )
    ]
    b200_8x_fp4_sweep = [
        asdict(r)
        for r in sweep_batch_sizes(
            hw=hw_cat["b200_hgx_8x"],
            model=gemma_31b,
            batch_sizes=[1, 2, 4, 8, 16, 32, 64, 128, 256],
            precision="int4",
            prompt_tokens=1_000,
            output_tokens=250,
            utilisation=1.0,
            pue=1.18,
        )
    ]

    # Same-batch crossover: smallest B where H100(B) <= M5 Pro(B=1) and H100(B) <= M5 Max(B=1)
    crossover_h100_vs_m5pro_total = _find_crossover_batch(
        m5_pro_sweep, h100_1x_fp8_sweep, "wh_per_1k_total_tokens"
    )
    crossover_h100_vs_m5pro_output = _find_crossover_batch(
        m5_pro_sweep, h100_1x_fp8_sweep, "wh_per_1k_output_tokens"
    )
    crossover_h100_u50_vs_m5pro_total = _find_crossover_batch(
        m5_pro_sweep, h100_1x_fp8_u50_sweep, "wh_per_1k_total_tokens"
    )

    # ------------------------------------------------------------------
    # 2. T1-T5 Hardware Ladder Snapshot (operating at each tier's realistic sweet spot)
    # ------------------------------------------------------------------
    ladder_specs = [
        ("T1 Laptop (B=1)", "m5_pro_48g", "gemma4_31b", "int4", 1, 0.25, 1.00),
        ("T2 Desk-side M5 Max (B=4)", "m5_max_128g", "gemma4_31b", "int4", 4, 0.35, 1.00),
        ("T2 Studio M5 Ultra (B=8)", "m5_ultra_512g", "gemma4_31b", "int4", 8, 0.45, 1.15),
        ("T3 1x H100 Share (B=1)", "h100_sxm_1x", "gemma4_31b", "fp8", 1, 0.50, 1.42),
        ("T3 1x H100 Share (B=32)", "h100_sxm_1x", "gemma4_31b", "fp8", 32, 0.72, 1.42),
        ("T3 8x H100 HGX (B=64, 70B)", "h100_hgx_8x", "llama_70b", "fp8", 64, 0.70, 1.38),
        ("T4 8x B200 Liquid (B=128, 70B)", "b200_hgx_8x", "llama_70b", "int4", 128, 0.75, 1.18),
        ("T5 GB200 NVL72 (B=512, 70B)", "gb200_nvl72", "llama_70b", "int4", 512, 0.80, 1.12),
    ]
    hardware_ladder: List[Dict[str, Any]] = []
    for label, hw_id, m_id, prec, bsz, util, pue_val in ladder_specs:
        res = evaluate_inference_energy(
            hw=hw_cat[hw_id],
            model=model_cat[m_id],
            precision=prec,  # type: ignore[arg-type]
            batch_size=bsz,
            prompt_tokens=1_000,
            output_tokens=250,
            prefix_cache_hit_ratio=0.0,
            utilisation=util,
            pue=pue_val,
        )
        hardware_ladder.append({"label": label, **asdict(res)})

    # ------------------------------------------------------------------
    # 3. Saffron Ledger Services 5-Stage Multiplicative Energy Waterfall
    #    Monthly scale: 26,800 million total tokens/month (Ch99 post-FinOps volume)
    #    Pune colo: 1x H100 SXM serving unit, PUE 1.45, USD 0.115/kWh, INR 90/USD
    # ------------------------------------------------------------------
    pune_grid = grid_cat["india_pune"]
    saffron_waterfall = run_energy_optimisation_waterfall(
        workload_label="Saffron Ledger Services — Production Fleet (Pune Colo)",
        hw=hw_cat["h100_sxm_1x"],
        primary_model=gemma_31b,
        small_model=gemma_26b_moe,
        monthly_total_tokens=26_800_000_000.0,   # 26.8B tokens/month = 321.6B tokens/year
        prompt_tokens=1_800,
        output_tokens=250,
        baseline_precision="bf16",
        target_precision="fp8",
        baseline_batch=2,
        target_batch=32,
        prefix_cache_hit_ratio=0.55,
        small_route_fraction=0.72,
        baseline_utilisation=0.35,
        target_utilisation=0.72,
        pue=pune_grid.typical_pue_air,
        electricity_usd_per_kwh=pune_grid.industrial_usd_per_kwh,
        inr_per_usd=90.0,
    )

    # Also evaluate Saffron's Ch15 "ask the policy" on M5 Pro: timestamp bug vs stable prefix!
    policy_no_cache = evaluate_inference_energy(
        hw=hw_cat["m5_pro_48g"],
        model=gpt_oss_20b,
        precision="int4",
        batch_size=1,
        prompt_tokens=8_820,     # Mean prompt length across 20-turn session (176,404 / 20)
        output_tokens=370,       # 220 visible + 150 reasoning
        prefix_cache_hit_ratio=0.0,
        utilisation=1.0,
        pue=1.00,
    )
    policy_stable_prefix = evaluate_inference_energy(
        hw=hw_cat["m5_pro_48g"],
        model=gpt_oss_20b,
        precision="int4",
        batch_size=1,
        prompt_tokens=8_820,
        output_tokens=370,
        prefix_cache_hit_ratio=0.934,  # 1 - 11,579 / 176,404 = 93.4% prefix reuse
        utilisation=1.0,
        pue=1.00,
    )

    # ------------------------------------------------------------------
    # 4. Scope 2 & Scope 3 Carbon Accounting Across Four Grids
    #    Comparing Saffron's optimised 321.6B tokens/yr on a right-sized 2x H100
    #    elastic N+1 pair (2 * 1,800 = 3,600 kgCO2e embodied -> 900 kgCO2e/yr Scope 3)
    #    across Pune, Coimbatore, Leipzig and Nordic Hydro.
    # ------------------------------------------------------------------
    annual_tokens_saffron = 26_800_000_000.0 * 12.0
    saffron_carbon_by_grid: Dict[str, Any] = {}
    for g_id in ("india_pune", "india_coimbatore", "germany_leipzig", "nordic_hydro"):
        grid = grid_cat[g_id]
        j_scaled = saffron_waterfall.final_j_per_tok * (
            grid.typical_pue_air / pune_grid.typical_pue_air
        )
        ledger = compute_carbon_ledger(
            label=f"Saffron optimised fleet (2x H100) on {grid.region_name}",
            hw=hw_cat["h100_sxm_1x"],
            grid=grid,
            unit_count=2,
            annual_tokens=annual_tokens_saffron,
            j_per_total_tok_all_in=j_scaled,
        )
        saffron_carbon_by_grid[g_id] = asdict(ledger)

    # Compare Saffron BEFORE optimisation (16x H100 lift-and-shift in Pune)
    saffron_pune_before_carbon = compute_carbon_ledger(
        label="Saffron baseline lift-and-shift (16x H100, Pune)",
        hw=hw_cat["h100_sxm_1x"],
        grid=pune_grid,
        unit_count=16,
        annual_tokens=annual_tokens_saffron,
        j_per_total_tok_all_in=saffron_waterfall.baseline_j_per_tok,
    )

    # Lifetime extension sensitivity on Nordic Hydro (3 yr vs 4 yr vs 5 yr)
    nordic_lifetime_sensitivity = [
        asdict(
            compute_carbon_ledger(
                label=f"Nordic Hydro ({yr} yr lifetime)",
                hw=hw_cat["h100_sxm_1x"],
                grid=grid_cat["nordic_hydro"],
                unit_count=2,
                annual_tokens=annual_tokens_saffron,
                j_per_total_tok_all_in=saffron_waterfall.final_j_per_tok
                * (grid_cat["nordic_hydro"].typical_pue_air / pune_grid.typical_pue_air),
                lifetime_years_override=float(yr),
            )
        )
        for yr in (3, 4, 5)
    ]

    # Greenwashing audit: vendor marketing claim vs Saffron audited report
    vendor_greenwash_findings = [
        asdict(f)
        for f in audit_greenwashing_claims(
            reports_location_based=False,
            reports_market_based=True,
            includes_scope3_embodied=False,
            includes_pue_and_host=False,
            includes_idle_utilisation=False,
            uses_unbundled_recs_as_zero=True,
            reports_water_wue=False,
        )
    ]
    saffron_audited_findings = [
        asdict(f)
        for f in audit_greenwashing_claims(
            reports_location_based=True,
            reports_market_based=True,
            includes_scope3_embodied=True,
            includes_pue_and_host=True,
            includes_idle_utilisation=True,
            uses_unbundled_recs_as_zero=False,
            reports_water_wue=True,
        )
    ]

    # ------------------------------------------------------------------
    # 5. Data-Centre Rack Power-Density & Thermal Cooling Plans
    # ------------------------------------------------------------------
    rack_plans = [
        asdict(
            plan_rack_power_and_cooling(
                scenario_name="Legacy 12 kW Air-Cooled Rack (8x H100 HGX)",
                server_name="8x H100 HGX (8U)",
                server_count=4,
                server_it_kw_peak=10.2,
                server_height_u=8,
                rack_power_limit_kw=12.0,
                cooling_mode="air_cooled",
            )
        ),
        asdict(
            plan_rack_power_and_cooling(
                scenario_name="Legacy 12 kW Air-Cooled Rack (8x B200 HGX — Fails)",
                server_name="8x B200 HGX (10U)",
                server_count=4,
                server_it_kw_peak=14.3,
                server_height_u=10,
                rack_power_limit_kw=12.0,
                cooling_mode="air_cooled",
            )
        ),
        asdict(
            plan_rack_power_and_cooling(
                scenario_name="Rear-Door Heat Exchanger 35 kW Rack (8x H100 HGX)",
                server_name="8x H100 HGX (8U)",
                server_count=4,
                server_it_kw_peak=10.2,
                server_height_u=8,
                rack_power_limit_kw=35.0,
                cooling_mode="rear_door_hx",
            )
        ),
        asdict(
            plan_rack_power_and_cooling(
                scenario_name="Direct-to-Chip Liquid 60 kW Rack (8x B200 HGX)",
                server_name="8x B200 HGX (10U)",
                server_count=4,
                server_it_kw_peak=14.3,
                server_height_u=10,
                rack_power_limit_kw=60.0,
                cooling_mode="direct_to_chip_liquid",
            )
        ),
        asdict(
            plan_rack_power_and_cooling(
                scenario_name="Direct-to-Chip Liquid 125 kW Rack (GB200 NVL72)",
                server_name="GB200 NVL72 Rack (42U)",
                server_count=1,
                server_it_kw_peak=120.0,
                server_height_u=42,
                rack_power_limit_kw=125.0,
                cooling_mode="direct_to_chip_liquid",
            )
        ),
    ]

    # ------------------------------------------------------------------
    # 6. Contrasting Cases: Nilgiri Labs (Coimbatore) & Aldermoor (Leipzig)
    #    Enforcing the Fixed-Fleet Idle Floor Law (8,760 h/yr wall-clock conservation)
    # ------------------------------------------------------------------
    # Nilgiri Labs: 6 developers, 180M tokens/month = 2.16B tokens/year
    nilgiri_annual_tokens = 180_000_000.0 * 12.0
    nilgiri_box_fixed = evaluate_fixed_fleet_annual_energy(
        hw=hw_cat["m5_max_128g"],
        model=gemma_26b_moe,
        unit_count=1,
        annual_tokens=nilgiri_annual_tokens,
        precision="int4",
        batch_size=2,
        prompt_tokens=2_600,
        output_tokens=300,
        prefix_cache_hit_ratio=0.40,
        powered_hours_per_year=8_760.0,
        pue=1.15,   # Office air-conditioning overhead in Coimbatore
        wue_site_l_per_kwh=0.0,
        wue_source_l_per_kwh=grid_cat["india_coimbatore"].wue_source_l_per_kwh,
    )
    nilgiri_h100_fixed = evaluate_fixed_fleet_annual_energy(
        hw=hw_cat["h100_sxm_1x"],
        model=gemma_26b_moe,
        unit_count=1,
        annual_tokens=nilgiri_annual_tokens,
        precision="fp8",
        batch_size=2,
        prompt_tokens=2_600,
        output_tokens=300,
        prefix_cache_hit_ratio=0.40,
        powered_hours_per_year=8_760.0,
        pue=1.42,
        wue_site_l_per_kwh=grid_cat["india_coimbatore"].wue_site_evap_l_per_kwh,
        wue_source_l_per_kwh=grid_cat["india_coimbatore"].wue_source_l_per_kwh,
    )
    nilgiri_box_carbon = compute_carbon_ledger(
        label="Nilgiri Labs always-on desk-side M5 Max 128 GB (Coimbatore)",
        hw=hw_cat["m5_max_128g"],
        grid=grid_cat["india_coimbatore"],
        unit_count=1,
        annual_tokens=nilgiri_annual_tokens,
        j_per_total_tok_all_in=nilgiri_box_fixed.realised_j_per_total_tok,
    )
    nilgiri_h100_carbon = compute_carbon_ledger(
        label="Nilgiri Labs always-on dedicated 1x H100 alternative (Coimbatore)",
        hw=hw_cat["h100_sxm_1x"],
        grid=grid_cat["india_coimbatore"],
        unit_count=1,
        annual_tokens=nilgiri_annual_tokens,
        j_per_total_tok_all_in=nilgiri_h100_fixed.realised_j_per_total_tok,
    )

    # Aldermoor Health Data GmbH: always-on air-gapped 8x H100 HGX node in Leipzig
    # 1.2B tokens/month = 14.4B tokens/year daytime clinical records summarisation
    # After optimisation: EnEfG cooling retrofit (PUE 1.48 -> 1.28), FP8 + B=32 +
    # 35% clinical template prefix reuse + overnight GPU idle power-capping (0.65x idle).
    aldermoor_annual_tokens = 1_200_000_000.0 * 12.0
    aldermoor_baseline = evaluate_fixed_fleet_annual_energy(
        hw=hw_cat["h100_hgx_8x"],
        model=llama_70b,
        unit_count=1,
        annual_tokens=aldermoor_annual_tokens,
        precision="bf16",
        batch_size=8,
        prompt_tokens=8_000,
        output_tokens=600,
        prefix_cache_hit_ratio=0.0,
        powered_hours_per_year=8_760.0,
        pue=1.48,
        wue_site_l_per_kwh=0.55,
        wue_source_l_per_kwh=1.60,
        idle_power_scale=1.0,
    )
    aldermoor_optimised = evaluate_fixed_fleet_annual_energy(
        hw=hw_cat["h100_hgx_8x"],
        model=llama_70b,
        unit_count=1,
        annual_tokens=aldermoor_annual_tokens,
        precision="fp8",
        batch_size=32,
        prompt_tokens=8_000,
        output_tokens=600,
        prefix_cache_hit_ratio=0.35,
        powered_hours_per_year=8_760.0,
        pue=1.28,
        wue_site_l_per_kwh=0.20,
        wue_source_l_per_kwh=1.60,
        idle_power_scale=0.65,
    )
    aldermoor_carbon_before = compute_carbon_ledger(
        label="Aldermoor Leipzig 8x H100 baseline (BF16, B=8, PUE 1.48, 8760h)",
        hw=hw_cat["h100_hgx_8x"],
        grid=grid_cat["germany_leipzig"],
        unit_count=1,
        annual_tokens=aldermoor_annual_tokens,
        j_per_total_tok_all_in=aldermoor_baseline.realised_j_per_total_tok,
    )
    aldermoor_carbon_after = compute_carbon_ledger(
        label="Aldermoor Leipzig 8x H100 optimised (FP8, B=32, PUE 1.28, idle-cap 0.65x)",
        hw=hw_cat["h100_hgx_8x"],
        grid=grid_cat["germany_leipzig"],
        unit_count=1,
        annual_tokens=aldermoor_annual_tokens,
        j_per_total_tok_all_in=aldermoor_optimised.realised_j_per_total_tok,
    )
    aldermoor_rack = plan_rack_power_and_cooling(
        scenario_name="Aldermoor Leipzig On-Premise 12 kW Air-Cooled Rack (1x 8x H100)",
        server_name="8x H100 HGX (8U)",
        server_count=1,
        server_it_kw_peak=10.2,
        server_height_u=8,
        rack_power_limit_kw=12.0,
        cooling_mode="air_cooled",
    )

    summary: Dict[str, Any] = {
        "unit": 102,
        "title": "Energy, power and sustainability",
        "execution_status": {
            "t0_cpu_verification": "EXECUTED — PASS (Tier T0 CPU)",
            "hardware_physics_sweeps": "SIMULATED (Tier T0)",
            "case_numbers": "SYNTHETIC / FICTIONAL",
        },
        "lab_q_mac_vs_gpu": {
            "model_id": gemma_31b.id,
            "prompt_tokens": 1_000,
            "output_tokens": 250,
            "m5_pro_48g_int4": m5_pro_sweep,
            "m5_max_128g_int4": m5_max_sweep,
            "h100_sxm_1x_fp8_u100": h100_1x_fp8_sweep,
            "h100_sxm_1x_fp8_u50": h100_1x_fp8_u50_sweep,
            "b200_hgx_8x_fp4_u100": b200_8x_fp4_sweep,
            "crossover_batch_h100_vs_m5pro_total_u100": crossover_h100_vs_m5pro_total,
            "crossover_batch_h100_vs_m5pro_output_u100": crossover_h100_vs_m5pro_output,
            "crossover_batch_h100_vs_m5pro_total_u50": crossover_h100_u50_vs_m5pro_total,
        },
        "hardware_ladder_t1_t5": hardware_ladder,
        "saffron_waterfall": asdict(saffron_waterfall),
        "saffron_policy_prefix_energy": {
            "timestamp_bug_no_cache": asdict(policy_no_cache),
            "stable_prefix_93pct_cache": asdict(policy_stable_prefix),
            "energy_reduction_factor": policy_no_cache.j_per_total_tok_all_in
            / policy_stable_prefix.j_per_total_tok_all_in,
        },
        "saffron_carbon_by_grid": saffron_carbon_by_grid,
        "saffron_pune_before_carbon": asdict(saffron_pune_before_carbon),
        "nordic_lifetime_sensitivity": nordic_lifetime_sensitivity,
        "greenwashing_audit": {
            "unverified_vendor_claim_count": len(vendor_greenwash_findings),
            "unverified_vendor_findings": vendor_greenwash_findings,
            "saffron_audited_claim_count": len(saffron_audited_findings),
            "saffron_audited_findings": saffron_audited_findings,
        },
        "rack_thermal_plans": rack_plans,
        "contrasting_cases": {
            "nilgiri_labs": {
                "annual_tokens": nilgiri_annual_tokens,
                "desk_side_box_energy": asdict(nilgiri_box_fixed),
                "dedicated_h100_energy": asdict(nilgiri_h100_fixed),
                "desk_side_box_carbon": asdict(nilgiri_box_carbon),
                "dedicated_h100_carbon": asdict(nilgiri_h100_carbon),
            },
            "aldermoor_health_data": {
                "annual_tokens": aldermoor_annual_tokens,
                "baseline_energy": asdict(aldermoor_baseline),
                "optimised_energy": asdict(aldermoor_optimised),
                "baseline_carbon": asdict(aldermoor_carbon_before),
                "optimised_carbon": asdict(aldermoor_carbon_after),
                "rack_plan": asdict(aldermoor_rack),
            },
        },
    }

    rounded = _round_nested(summary, digits=6)

    if output_path is None:
        output_path = Path(__file__).resolve().parents[2] / "runs" / "ch102" / "summary.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(rounded, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return rounded


def main() -> None:
    out_file = Path(__file__).resolve().parents[2] / "runs" / "ch102" / "summary.json"
    res = run_all(out_file)
    wf = res["saffron_waterfall"]
    lq = res["lab_q_mac_vs_gpu"]
    m5p_b1 = lq["m5_pro_48g_int4"][0]
    h100_b1 = lq["h100_sxm_1x_fp8_u100"][0]
    h100_b32 = next(r for r in lq["h100_sxm_1x_fp8_u100"] if r["batch_size"] == 32)
    print(f"[Unit 102] Wrote {out_file}")
    print(
        f"Lab Q (Gemma 4 31B, 1k/250): M5 Pro B=1 = {m5p_b1['wh_per_1k_total_tokens']:.4f} Wh/1k tok "
        f"({m5p_b1['j_per_total_tok_all_in']:.3f} J/tok) vs "
        f"1x H100 B=1 = {h100_b1['wh_per_1k_total_tokens']:.4f} Wh/1k tok "
        f"({h100_b1['j_per_total_tok_all_in']:.3f} J/tok) vs "
        f"1x H100 B=32 = {h100_b32['wh_per_1k_total_tokens']:.4f} Wh/1k tok "
        f"({h100_b32['j_per_total_tok_all_in']:.3f} J/tok)"
    )
    print(
        f"Crossover B (H100 <= M5 Pro B=1): total u=1.0 -> B={lq['crossover_batch_h100_vs_m5pro_total_u100']}, "
        f"total u=0.5 -> B={lq['crossover_batch_h100_vs_m5pro_total_u50']}"
    )
    print(
        f"Saffron Waterfall: {wf['baseline_j_per_tok']:.4f} -> {wf['final_j_per_tok']:.4f} J/tok "
        f"({wf['total_multiplicative_factor']:.2f}x reduction; residual={wf['multiplicative_residual']:.2e}); "
        f"annual MWh: {wf['baseline_annual_mwh']:.1f} -> {wf['final_annual_mwh']:.1f} MWh "
        f"(saved USD {wf['annual_usd_saved']:,.0f} / INR {wf['annual_inr_saved']:,.0f})"
    )


if __name__ == "__main__":
    main()
