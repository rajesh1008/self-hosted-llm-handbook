"""Comprehensive pytest suite for Unit 102 (shlh.energy package & Lab Q runner)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from labs.ch102.run_ch102 import run_all
from shlh.energy import (
    BYTES_PER_GB_DEC,
    BYTES_PER_GIB_BIN,
    JOULES_PER_WH,
    HardwareProfile,
    ModelProfile,
    audit_greenwashing_claims,
    build_grid_catalog,
    build_hardware_catalog,
    build_model_catalog,
    compute_carbon_ledger,
    evaluate_fixed_fleet_annual_energy,
    evaluate_inference_energy,
    plan_rack_power_and_cooling,
    routed_j_per_token,
    run_energy_optimisation_waterfall,
    sweep_batch_sizes,
)


def test_hardware_and_model_catalog_consistency() -> None:
    hw_cat = build_hardware_catalog()
    model_cat = build_model_catalog()
    assert {"m5_pro_48g", "m5_max_128g", "m5_ultra_512g", "h100_sxm_1x", "h100_hgx_8x", "b200_hgx_8x", "gb200_nvl72"} <= set(hw_cat)
    assert {"small_8b", "gpt_oss_20b", "gemma4_26b_a4b", "gemma4_31b", "llama_70b"} <= set(model_cat)
    # Verify Chapter 15 M5 Pro achieved prefill FLOP/s matches 21.8 TFLOP/s
    m5_pro = hw_cat["m5_pro_48g"]
    assert math.isclose(m5_pro.effective_flops_per_s("bf16") / 1e12, 21.8, rel_tol=1e-6)
    # Verify decimal GB vs binary GiB conversion
    h100 = hw_cat["h100_sxm_1x"]
    assert math.isclose(h100.memory_gb_decimal, h100.memory_gib * BYTES_PER_GIB_BIN / BYTES_PER_GB_DEC, rel_tol=1e-9)
    assert 79.9 < h100.memory_gb_decimal < 80.1


def test_gemma4_31b_kv_cache_matches_chapter8_hybrid_formula() -> None:
    gemma = build_model_catalog()["gemma4_31b"]
    # Chapter 8 exact figure: 0.839 GB fixed + 40,960 B/tok * 44,500 = 2.66172 GB decimal
    kv_bytes = gemma.kv_bytes_for_context(44_500, "bf16")
    assert math.isclose(kv_bytes / 1e9, 2.66172, rel_tol=1e-5)
    # FP8 KV cache halves the footprint
    assert math.isclose(gemma.kv_bytes_for_context(44_500, "fp8"), 0.5 * kv_bytes, rel_tol=1e-9)


def test_energy_shares_and_power_bounds_conservation() -> None:
    hw = build_hardware_catalog()["h100_sxm_1x"]
    model = build_model_catalog()["gemma4_31b"]
    res = evaluate_inference_energy(
        hw=hw,
        model=model,
        precision="fp8",
        batch_size=16,
        prompt_tokens=1_000,
        output_tokens=250,
        utilisation=0.65,
        pue=1.42,
    )
    assert math.isclose(res.share_prefill + res.share_decode + res.share_idle, 1.0, abs_tol=1e-9)
    assert hw.active_decode_b1_accel_w <= res.accel_decode_w <= hw.active_prefill_accel_w
    assert hw.active_decode_b1_accel_w <= res.accel_prefill_w <= hw.active_prefill_accel_w
    assert math.isclose(res.wh_per_1k_total_tokens, res.j_per_total_tok_all_in * 1_000.0 / JOULES_PER_WH, rel_tol=1e-9)
    assert math.isclose(
        res.j_per_total_tok_all_in,
        res.j_per_total_tok_active + res.j_per_total_tok_idle_overhead,
        rel_tol=1e-9,
    )


def test_lab_q_mac_vs_h100_crossover_physics() -> None:
    hw_cat = build_hardware_catalog()
    gemma = build_model_catalog()["gemma4_31b"]
    m5_b1 = evaluate_inference_energy(hw_cat["m5_pro_48g"], gemma, precision="int4", batch_size=1, prompt_tokens=1_000, output_tokens=250, pue=1.00)
    h100_b1 = evaluate_inference_energy(hw_cat["h100_sxm_1x"], gemma, precision="fp8", batch_size=1, prompt_tokens=1_000, output_tokens=250, pue=1.42)
    h100_b32 = evaluate_inference_energy(hw_cat["h100_sxm_1x"], gemma, precision="fp8", batch_size=32, prompt_tokens=1_000, output_tokens=250, pue=1.42)

    # At B=1, MacBook M5 Pro decisively beats a data-centre H100 on energy per token
    assert m5_b1.wh_per_1k_total_tokens < h100_b1.wh_per_1k_total_tokens
    assert h100_b1.wh_per_1k_total_tokens / m5_b1.wh_per_1k_total_tokens > 3.0
    # At B=32, H100 decisively beats M5 Pro B=1
    assert h100_b32.wh_per_1k_total_tokens < m5_b1.wh_per_1k_total_tokens
    assert m5_b1.wh_per_1k_total_tokens / h100_b32.wh_per_1k_total_tokens > 3.5


def test_batch_size_sweep_monotonic_energy_improvement() -> None:
    hw = build_hardware_catalog()["h100_sxm_1x"]
    model = build_model_catalog()["gemma4_31b"]
    sweep = sweep_batch_sizes(hw, model, [1, 2, 4, 8, 16, 32, 64], precision="fp8")
    j_vals = [r.j_per_total_tok_all_in for r in sweep]
    assert all(j_vals[i] > j_vals[i + 1] for i in range(len(j_vals) - 1))
    # Memory requirement grows monotonically with batch size
    mems = [r.required_memory_gib for r in sweep]
    assert all(mems[i] < mems[i + 1] for i in range(len(mems) - 1))


def test_memory_overflow_flagged_at_extreme_batch() -> None:
    hw = build_hardware_catalog()["h100_sxm_1x"]
    model = build_model_catalog()["gemma4_31b"]
    res_ok = evaluate_inference_energy(hw, model, precision="fp8", batch_size=64, prompt_tokens=1_000, output_tokens=250)
    res_oom = evaluate_inference_energy(hw, model, precision="fp8", batch_size=128, prompt_tokens=1_000, output_tokens=250)
    assert res_ok.fits_memory is True
    assert res_oom.fits_memory is False
    assert res_oom.required_memory_gib > hw.memory_gib


def test_prefix_caching_reduces_prefill_time_and_energy() -> None:
    hw = build_hardware_catalog()["m5_pro_48g"]
    model = build_model_catalog()["gpt_oss_20b"]
    cold = evaluate_inference_energy(hw, model, precision="int4", batch_size=1, prompt_tokens=8_000, output_tokens=300, prefix_cache_hit_ratio=0.0)
    warm = evaluate_inference_energy(hw, model, precision="int4", batch_size=1, prompt_tokens=8_000, output_tokens=300, prefix_cache_hit_ratio=0.90)
    assert warm.prefill_time_s < cold.prefill_time_s * 0.25
    assert warm.j_per_total_tok_all_in < cold.j_per_total_tok_all_in


def test_wue_direct_and_indirect_water_scaling() -> None:
    hw = build_hardware_catalog()["h100_sxm_1x"]
    model = build_model_catalog()["gemma4_31b"]
    evap = evaluate_inference_energy(hw, model, precision="fp8", batch_size=16, pue=1.35, wue_site_l_per_kwh=1.80, wue_source_l_per_kwh=3.20)
    closed = evaluate_inference_energy(hw, model, precision="fp8", batch_size=16, pue=1.50, wue_site_l_per_kwh=0.20, wue_source_l_per_kwh=3.20)
    # Closed-loop saves direct site water even with higher PUE
    assert closed.water_site_ml_per_1k_total_tokens < evap.water_site_ml_per_1k_total_tokens
    assert evap.water_total_ml_per_1k_total_tokens > evap.water_site_ml_per_1k_total_tokens


def test_fixed_fleet_idle_floor_law_conservation() -> None:
    hw = build_hardware_catalog()["h100_hgx_8x"]
    model = build_model_catalog()["llama_70b"]
    fixed = evaluate_fixed_fleet_annual_energy(
        hw=hw,
        model=model,
        unit_count=1,
        annual_tokens=14_400_000_000.0,
        precision="bf16",
        batch_size=8,
        prompt_tokens=8_000,
        output_tokens=600,
        powered_hours_per_year=8_760.0,
        pue=1.48,
    )
    # Idle floor: facility_idle_w * 8760 / 1000
    expected_idle_w = hw.facility_power_w(hw.idle_accel_w, hw.host_idle_w, pue=1.48)
    idle_floor_kwh = expected_idle_w * 8_760.0 / 1_000.0
    assert fixed.capacity_feasible is True
    assert fixed.annual_total_kwh > idle_floor_kwh * 0.90
    assert math.isclose(fixed.annual_active_kwh + fixed.annual_idle_kwh, fixed.annual_total_kwh, rel_tol=1e-9)
    assert fixed.idle_energy_share_pct > 75.0


def test_fixed_fleet_detects_undersized_capacity() -> None:
    hw = build_hardware_catalog()["m5_pro_48g"]
    model = build_model_catalog()["gemma4_31b"]
    # Requesting 10 trillion tokens/yr on one laptop exceeds 8,760 hours of active capacity
    overloaded = evaluate_fixed_fleet_annual_energy(
        hw=hw,
        model=model,
        unit_count=1,
        annual_tokens=1e13,
        precision="int4",
        batch_size=1,
        powered_hours_per_year=8_760.0,
    )
    assert overloaded.capacity_feasible is False
    assert overloaded.realised_utilisation > 1.0
    assert overloaded.idle_unit_hours_per_year == 0.0


def test_saffron_waterfall_zero_residual_closure() -> None:
    hw = build_hardware_catalog()["h100_sxm_1x"]
    m_cat = build_model_catalog()
    wf = run_energy_optimisation_waterfall(
        workload_label="Test Waterfall",
        hw=hw,
        primary_model=m_cat["gemma4_31b"],
        small_model=m_cat["gemma4_26b_a4b"],
        monthly_total_tokens=26_800_000_000.0,
    )
    assert len(wf.stages) == 5
    assert wf.multiplicative_residual < 1e-9
    assert wf.additive_residual_j_per_tok < 1e-9
    assert wf.total_multiplicative_factor > 20.0
    assert all(s.step_reduction_factor > 1.0 for s in wf.stages)
    assert math.isclose(wf.baseline_annual_mwh - wf.final_annual_mwh, wf.annual_mwh_saved, rel_tol=1e-9)


def test_routing_boundary_conditions() -> None:
    hw = build_hardware_catalog()["h100_sxm_1x"]
    m_cat = build_model_catalog()
    big = evaluate_inference_energy(hw, m_cat["gemma4_31b"], precision="fp8", batch_size=32, prompt_tokens=1_000, output_tokens=250)
    small = evaluate_inference_energy(hw, m_cat["gemma4_26b_a4b"], precision="fp8", batch_size=32, prompt_tokens=1_000, output_tokens=250)
    assert math.isclose(routed_j_per_token(big, small, 0.0, 0.0), big.j_per_total_tok_all_in, rel_tol=1e-9)
    assert math.isclose(routed_j_per_token(big, small, 1.0, 0.0), small.j_per_total_tok_all_in, rel_tol=1e-9)
    mid = routed_j_per_token(big, small, 0.5, 0.05)
    assert small.j_per_total_tok_all_in < mid < big.j_per_total_tok_all_in + 0.001


def test_carbon_accounting_grid_dominance_flip() -> None:
    hw = build_hardware_catalog()["h100_sxm_1x"]
    grids = build_grid_catalog()
    pune = compute_carbon_ledger("Pune", hw, grids["india_pune"], unit_count=2, annual_tokens=321.6e9, j_per_total_tok_all_in=0.083)
    nordic = compute_carbon_ledger("Nordic", hw, grids["nordic_hydro"], unit_count=2, annual_tokens=321.6e9, j_per_total_tok_all_in=0.065)

    # On Pune coal-heavy grid, Scope 2 location dominates (> 75%)
    assert pune.scope3_share_of_location_total_pct < 25.0
    assert pune.scope2_location_kg_per_year > pune.scope2_market_rec_kg_per_year * 5.0
    # On Nordic hydro grid, Scope 3 embodied carbon dominates (> 80%)
    assert nordic.scope3_share_of_location_total_pct > 80.0
    assert nordic.total_location_plus_scope3_kg_per_year < pune.total_location_plus_scope3_kg_per_year * 0.25


def test_carbon_lifetime_extension_monotonic() -> None:
    hw = build_hardware_catalog()["h100_sxm_1x"]
    nordic = build_grid_catalog()["nordic_hydro"]
    c3 = compute_carbon_ledger("3y", hw, nordic, 2, 321.6e9, 0.065, lifetime_years_override=3.0)
    c4 = compute_carbon_ledger("4y", hw, nordic, 2, 321.6e9, 0.065, lifetime_years_override=4.0)
    c5 = compute_carbon_ledger("5y", hw, nordic, 2, 321.6e9, 0.065, lifetime_years_override=5.0)
    assert c3.scope3_embodied_kg_per_year > c4.scope3_embodied_kg_per_year > c5.scope3_embodied_kg_per_year
    # Extending 3 -> 5 years cuts embodied carbon by exactly 40%
    assert math.isclose(c5.scope3_embodied_kg_per_year / c3.scope3_embodied_kg_per_year, 0.60, rel_tol=1e-9)


def test_greenwashing_auditor_flags_and_passes() -> None:
    bad = audit_greenwashing_claims(
        reports_location_based=False,
        reports_market_based=True,
        includes_scope3_embodied=False,
        includes_pue_and_host=False,
        includes_idle_utilisation=False,
        uses_unbundled_recs_as_zero=True,
        reports_water_wue=False,
    )
    codes = {f.code for f in bad}
    assert {"GW-01", "GW-02", "GW-03", "GW-04", "GW-05", "GW-06"} <= codes

    clean = audit_greenwashing_claims(
        reports_location_based=True,
        reports_market_based=True,
        includes_scope3_embodied=True,
        includes_pue_and_host=True,
        includes_idle_utilisation=True,
        uses_unbundled_recs_as_zero=False,
        reports_water_wue=True,
    )
    assert clean == []


def test_rack_planner_stranded_space_and_infeasibility() -> None:
    h100_air = plan_rack_power_and_cooling("H100 Air", "8x H100", 4, 10.2, 8, 12.0, "air_cooled")
    assert h100_air.feasible_in_rack_envelope is True
    assert h100_air.servers_per_rack_actual == 1
    assert h100_air.racks_required == 4
    assert h100_air.stranded_u_per_rack == 34
    assert h100_air.liquid_flow_lpm_per_rack == 0.0

    b200_air = plan_rack_power_and_cooling("B200 Air", "8x B200", 4, 14.3, 10, 12.0, "air_cooled")
    assert b200_air.feasible_in_rack_envelope is False
    assert b200_air.servers_per_rack_actual == 0


def test_rack_planner_liquid_cooling_and_breaker_derating() -> None:
    gb200 = plan_rack_power_and_cooling("GB200 NVL72", "GB200 NVL72", 1, 120.0, 42, 125.0, "direct_to_chip_liquid")
    assert gb200.feasible_in_rack_envelope is True
    assert gb200.stranded_u_per_rack == 0
    assert gb200.liquid_heat_capture_fraction == 0.85
    assert 150.0 < gb200.liquid_flow_lpm_per_rack < 160.0
    # NEC/IEC 80% derating rule: breaker >= failover_amps / 0.80
    assert gb200.recommended_breaker_amps >= gb200.required_amps_per_feed_failover / 0.80


def test_validation_errors_on_invalid_inputs() -> None:
    hw = build_hardware_catalog()["h100_sxm_1x"]
    model = build_model_catalog()["gemma4_31b"]

    with pytest.raises(ValueError):
        evaluate_inference_energy(hw, model, batch_size=0)
    with pytest.raises(ValueError):
        evaluate_inference_energy(hw, model, utilisation=0.0)
    with pytest.raises(ValueError):
        evaluate_inference_energy(hw, model, utilisation=1.2)
    with pytest.raises(ValueError):
        evaluate_inference_energy(hw, model, pue=0.95)
    with pytest.raises(ValueError):
        evaluate_inference_energy(hw, model, prefix_cache_hit_ratio=1.5)
    with pytest.raises(ValueError):
        plan_rack_power_and_cooling("Bad", "Srv", 1, 10.0, 8, 12.0, "cryogenic")
    with pytest.raises(ValueError):
        ModelProfile("bad", "Bad", total_params_b=10.0, active_params_b=12.0, num_layers=10, full_attn_layers=10, hidden_size=1024, kv_bytes_per_token_bf16=1000.0)
    with pytest.raises(ValueError):
        HardwareProfile("bad", "Bad", "T1", 1, 16, 100, 10, 10, 10, 50, 40, 20, 5, 10, 5, 1.2, 1.0, 0, 0, 100, 4, 0.8, 0.5, "ambient_air")


def test_lab_runner_schema_and_determinism(tmp_path: Path) -> None:
    out1 = tmp_path / "run1.json"
    out2 = tmp_path / "run2.json"
    r1 = run_all(out1)
    r2 = run_all(out2)
    assert out1.read_text(encoding="utf-8") == out2.read_text(encoding="utf-8")

    loaded = json.loads(out1.read_text(encoding="utf-8"))
    assert loaded["unit"] == 102
    assert loaded["execution_status"]["t0_cpu_verification"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert loaded["execution_status"]["hardware_physics_sweeps"] == "SIMULATED (Tier T0)"
    assert loaded["lab_q_mac_vs_gpu"]["crossover_batch_h100_vs_m5pro_total_u100"] == 4
    assert loaded["lab_q_mac_vs_gpu"]["crossover_batch_h100_vs_m5pro_total_u50"] == 8
    assert loaded["greenwashing_audit"]["unverified_vendor_claim_count"] == 6
    assert loaded["greenwashing_audit"]["saffron_audited_claim_count"] == 0
    assert loaded["contrasting_cases"]["nilgiri_labs"]["desk_side_box_carbon"]["total_location_plus_scope3_kg_per_year"] < (
        loaded["contrasting_cases"]["nilgiri_labs"]["dedicated_h100_carbon"]["total_location_plus_scope3_kg_per_year"] * 0.10
    )
    assert r1["saffron_waterfall"]["multiplicative_residual"] == 0.0
