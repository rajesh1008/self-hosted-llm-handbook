"""Scope 2 & Scope 3 carbon accounting, greenwashing audit, and rack power/thermal planner.

Implements:
  1. Regional grid profiles (Pune/Maharashtra, Coimbatore/Tamil Nadu, Leipzig/Germany,
     Nordic Hydro) with explicit Location-Based vs Market-Based Scope 2 intensity.
  2. Honest Scope 3 embodied carbon amortisation across hardware lifetime and tokens served.
  3. Greenwashing fallacy detector flagging unbundled RECs, omitted PUE/host power,
     omitted Scope 3, and peak-batch cherry-picking.
  4. Data-centre rack power-density, stranded U-space, airflow (CFM / m^3/s),
     direct-to-chip liquid coolant flow (L/min), and dual A+B PDU breaker planner.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from shlh.energy.physics import JOULES_PER_KWH, HardwareProfile

SECONDS_PER_YEAR: float = 365.0 * 24.0 * 3_600.0


@dataclass(frozen=True)
class GridProfile:
    """Regional electricity grid carbon intensity, water intensity and tariff baseline."""

    id: str
    region_name: str
    location_based_gco2e_per_kwh: float    # Physical grid average (GHG Protocol Scope 2)
    market_based_rec_gco2e_per_kwh: float  # Claimed intensity under annual unbundled RECs
    hourly_24x7_cfe_gco2e_per_kwh: float   # Time-matched 24/7 hourly CFE residual intensity
    typical_pue_air: float
    typical_pue_liquid: float
    wue_site_evap_l_per_kwh: float         # On-site cooling tower WUE
    wue_site_closed_l_per_kwh: float       # Closed-loop / dry cooler WUE
    wue_source_l_per_kwh: float            # Upstream power-plant water intensity
    industrial_usd_per_kwh: float
    regulatory_notes: str = ""

    def __post_init__(self) -> None:
        if self.location_based_gco2e_per_kwh < 0 or self.market_based_rec_gco2e_per_kwh < 0:
            raise ValueError("Grid carbon intensities must be non-negative")
        if self.typical_pue_air < 1.0 or self.typical_pue_liquid < 1.0:
            raise ValueError("PUE must be >= 1.0")


@dataclass(frozen=True)
class CarbonAccountingResult:
    """Full Scope 2 (location & market) + Scope 3 (embodied) carbon ledger."""

    label: str
    grid_id: str
    hardware_id: str
    unit_count: int
    annual_tokens: float
    j_per_total_tok_all_in: float
    annual_facility_kwh: float

    # Operational Scope 2 (kgCO2e/year and gCO2e per 1,000 tokens)
    scope2_location_kg_per_year: float
    scope2_market_rec_kg_per_year: float
    scope2_hourly_cfe_kg_per_year: float
    scope2_location_g_per_1k_tok: float
    scope2_market_rec_g_per_1k_tok: float
    scope2_hourly_cfe_g_per_1k_tok: float

    # Embodied Scope 3 (amortised over hardware lifetime_years)
    total_embodied_kg_co2e: float
    lifetime_years: float
    scope3_embodied_kg_per_year: float
    scope3_embodied_g_per_1k_tok: float

    # Combined lifecycle totals
    total_location_plus_scope3_kg_per_year: float
    total_location_plus_scope3_g_per_1k_tok: float
    total_hourly_cfe_plus_scope3_kg_per_year: float
    total_hourly_cfe_plus_scope3_g_per_1k_tok: float

    # Structural dominance & greenwashing gap
    scope3_share_of_location_total_pct: float
    claimed_vs_physical_understatement_pct: float  # How much market-REC-only hides vs S2-loc+S3


@dataclass(frozen=True)
class GreenwashingFinding:
    """Structured audit finding for a misleading sustainability claim."""

    code: str
    severity: str       # HIGH | MEDIUM
    claim_pattern: str
    correction: str


@dataclass(frozen=True)
class RackThermalPlan:
    """Data-centre rack power-density, cooling airflow/liquid flow and stranded-U plan."""

    scenario_name: str
    server_name: str
    server_count: int
    server_it_kw_peak: float
    server_height_u: int
    rack_height_u: int
    rack_power_limit_kw: float          # Nominal usable IT power budget per rack
    cooling_mode: str                   # air_cooled | rear_door_hx | direct_to_chip_liquid
    delta_t_k: float                    # Coolant/air temperature rise (K = deg C)

    servers_per_rack_by_power: int
    servers_per_rack_by_space: int
    servers_per_rack_actual: int
    racks_required: int
    used_u_per_rack: int
    stranded_u_per_rack: int
    stranded_u_pct: float
    actual_kw_per_rack: float
    total_it_kw: float

    # Thermal transport requirements per rack
    airflow_m3_per_s_per_rack: float    # Air cooling volumetric flow (m^3/s)
    airflow_cfm_per_rack: float         # Cubic feet per minute (CFM)
    liquid_flow_lpm_per_rack: float     # Direct-to-chip water/glycol flow (L/min)
    liquid_heat_capture_fraction: float # Fraction of heat captured by liquid loop (0 for air)
    residual_air_kw_per_rack: float

    # Electrical distribution (dual A+B redundant feeds, 80% NEC/IEC continuous derating)
    feed_voltage_v: float
    three_phase: bool
    required_amps_per_feed_failover: float
    recommended_breaker_amps: int       # Standard PDU breaker tier (30/60/100/200/400 A)
    feasible_in_rack_envelope: bool
    feasibility_note: str


def build_grid_catalog() -> Dict[str, GridProfile]:
    """Illustrative 2026 planning grid profiles (CEA/Ember/UBA/Nordic ranges)."""
    grids = [
        GridProfile(
            id="india_pune",
            region_name="India — Pune / Maharashtra (Western Grid)",
            location_based_gco2e_per_kwh=710.0,
            market_based_rec_gco2e_per_kwh=65.0,
            hourly_24x7_cfe_gco2e_per_kwh=260.0,
            typical_pue_air=1.45,
            typical_pue_liquid=1.20,
            wue_site_evap_l_per_kwh=1.80,
            wue_site_closed_l_per_kwh=0.25,
            wue_source_l_per_kwh=3.20,
            industrial_usd_per_kwh=0.115,
            regulatory_notes="High thermal coal share; summer ambient 38-42 C drives evaporative WUE or chiller PUE penalty.",
        ),
        GridProfile(
            id="india_coimbatore",
            region_name="India — Coimbatore / Tamil Nadu (Southern Grid)",
            location_based_gco2e_per_kwh=540.0,
            market_based_rec_gco2e_per_kwh=55.0,
            hourly_24x7_cfe_gco2e_per_kwh=190.0,
            typical_pue_air=1.42,
            typical_pue_liquid=1.18,
            wue_site_evap_l_per_kwh=1.65,
            wue_site_closed_l_per_kwh=0.22,
            wue_source_l_per_kwh=2.80,
            industrial_usd_per_kwh=0.105,
            regulatory_notes="Higher wind/solar penetration than Western Grid; Nilgiri Labs office location.",
        ),
        GridProfile(
            id="germany_leipzig",
            region_name="Germany — Leipzig / Saxony (DE-LU Bidding Zone)",
            location_based_gco2e_per_kwh=340.0,
            market_based_rec_gco2e_per_kwh=25.0,
            hourly_24x7_cfe_gco2e_per_kwh=115.0,
            typical_pue_air=1.32,
            typical_pue_liquid=1.15,
            wue_site_evap_l_per_kwh=0.55,
            wue_site_closed_l_per_kwh=0.15,
            wue_source_l_per_kwh=1.60,
            industrial_usd_per_kwh=0.220,
            regulatory_notes="Subject to EU CSRD/ESRS E1 dual Scope 2 reporting and German EnEfG PUE & waste-heat rules.",
        ),
        GridProfile(
            id="nordic_hydro",
            region_name="Nordic Hydro — Norway / Northern Sweden",
            location_based_gco2e_per_kwh=25.0,
            market_based_rec_gco2e_per_kwh=10.0,
            hourly_24x7_cfe_gco2e_per_kwh=15.0,
            typical_pue_air=1.14,
            typical_pue_liquid=1.08,
            wue_site_evap_l_per_kwh=0.10,
            wue_site_closed_l_per_kwh=0.05,
            wue_source_l_per_kwh=0.40,
            industrial_usd_per_kwh=0.065,
            regulatory_notes="Near-zero Scope 2 intensity; Scope 3 embodied hardware carbon dominates lifecycle footprint.",
        ),
    ]
    return {g.id: g for g in grids}


def compute_carbon_ledger(
    label: str,
    hw: HardwareProfile,
    grid: GridProfile,
    unit_count: int,
    annual_tokens: float,
    j_per_total_tok_all_in: float,
    lifetime_years_override: Optional[float] = None,
) -> CarbonAccountingResult:
    """Compute honest Scope 2 (location, market-REC, 24/7 CFE) + Scope 3 embodied ledger."""
    if unit_count <= 0:
        raise ValueError("unit_count must be positive")
    if annual_tokens <= 0.0:
        raise ValueError("annual_tokens must be positive")
    if j_per_total_tok_all_in <= 0.0:
        raise ValueError("j_per_total_tok_all_in must be positive")

    lifetime = hw.lifetime_years if lifetime_years_override is None else lifetime_years_override
    if lifetime <= 0.0:
        raise ValueError("lifetime_years must be positive")

    annual_kwh = (j_per_total_tok_all_in * annual_tokens) / JOULES_PER_KWH

    s2_loc_kg = annual_kwh * grid.location_based_gco2e_per_kwh / 1_000.0
    s2_mkt_kg = annual_kwh * grid.market_based_rec_gco2e_per_kwh / 1_000.0
    s2_cfe_kg = annual_kwh * grid.hourly_24x7_cfe_gco2e_per_kwh / 1_000.0

    total_emb_kg = hw.embodied_kg_co2e * unit_count
    s3_kg_yr = total_emb_kg / lifetime

    tot_loc_kg = s2_loc_kg + s3_kg_yr
    tot_cfe_kg = s2_cfe_kg + s3_kg_yr

    # Convert kg/year to g per 1,000 tokens: (kg * 1000 g/kg) / (annual_tokens / 1000)
    scale_g_per_1k = 1_000_000.0 / annual_tokens
    s2_loc_g1k = s2_loc_kg * scale_g_per_1k
    s2_mkt_g1k = s2_mkt_kg * scale_g_per_1k
    s2_cfe_g1k = s2_cfe_kg * scale_g_per_1k
    s3_g1k = s3_kg_yr * scale_g_per_1k
    tot_loc_g1k = tot_loc_kg * scale_g_per_1k
    tot_cfe_g1k = tot_cfe_kg * scale_g_per_1k

    s3_share_pct = (s3_kg_yr / tot_loc_kg) * 100.0 if tot_loc_kg > 0 else 0.0
    # If an organisation reports ONLY market-based REC Scope 2 and omits Scope 3:
    understatement_pct = ((tot_loc_kg - s2_mkt_kg) / tot_loc_kg) * 100.0 if tot_loc_kg > 0 else 0.0

    return CarbonAccountingResult(
        label=label,
        grid_id=grid.id,
        hardware_id=hw.id,
        unit_count=unit_count,
        annual_tokens=annual_tokens,
        j_per_total_tok_all_in=j_per_total_tok_all_in,
        annual_facility_kwh=annual_kwh,
        scope2_location_kg_per_year=s2_loc_kg,
        scope2_market_rec_kg_per_year=s2_mkt_kg,
        scope2_hourly_cfe_kg_per_year=s2_cfe_kg,
        scope2_location_g_per_1k_tok=s2_loc_g1k,
        scope2_market_rec_g_per_1k_tok=s2_mkt_g1k,
        scope2_hourly_cfe_g_per_1k_tok=s2_cfe_g1k,
        total_embodied_kg_co2e=total_emb_kg,
        lifetime_years=lifetime,
        scope3_embodied_kg_per_year=s3_kg_yr,
        scope3_embodied_g_per_1k_tok=s3_g1k,
        total_location_plus_scope3_kg_per_year=tot_loc_kg,
        total_location_plus_scope3_g_per_1k_tok=tot_loc_g1k,
        total_hourly_cfe_plus_scope3_kg_per_year=tot_cfe_kg,
        total_hourly_cfe_plus_scope3_g_per_1k_tok=tot_cfe_g1k,
        scope3_share_of_location_total_pct=s3_share_pct,
        claimed_vs_physical_understatement_pct=understatement_pct,
    )


def audit_greenwashing_claims(
    reports_location_based: bool,
    reports_market_based: bool,
    includes_scope3_embodied: bool,
    includes_pue_and_host: bool,
    includes_idle_utilisation: bool,
    uses_unbundled_recs_as_zero: bool,
    reports_water_wue: bool,
) -> List[GreenwashingFinding]:
    """Detect the seven canonical LLM sustainability greenwashing fallacies."""
    findings: List[GreenwashingFinding] = []
    if not reports_location_based:
        findings.append(
            GreenwashingFinding(
                code="GW-01",
                severity="HIGH",
                claim_pattern="Market-based Scope 2 reported without Location-Based physical grid baseline.",
                correction="GHG Protocol Scope 2 Guidance and EU ESRS E1 mandate dual reporting: publish location-based gCO2e/kWh beside any contractual market-based claim.",
            )
        )
    if uses_unbundled_recs_as_zero:
        findings.append(
            GreenwashingFinding(
                code="GW-02",
                severity="HIGH",
                claim_pattern="Annual unbundled RECs equated to '100% zero-carbon AI inference'.",
                correction="Annual RECs decouple solar noon surpluses from fossil night-time peaks. Report 24/7 hourly carbon-free energy matching or location-based residual emissions.",
            )
        )
    if not includes_scope3_embodied:
        findings.append(
            GreenwashingFinding(
                code="GW-03",
                severity="HIGH",
                claim_pattern="Scope 3 embodied manufacturing carbon omitted from per-token emissions.",
                correction="Amortise cradle-to-gate silicon, HBM, PCB and server chassis emissions over actual fleet lifetime; on hydro grids Scope 3 exceeds 50-80% of total lifecycle emissions.",
            )
        )
    if not includes_pue_and_host:
        findings.append(
            GreenwashingFinding(
                code="GW-04",
                severity="HIGH",
                claim_pattern="Energy quoted from GPU NVML/nvidia-smi telemetry alone (omitting host, PSU and PUE).",
                correction="GPU-only telemetry omits 30-50% of server host overhead, 4-6% PSU losses and 12-50% facility cooling/power distribution (PUE).",
            )
        )
    if not includes_idle_utilisation:
        findings.append(
            GreenwashingFinding(
                code="GW-05",
                severity="MEDIUM",
                claim_pattern="Per-token energy benchmarked at saturated batch size B=64 / 100% utilisation.",
                correction="Dedicated clusters suffer diurnal troughs and latency headroom; amortise idle node power over actual monthly goodput tokens.",
            )
        )
    if not reports_water_wue:
        findings.append(
            GreenwashingFinding(
                code="GW-06",
                severity="MEDIUM",
                claim_pattern="Low PUE claimed without disclosing direct evaporative cooling water (WUE_site).",
                correction="Evaporative cooling towers lower PUE at the expense of 1.2-2.0 L/kWh potable water consumption in water-stressed regions; publish PUE and WUE jointly.",
            )
        )
    if not reports_market_based and reports_location_based:
        findings.append(
            GreenwashingFinding(
                code="GW-07",
                severity="MEDIUM",
                claim_pattern="Only location-based Scope 2 disclosed; contractual procurement instruments unverified.",
                correction="Publish both location-based and market-based figures so auditors can verify whether PPAs add new clean generation.",
            )
        )
    return findings


def plan_rack_power_and_cooling(
    scenario_name: str,
    server_name: str,
    server_count: int,
    server_it_kw_peak: float,
    server_height_u: int,
    rack_power_limit_kw: float,
    cooling_mode: str = "air_cooled",
    rack_height_u: int = 42,
    delta_t_k: Optional[float] = None,
    feed_voltage_v: float = 415.0,
    three_phase: bool = True,
) -> RackThermalPlan:
    """Size rack counts, stranded U-space, airflow/liquid coolant flow and PDU breakers.

    Physics constants:
      - Dry air at 25 C: density rho = 1.184 kg/m^3, c_p = 1,005 J/(kg*K) -> rho*c_p = 1,190 J/(m^3*K)
      - 1 m^3/s = 2,118.88 CFM
      - Water/PG25 coolant at 35 C: rho = 1,015 kg/m^3, c_p = 3,900 J/(kg*K) -> rho*c_p = 3,958.5 kJ/(m^3*K)
      - NEC/IEC 80% continuous breaker derating rule under single-feed failover (A+B redundant feeds).
    """
    if server_count <= 0 or server_it_kw_peak <= 0 or server_height_u <= 0:
        raise ValueError("server_count, server_it_kw_peak and server_height_u must be positive")
    if rack_power_limit_kw <= 0 or rack_height_u <= 0:
        raise ValueError("rack_power_limit_kw and rack_height_u must be positive")
    if cooling_mode not in ("air_cooled", "rear_door_hx", "direct_to_chip_liquid"):
        raise ValueError(f"Unsupported cooling_mode: {cooling_mode}")

    # Thermal defaults by cooling architecture
    if cooling_mode == "air_cooled":
        eff_dt = 12.0 if delta_t_k is None else delta_t_k
        liquid_capture = 0.0
    elif cooling_mode == "rear_door_hx":
        eff_dt = 12.0 if delta_t_k is None else delta_t_k
        liquid_capture = 0.65
    else:
        eff_dt = 10.0 if delta_t_k is None else delta_t_k
        liquid_capture = 0.85   # 80-88% captured by cold plates; 15% residual to room air

    if eff_dt <= 0:
        raise ValueError("delta_t_k must be positive")

    by_power = int(rack_power_limit_kw // server_it_kw_peak)
    by_space = rack_height_u // server_height_u
    per_rack = min(by_power, by_space)

    if per_rack == 0:
        # Single server/rack-unit exceeds rack power budget
        feasible = False
        racks_needed = server_count
        actual_kw_rack = server_it_kw_peak
        used_u = min(server_height_u, rack_height_u)
        note = (
            f"INFEASIBLE: one {server_name} ({server_it_kw_peak:.1f} kW) exceeds the "
            f"{rack_power_limit_kw:.1f} kW {cooling_mode} rack limit."
        )
    else:
        feasible = True
        racks_needed = (server_count + per_rack - 1) // per_rack
        actual_kw_rack = per_rack * server_it_kw_peak
        used_u = per_rack * server_height_u
        if by_power < by_space:
            note = (
                f"Power-limited: {per_rack} server(s)/rack leaves {rack_height_u - used_u}U "
                f"({(rack_height_u - used_u) / rack_height_u * 100:.1f}%) stranded rack space."
            )
        else:
            note = f"Space-balanced: {per_rack} server(s)/rack within {rack_power_limit_kw:.1f} kW budget."

    stranded_u = max(0, rack_height_u - used_u)
    stranded_pct = (stranded_u / rack_height_u) * 100.0
    total_it_kw = server_count * server_it_kw_peak

    # Air cooling volumetric flow for residual air heat (W = J/s)
    residual_air_kw = actual_kw_rack * (1.0 - liquid_capture)
    liquid_heat_kw = actual_kw_rack * liquid_capture

    rho_cp_air = 1_190.0            # J / (m^3 * K)
    airflow_m3_s = (residual_air_kw * 1_000.0) / (rho_cp_air * eff_dt)
    airflow_cfm = airflow_m3_s * 2_118.88

    # Liquid coolant flow rate (L/min): Q_dot (W) = (flow_lpm / 60) * 1e-3 m^3/L * rho_cp_liq * delta_T
    rho_cp_liq = 3_958_500.0        # J / (m^3 * K) for PG25 water-glycol mix
    liquid_flow_m3_s = (liquid_heat_kw * 1_000.0) / (rho_cp_liq * eff_dt)
    liquid_flow_lpm = liquid_flow_m3_s * 60_000.0

    # Electrical current per redundant feed during A-or-B failover (power factor 0.98)
    pf = 0.98
    denom_v = (1.7320508 * feed_voltage_v * pf) if three_phase else (feed_voltage_v * pf)
    failover_amps = (actual_kw_rack * 1_000.0) / denom_v
    # 80% continuous breaker derating -> required breaker >= failover_amps / 0.80
    min_breaker = failover_amps / 0.80
    breaker_tiers = [16, 30, 32, 60, 63, 100, 125, 160, 200, 250, 400, 600]
    rec_breaker = next((b for b in breaker_tiers if b >= min_breaker), int(min_breaker) + 50)

    return RackThermalPlan(
        scenario_name=scenario_name,
        server_name=server_name,
        server_count=server_count,
        server_it_kw_peak=server_it_kw_peak,
        server_height_u=server_height_u,
        rack_height_u=rack_height_u,
        rack_power_limit_kw=rack_power_limit_kw,
        cooling_mode=cooling_mode,
        delta_t_k=eff_dt,
        servers_per_rack_by_power=by_power,
        servers_per_rack_by_space=by_space,
        servers_per_rack_actual=per_rack,
        racks_required=racks_needed,
        used_u_per_rack=used_u,
        stranded_u_per_rack=stranded_u,
        stranded_u_pct=stranded_pct,
        actual_kw_per_rack=actual_kw_rack,
        total_it_kw=total_it_kw,
        airflow_m3_per_s_per_rack=airflow_m3_s,
        airflow_cfm_per_rack=airflow_cfm,
        liquid_flow_lpm_per_rack=liquid_flow_lpm,
        liquid_heat_capture_fraction=liquid_capture,
        residual_air_kw_per_rack=residual_air_kw,
        feed_voltage_v=feed_voltage_v,
        three_phase=three_phase,
        required_amps_per_feed_failover=failover_amps,
        recommended_breaker_amps=rec_breaker,
        feasible_in_rack_envelope=feasible,
        feasibility_note=note,
    )
