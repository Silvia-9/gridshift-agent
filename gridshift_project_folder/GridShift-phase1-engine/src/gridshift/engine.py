"""Deterministic single-interval physics engine.

Pure functions only: no file I/O, no tariff, no config lookups hidden inside. Battery, solar and policy
parameters are passed in (built from the configuration). Power values are interval-average kW;
energy = kW x interval_hours.

Electrical boundary (all in interval-average kW at the site/meter boundary):
    grid_import + solar_used + battery_discharge = served_load + battery_charge + export
    solar_used = solar_available - solar_curtailed
    gross_demand = served_load + shed_load + unserved_load   (mutually exclusive)

Battery power values are AC/terminal-side. Stored energy changes by
    soc_end = soc_start + charge*eta_c*dt - discharge/eta_d*dt
"""
from __future__ import annotations

from .schemas import (BatteryConfig, DispatchRuleConfig, FacilityConfig, HourInput, HourResult,
                      OperatingMode, OperatingPolicy, ReferenceOverrideReport, SolarConfig)

EPS = 1e-9
FLAG_REF_COMPAT = "REFERENCE_COMPAT_BATTERY_ISLANDING_ASSUMED"
FLAG_REF_OVERRIDE = "REFERENCE_POLICY_PRE_OUTAGE_OVERRIDE_ACTIVE"
FLAG_NO_BACKUP = "BATTERY_BACKUP_UNAVAILABLE"


class InvariantViolation(AssertionError):
    def __init__(self, violations: list[str]):
        super().__init__("; ".join(violations))
        self.violations = violations


def policy_from_config(cfg: FacilityConfig, mode: OperatingMode) -> OperatingPolicy:
    r: DispatchRuleConfig = cfg.battery_dispatch_rule
    return OperatingPolicy(
        mode=mode,
        peak_shave_threshold_kw=r.peak_shave_threshold_kw if mode == "rule_based" else None,
        grid_charge_start_hour=r.grid_charge_start_hour,
        grid_charge_end_hour=r.grid_charge_end_hour,
        reference_compat_battery_blackout_discharge=cfg.assumptions.reference_compat.battery_blackout_discharge,
    )


def resolve_battery_islanding(battery: BatteryConfig, policy: OperatingPolicy) -> tuple[bool, str]:
    """Hardware capability (config) is independent of dispatch policy; mode is NOT consulted here.

    'true'/'false' are used as configured. 'unknown' => only the reference-compatibility ASSUMPTION can enable it.
    """
    if battery.can_island == "true":
        return True, "configured"
    if battery.can_island == "false":
        return False, "unavailable"
    if policy.reference_compat_battery_blackout_discharge:
        return True, "reference_compat_assumed"
    return False, "unavailable"


# --------------------------------------------------------------------------- battery primitives
def max_discharge_kw(battery: BatteryConfig, soc_kwh: float, dt: float) -> float:
    """Terminal-side discharge power limited by power rating and energy above the reserve floor."""
    usable = max(0.0, soc_kwh - battery.reserve_floor_kwh)
    return min(battery.power_kw, usable * battery.discharge_efficiency / dt)


def max_charge_kw(battery: BatteryConfig, soc_kwh: float, dt: float) -> float:
    """Terminal-side charge power limited by power rating and headroom to capacity."""
    headroom = max(0.0, battery.capacity_kwh - soc_kwh)
    return min(battery.power_kw, headroom / battery.charge_efficiency / dt)


def _soc_end(battery: BatteryConfig, soc: float, chg: float, dis: float, dt: float) -> float:
    return soc + chg * battery.charge_efficiency * dt - dis / battery.discharge_efficiency * dt


# --------------------------------------------------------------------------- dispatch decisions
def _ordinary_rule_based(net_kw: float, hh: float, battery: BatteryConfig, soc: float, dt: float,
                         policy: OperatingPolicy) -> tuple[float, float, str]:
    """Joseph's documented 330 kW policy (generator lines 233-238). Returns (charge_kw, discharge_kw, reason)."""
    thr = policy.peak_shave_threshold_kw
    assert thr is not None
    if net_kw > thr:
        return 0.0, min(net_kw - thr, max_discharge_kw(battery, soc, dt)), "peak_shave_discharge"
    if net_kw < 0:
        return min(-net_kw, max_charge_kw(battery, soc, dt)), 0.0, "solar_surplus_charge"
    if policy.grid_charge_start_hour <= hh < policy.grid_charge_end_hour:
        return max(0.0, min(max_charge_kw(battery, soc, dt), thr - net_kw)), 0.0, "overnight_grid_charge"
    return 0.0, 0.0, "idle"


def simulate_hour(inp: HourInput, battery: BatteryConfig, solar: SolarConfig, policy: OperatingPolicy,
                  connection_capacity_kw: float) -> HourResult:
    """Compute one interval and enforce invariants (raises InvariantViolation)."""
    if inp.soc_start_kwh > battery.capacity_kwh + EPS:
        raise ValueError(f"soc_start_kwh {inp.soc_start_kwh} exceeds capacity {battery.capacity_kwh}")
    if inp.grid_import_limit_kw not in (None, 0.0):
        raise NotImplementedError("Only unconstrained (None) or full outage (0 kW) grid import limits are implemented")
    if policy.mode == "rule_based" and policy.peak_shave_threshold_kw is None:
        raise ValueError("rule_based policy requires peak_shave_threshold_kw")

    dt = inp.interval_hours
    blackout = inp.grid_import_limit_kw == 0.0
    res = _blackout_hour(inp, battery, solar, policy) if blackout else _grid_hour(inp, battery, policy)
    res_kwargs = dict(res)
    res_kwargs["over_capacity_kw"] = max(0.0, res_kwargs["grid_import_kw"] - connection_capacity_kw)  # reported, never clamped
    result = HourResult(mode=policy.mode, interval_hours=dt, blackout=blackout, gross_demand_kw=inp.gross_demand_kw,
                        critical_load_kw=inp.critical_load_kw,
                        solar_available_kw=inp.solar_available_kw, soc_start_kwh=inp.soc_start_kwh,
                        grid_import_kwh=res_kwargs["grid_import_kw"] * dt, export_kwh=res_kwargs["export_kw"] * dt,
                        **res_kwargs)
    violations = check_hour_invariants(result, battery, inp.grid_import_limit_kw)
    if violations:
        raise InvariantViolation(violations)
    return result


def _grid_hour(inp: HourInput, battery: BatteryConfig, policy: OperatingPolicy) -> dict:
    dt, soc = inp.interval_hours, inp.soc_start_kwh
    load, sol = inp.gross_demand_kw, inp.solar_available_kw
    net = load - sol
    flags: list[str] = []
    override_report = None

    if policy.mode == "unmanaged":
        chg = dis = 0.0
        reason = "unmanaged_battery_idle"
    else:
        o_chg, o_dis, o_reason = _ordinary_rule_based(net, inp.local_hour_midpoint, battery, soc, dt, policy)
        chg, dis, reason = o_chg, o_dis, o_reason
        if inp.pre_outage_reserve:
            # Reference-policy override (Joseph's generator): charge at full power to capacity, ahead of the
            # blackout, BEFORE and instead of peak shaving, and without the threshold cap on grid import.
            chg = max_charge_kw(battery, soc, dt) if soc < battery.capacity_kwh else 0.0
            dis, reason = 0.0, "reference_override_pre_outage_charge"
            thr = policy.peak_shave_threshold_kw
            o_flow = net + o_chg - o_dis
            flow = net + chg - dis
            o_import, v_import = max(0.0, o_flow), max(0.0, flow)
            override_report = ReferenceOverrideReport(
                override_active=True,
                changed_dispatch=abs(chg - o_chg) > EPS or abs(dis - o_dis) > EPS,
                overrode_peak_shaving=(net > thr) and (o_dis > EPS),
                ordinary_grid_import_kw=o_import, override_grid_import_kw=v_import,
                grid_import_delta_kw=v_import - o_import, increases_grid_import=(v_import - o_import) > EPS,
                import_above_peak_shave_threshold_kw=max(0.0, v_import - thr))
            flags.append(FLAG_REF_OVERRIDE)

    flow = net + chg - dis
    return dict(served_load_kw=load, shed_load_kw=0.0, unserved_load_kw=0.0,
                solar_used_kw=sol, solar_curtailed_kw=0.0, battery_charge_kw=chg, battery_discharge_kw=dis,
                soc_end_kwh=_soc_end(battery, soc, chg, dis, dt), grid_import_kw=max(0.0, flow), export_kw=max(0.0, -flow),
                dispatch_reason=reason, reference_override=override_report, flags=flags,
                battery_islanding_basis="not_applicable")


def _blackout_hour(inp: HourInput, battery: BatteryConfig, solar: SolarConfig, policy: OperatingPolicy) -> dict:
    """Grid import limit = 0. Non-critical demand is shed; critical demand is served only by capabilities
    that exist (solar only if configured islandable; battery per resolve_battery_islanding and policy)."""
    dt, soc = inp.interval_hours, inp.soc_start_kwh
    critical = inp.critical_load_kw
    flags: list[str] = []
    shed = inp.gross_demand_kw - critical

    # Solar: grid-following inverters cannot run islanded unless configured.
    solar_used = min(inp.solar_available_kw, critical) if solar.can_run_islanded else 0.0
    curtailed = inp.solar_available_kw - solar_used

    can_island, basis = resolve_battery_islanding(battery, policy)
    dis = 0.0
    if policy.mode == "unmanaged":
        reason = "blackout_unmanaged_no_battery_dispatch"
        basis = "not_applicable"
        flags.append(FLAG_NO_BACKUP)
    elif can_island:
        dis = min(critical - solar_used, max_discharge_kw(battery, soc, dt))
        reason = "blackout_battery_backup_reference_compat" if basis == "reference_compat_assumed" else "blackout_battery_backup"
        if basis == "reference_compat_assumed" and dis > EPS:
            flags.append(FLAG_REF_COMPAT)  # only where the assumption actually changes the result (discharge > 0)
    else:
        reason = "blackout_battery_backup_unavailable"
        flags.append(FLAG_NO_BACKUP)

    served = solar_used + dis
    unserved = critical - served
    return dict(served_load_kw=served, shed_load_kw=shed, unserved_load_kw=unserved,
                solar_used_kw=solar_used, solar_curtailed_kw=curtailed, battery_charge_kw=0.0, battery_discharge_kw=dis,
                soc_end_kwh=_soc_end(battery, soc, 0.0, dis, dt), grid_import_kw=0.0, export_kw=0.0,
                dispatch_reason=reason, reference_override=None, flags=flags, battery_islanding_basis=basis)


# --------------------------------------------------------------------------- invariants
def check_hour_invariants(r: HourResult, battery: BatteryConfig, grid_import_limit_kw: float | None = None,
                          tol: float = 1e-7) -> list[str]:
    v: list[str] = []
    dt = r.interval_hours
    lhs = r.grid_import_kw + r.solar_used_kw + r.battery_discharge_kw
    rhs = r.served_load_kw + r.battery_charge_kw + r.export_kw
    if abs(lhs - rhs) > tol:
        v.append(f"energy balance residual {lhs - rhs:.3e} kW")
    if abs(r.solar_used_kw - (r.solar_available_kw - r.solar_curtailed_kw)) > tol:
        v.append("solar_used != solar_available - solar_curtailed")
    if abs(r.gross_demand_kw - (r.served_load_kw + r.shed_load_kw + r.unserved_load_kw)) > tol:
        v.append("gross_demand != served + shed + unserved")
    for name in ("served_load_kw", "shed_load_kw", "unserved_load_kw", "solar_used_kw", "solar_curtailed_kw",
                 "battery_charge_kw", "battery_discharge_kw", "grid_import_kw", "export_kw"):
        if getattr(r, name) < -tol:
            v.append(f"{name} negative")
    if r.solar_curtailed_kw > r.solar_available_kw + tol:
        v.append("curtailed solar exceeds available")
    if r.battery_charge_kw > tol and r.battery_discharge_kw > tol:
        v.append("simultaneous battery charge and discharge")
    if r.battery_charge_kw > battery.power_kw + tol or r.battery_discharge_kw > battery.power_kw + tol:
        v.append("battery power rating exceeded")
    if r.soc_end_kwh > battery.capacity_kwh + tol or r.soc_end_kwh < -tol:
        v.append("SoC outside [0, capacity]")
    if r.soc_end_kwh < min(r.soc_start_kwh, battery.reserve_floor_kwh) - tol:
        v.append("SoC below reserve floor")
    expected = r.soc_start_kwh + r.battery_charge_kw * battery.charge_efficiency * dt - r.battery_discharge_kw / battery.discharge_efficiency * dt
    if abs(expected - r.soc_end_kwh) > tol:
        v.append("SoC step inconsistent with efficiencies")
    if grid_import_limit_kw is not None and r.grid_import_kw > grid_import_limit_kw + tol:
        v.append("grid import limit exceeded")
    if abs(r.grid_import_kwh - r.grid_import_kw * dt) > tol or abs(r.export_kwh - r.export_kw * dt) > tol:
        v.append("kWh != kW x interval_hours")
    return v


# --------------------------------------------------------------------------- weekly chained simulation
def reference_initial_soc(golden, scenario_id: str):
    """REFERENCE-DERIVED initial SoC: first golden row's soc_start_kwh for the scenario.

    For regression only. It is not a measured value and must never be presented as one; user simulations
    must supply their own InitialSoC (provenance 'metered' or 'user_supplied')."""
    from .schemas import InitialSoC
    row = golden[golden["scenario"] == scenario_id].iloc[0]
    return InitialSoC(soc_kwh=float(row["soc_start_kwh"]), provenance="reference_derived",
                      source=f"golden_week_outputs_hourly.csv first row of scenario '{scenario_id}' (regression reference from Joseph's generator)")


def simulate_scenario(cfg: FacilityConfig, scenario, inputs, mode: OperatingMode, initial_soc):
    """Chain simulate_hour over a scenario's rows (a DataFrame from load_scenario_inputs, one scenario, time ordered).

    The blackout window (config, America/Chicago) gives grid_import_limit_kw = 0 for intervals with
    start < interval_end <= end. ``pre_outage_reserve`` marks Joseph's pre-blackout reference override: intervals ending at or
    before the blackout start on the blackout's local day (only effective in rule_based mode).
    No clamping: over-capacity imports are reported, infeasible conditions raise.
    """
    import pandas as pd

    from .schemas import IntervalRecord, ModeResult

    tz = cfg.facility.timezone
    rows = inputs[inputs["scenario"] == scenario.id] if "scenario" in inputs else inputs
    if rows["ts_utc"].isna().any() or not rows["ts_utc"].is_monotonic_increasing or rows["ts_utc"].duplicated().any():
        raise ValueError("scenario rows must have valid, strictly increasing UTC timestamps (run validation first)")
    bo = scenario.blackout
    if bo is not None:
        bo_start = pd.Timestamp(bo.start_local, tz=tz).tz_convert("UTC")
        bo_end = pd.Timestamp(bo.end_local, tz=tz).tz_convert("UTC")
        bo_day = pd.Timestamp(bo.start_local, tz=tz).strftime("%Y-%m-%d")
    pol = policy_from_config(cfg, mode)
    conn = cfg.facility.connection_capacity_kw
    soc = initial_soc.soc_kwh
    recs: list[IntervalRecord] = []
    for row in rows.itertuples(index=False):
        in_bo = bo is not None and bo_start < row.ts_utc <= bo_end
        pre = bo is not None and (not in_bo) and row.local_date == bo_day and row.ts_utc <= bo_start
        inp = HourInput(interval_hours=row.interval_hours, gross_demand_kw=row.site_load_kw, critical_load_kw=row.critical_load_kw,
                        solar_available_kw=row.solar_kw, soc_start_kwh=soc, local_hour_midpoint=row.local_hour_midpoint,
                        grid_import_limit_kw=0.0 if in_bo else None, pre_outage_reserve=bool(pre))
        res = simulate_hour(inp, cfg.battery, cfg.solar, pol, conn)
        soc = res.soc_end_kwh
        recs.append(IntervalRecord(source_row=int(row.source_row), interval_end_utc=row.interval_end_utc,
                                   interval_end_local=row.interval_end_local, result=res))
    totals = summarize_intervals(recs, cfg, pol)
    warnings = result_warnings(totals, mode, cfg)
    return ModeResult(mode=mode, scenario_id=scenario.id, initial_soc=initial_soc, intervals=recs, totals=totals, warnings=warnings)


def check_soc_chain(recs, tol: float = 1e-9) -> list[str]:
    """SoC continuity: each interval's soc_start equals the previous interval's soc_end."""
    return [f"row {b.source_row}: soc_start {b.result.soc_start_kwh} != previous soc_end {a.result.soc_end_kwh}"
            for a, b in zip(recs, recs[1:]) if abs(b.result.soc_start_kwh - a.result.soc_end_kwh) > tol]


def summarize_intervals(recs, cfg: FacilityConfig, policy: OperatingPolicy):
    from .schemas import ModeTotals
    b = cfg.battery
    rs = [r.result for r in recs]
    dt = [r.interval_hours for r in rs]
    S = lambda f: sum(f(r) * r.interval_hours for r in rs)  # noqa: E731  kW x h
    stored = S(lambda r: r.battery_charge_kw * b.charge_efficiency)
    withdrawn = S(lambda r: r.battery_discharge_kw / b.discharge_efficiency)
    soc_min = min(min(r.soc_start_kwh, r.soc_end_kwh) for r in rs)
    peak_kw = max(r.grid_import_kw for r in rs)
    peak_i = next(i for i, r in enumerate(rs) if r.grid_import_kw >= peak_kw - 1e-9)  # first of fp-tied maxima (plateaus at the threshold)
    bo = [r for r in rs if r.blackout]
    ov = [r.reference_override for r in rs if r.reference_override is not None]
    resid = max(abs(r.grid_import_kw + r.solar_used_kw + r.battery_discharge_kw - r.served_load_kw - r.battery_charge_kw - r.export_kw) for r in rs)
    return ModeTotals(
        n_intervals=len(rs), total_hours=sum(dt),
        gross_demand_kwh=S(lambda r: r.gross_demand_kw), served_load_kwh=S(lambda r: r.served_load_kw),
        shed_load_kwh=S(lambda r: r.shed_load_kw), unserved_load_kwh=S(lambda r: r.unserved_load_kw),
        solar_available_kwh=S(lambda r: r.solar_available_kw), solar_used_kwh=S(lambda r: r.solar_used_kw),
        solar_curtailed_kwh=S(lambda r: r.solar_curtailed_kw),
        battery_charge_kwh=S(lambda r: r.battery_charge_kw), battery_discharge_kwh=S(lambda r: r.battery_discharge_kw),
        battery_energy_stored_kwh=stored, battery_energy_withdrawn_kwh=withdrawn,
        soc_start_kwh=rs[0].soc_start_kwh, soc_end_kwh=rs[-1].soc_end_kwh, soc_min_kwh=soc_min,
        soc_min_pct=100.0 * soc_min / b.capacity_kwh,
        soc_closure_residual_kwh=rs[-1].soc_end_kwh - (rs[0].soc_start_kwh + stored - withdrawn),
        grid_import_kwh=S(lambda r: r.grid_import_kw), export_kwh=S(lambda r: r.export_kw),
        peak_hourly_import_kw=rs[peak_i].grid_import_kw, peak_interval_end_local=recs[peak_i].interval_end_local,
        over_capacity_hours=sum(1 for r in rs if r.over_capacity_kw > 0), max_over_capacity_kw=max(r.over_capacity_kw for r in rs),
        blackout_hours=sum(r.interval_hours for r in bo),
        blackout_critical_demand_kwh=sum(r.critical_load_kw * r.interval_hours for r in bo),
        blackout_battery_discharge_kwh=sum(r.battery_discharge_kw * r.interval_hours for r in bo),
        blackout_solar_curtailed_kwh=sum(r.solar_curtailed_kw * r.interval_hours for r in bo),
        reference_compat_intervals=sum(1 for r in rs if FLAG_REF_COMPAT in r.flags),
        reference_override_intervals=len(ov), reference_override_changed_intervals=sum(1 for o in ov if o.changed_dispatch),
        reference_override_max_import_delta_kw=max((o.grid_import_delta_kw for o in ov), default=0.0),
        reference_override_max_import_above_threshold_kw=max((o.import_above_peak_shave_threshold_kw for o in ov), default=0.0),
        energy_balance_max_abs_residual_kw=resid)


def result_warnings(t, mode: OperatingMode, cfg: FacilityConfig) -> list[str]:
    w: list[str] = []
    if t.reference_compat_intervals:
        w.append(f"{FLAG_REF_COMPAT}: {t.reference_compat_intervals} blackout interval(s) have battery discharge that rests on a "
                 "reference-compatibility ASSUMPTION (battery islanding capability is unverified). Not confirmed real-world backup.")
    if t.reference_override_intervals:
        w.append(f"{FLAG_REF_OVERRIDE}: {t.reference_override_intervals} interval(s) under Joseph's pre-blackout reference override "
                 f"({t.reference_override_changed_intervals} changed dispatch; max import increase {t.reference_override_max_import_delta_kw:.1f} kW; "
                 f"max import above the peak-shave threshold {t.reference_override_max_import_above_threshold_kw:.1f} kW). "
                 "Not an independently validated operating policy.")
    if t.over_capacity_hours:
        w.append(f"OVER_CAPACITY: {t.over_capacity_hours} interval(s) import above the {cfg.facility.connection_capacity_kw} kW connection limit "
                 f"(max excess {t.max_over_capacity_kw:.1f} kW); reported, not clamped.")
    if t.unserved_load_kwh > 1e-9:
        w.append(f"UNSERVED_CRITICAL_LOAD: {t.unserved_load_kwh:.1f} kWh of critical demand not supplied.")
    return w
