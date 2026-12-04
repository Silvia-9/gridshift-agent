"""Input validation. Every check returns an individual PASS / WARN / BLOCK result.

Raw records are never interpolated, deleted, sorted in place, or repaired. All findings are reported.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .schemas import (BatteryConfig, CheckResult, CheckStatus, FacilityConfig, InitialSoC,
                      ValidationReport)

P, W, B = CheckStatus.PASS, CheckStatus.WARN, CheckStatus.BLOCK

DEVICE_COLS = ["hvac_kw", "lighting_kw", "production_kw", "ev_kw", "other_kw"]
SCENARIO_COLS = ["scenario", "interval_end_utc", "interval_end_local", "temperature_c", "temperature_interpolated",
                 *DEVICE_COLS, "solar_kw", "site_load_kw", "critical_load_kw"]
METER_COLS = ["meter_id", "interval_end_utc", "interval_end_local", "import_kw", "export_kw"]


def _c(check_id: str, status: CheckStatus, message: str, **details) -> CheckResult:
    return CheckResult(check_id=check_id, status=status, message=message, details=details)


# --------------------------------------------------------------------------- configuration
def validate_config(cfg: FacilityConfig, raw: dict | None = None) -> ValidationReport:
    out: list[CheckResult] = []
    b = cfg.battery

    rte = b.charge_efficiency * b.discharge_efficiency
    if b.round_trip_efficiency is not None and abs(rte - b.round_trip_efficiency) > 1e-4:
        out.append(_c("config.round_trip_consistent", W, "round_trip_efficiency differs from charge x discharge efficiency",
                      declared=b.round_trip_efficiency, product=rte))
    else:
        out.append(_c("config.round_trip_consistent", P, "round-trip efficiency consistent with charge x discharge", product=rte))

    if b.power_kw > b.capacity_kwh:
        out.append(_c("config.battery_c_rate", W, "battery power exceeds 1C of capacity", power_kw=b.power_kw, capacity_kwh=b.capacity_kwh))
    else:
        out.append(_c("config.battery_c_rate", P, "battery power within 1C of capacity"))

    if b.can_island == "unknown":
        out.append(_c("config.battery_islanding_declared", W,
                      "battery_can_island is UNKNOWN (not in Joseph's config). Blackout battery discharge is allowed only via the "
                      "reference-compatibility ASSUMPTION; it is not verified hardware capability."))
    else:
        out.append(_c("config.battery_islanding_declared", P, f"battery_can_island = {b.can_island}"))

    if cfg.assumptions.reference_compat.battery_blackout_discharge:
        out.append(_c("config.reference_compat_active", W,
                      "Reference-compatibility assumption ACTIVE: battery discharges in blackout to reproduce Joseph's outputs. "
                      "Not confirmed real-world backup capability.", provenance=cfg.assumptions.reference_compat.provenance))
    else:
        out.append(_c("config.reference_compat_active", P, "reference-compatibility battery blackout discharge not enabled"))

    out.append(_c("config.solar_islanding_declared", P, f"solar can_run_islanded = {cfg.solar.can_run_islanded} (from config)"))

    thr = cfg.battery_dispatch_rule.peak_shave_threshold_kw
    conn = cfg.facility.connection_capacity_kw
    out.append(_c("config.threshold_within_connection", P if thr <= conn else B,
                  "peak-shave threshold within connection capacity" if thr <= conn else "peak-shave threshold exceeds connection capacity",
                  threshold_kw=thr, connection_capacity_kw=conn))

    bad = []
    for s in cfg.scenarios:
        if s.blackout is not None:
            span = (pd.Timestamp(s.blackout.end_local) - pd.Timestamp(s.blackout.start_local)).total_seconds() / 3600
            if abs(span - s.blackout.hours) > 1e-9:
                bad.append((s.id, span, s.blackout.hours))
    out.append(_c("config.blackout_hours_consistent", P if not bad else B,
                  "blackout window length matches declared hours" if not bad else "blackout window length mismatch", mismatches=bad))

    notes = cfg.tariff.notes
    out.append(_c("config.tariff_placeholders", W,
                  "Energy rate, demand charge and fixed charges are PLACEHOLDERS; costs are illustrative, not a utility bill.", notes=notes))
    out.append(_c("config.ratchet_exception_source", W,
                  f"Ratchet exception threshold ({cfg.tariff.ratchet_exception_threshold_kw} kW) is user-specified, absent from Joseph's config."))
    return ValidationReport(subject="config", checks=out)


def validate_initial_soc(soc: InitialSoC, battery: BatteryConfig) -> ValidationReport:
    out = []
    if soc.soc_kwh > battery.capacity_kwh + 1e-9:
        out.append(_c("soc.within_capacity", B, "initial SoC exceeds capacity", soc_kwh=soc.soc_kwh, capacity_kwh=battery.capacity_kwh))
    else:
        out.append(_c("soc.within_capacity", P, "initial SoC within capacity"))
    if soc.soc_kwh < battery.reserve_floor_kwh - 1e-9:
        out.append(_c("soc.above_reserve", W, "initial SoC below reserve floor; battery cannot discharge until recharged",
                      soc_kwh=soc.soc_kwh, reserve_kwh=battery.reserve_floor_kwh))
    else:
        out.append(_c("soc.above_reserve", P, "initial SoC at or above reserve floor"))
    if soc.provenance in ("assumed", "unverified", "reference_derived"):
        out.append(_c("soc.provenance", W, f"initial SoC provenance is '{soc.provenance}'", source=soc.source))
    else:
        out.append(_c("soc.provenance", P, f"initial SoC provenance '{soc.provenance}'"))
    return ValidationReport(subject="initial_soc", checks=out)


# --------------------------------------------------------------------------- time series
def check_timeseries(df: pd.DataFrame, nominal_hours: float = 1.0, group_col: str | None = None,
                     strict: bool = True, value_cols: list[str] | None = None) -> list[CheckResult]:
    """Timestamp checks on a normalized frame with ``ts_utc``. ``strict`` => BLOCK, else WARN."""
    sev = B if strict else W
    out: list[CheckResult] = []
    groups = [(None, df)] if group_col is None else list(df.groupby(group_col, sort=False))

    n_bad = int(df["ts_utc"].isna().sum())
    out.append(_c("ts.parseable", P if n_bad == 0 else B, "all timestamps parse as UTC" if n_bad == 0 else f"{n_bad} unparseable timestamps",
                  rows=df.loc[df["ts_utc"].isna(), "source_row"].tolist()))

    dup_info, order_info, gap_info = [], [], []
    for name, g in groups:
        ts = g["ts_utc"]
        d = g[ts.duplicated(keep=False) & ts.notna()]
        for t, gg in d.groupby("ts_utc"):
            same = len(gg[value_cols].drop_duplicates()) == 1 if value_cols else None
            dup_info.append({"group": name, "ts": t.strftime("%Y-%m-%dT%H:%MZ"), "count": len(gg),
                             "identical_values": same, "rows": gg["source_row"].tolist()})
        steps = ts.diff().dt.total_seconds() / 3600
        for i in np.flatnonzero((steps < 0).to_numpy()):
            order_info.append({"group": name, "source_row": int(g["source_row"].iloc[i]), "step_hours": float(steps.iloc[i])})
        u = ts.dropna().drop_duplicates().sort_values()
        ug = u.diff().dt.total_seconds() / 3600
        for i in np.flatnonzero((ug > nominal_hours + 1e-9).to_numpy()):
            missing = int(round(ug.iloc[i] / nominal_hours)) - 1
            first_missing = u.iloc[i - 1] + pd.Timedelta(hours=nominal_hours)
            gap_info.append({"group": name, "after": u.iloc[i - 1].strftime("%Y-%m-%dT%H:%MZ"),
                             "first_missing": first_missing.strftime("%Y-%m-%dT%H:%MZ"), "missing_intervals": missing})
        irregular = ug[(ug > 0) & (ug < nominal_hours - 1e-9)]
        if len(irregular):
            gap_info.append({"group": name, "irregular_short_steps": int(len(irregular))})

    if dup_info:
        conflicting = any(x["identical_values"] is False for x in dup_info)
        out.append(_c("ts.duplicates", B if (conflicting or strict) else W,
                      f"{len(dup_info)} duplicated timestamp(s) (kept as-is, not de-duplicated)", duplicates=dup_info))
    else:
        out.append(_c("ts.duplicates", P, "no duplicate timestamps"))
    out.append(_c("ts.ordering", P, "timestamps strictly non-decreasing") if not order_info else
                _c("ts.ordering", sev, f"{len(order_info)} out-of-order step(s)", steps=order_info))
    out.append(_c("ts.missing_intervals", P, "no missing intervals") if not gap_info else
                _c("ts.missing_intervals", sev, f"{sum(x.get('missing_intervals', 0) for x in gap_info)} missing interval(s) "
                   f"(not interpolated)", gaps=gap_info))
    return out


def _bad_numeric(df: pd.DataFrame, cols: list[str]) -> dict:
    bad = {}
    for c in cols:
        s = pd.to_numeric(df[c], errors="coerce")
        n_nan = int(s.isna().sum())
        n_inf = int(np.isinf(s.to_numpy(dtype=float, na_value=0.0)).sum())
        n_neg = int((s < 0).sum())
        if n_nan or n_inf or n_neg:
            bad[c] = {"nan": n_nan, "inf": n_inf, "negative": n_neg}
    return bad


def validate_scenario_inputs(df: pd.DataFrame, cfg: FacilityConfig) -> ValidationReport:
    out: list[CheckResult] = []
    missing = [c for c in SCENARIO_COLS if c not in df.columns]
    if missing:
        out.append(_c("schema.columns", B, f"missing columns: {missing}", missing=missing))
        return ValidationReport(subject="scenario_inputs", checks=out)
    out.append(_c("schema.columns", P, "all required columns present"))

    out += check_timeseries(df, cfg.assumptions.nominal_interval_hours, group_col="scenario", strict=True)

    num = [*DEVICE_COLS, "solar_kw", "site_load_kw", "critical_load_kw"]
    bad = _bad_numeric(df, num)
    out.append(_c("values.valid", P, "no NaN/inf/negative power values") if not bad else
                _c("values.valid", B, "invalid power values", columns=bad))

    conn = cfg.facility.connection_capacity_kw
    big = {c: float(df[c].max()) for c in ("site_load_kw", "solar_kw") if df[c].max() > 10 * conn}
    out.append(_c("units.kw_plausible", P, "magnitudes plausible for kW") if not big else
                _c("units.kw_plausible", B, "values >10x connection capacity: probable unit error (W vs kW?)", maxima=big))

    over = {c.id: float(df[f"{c.id}_kw"].max()) for c in cfg.devices
            if f"{c.id}_kw" in df and df[f"{c.id}_kw"].max() > c.rated_kw + 0.05}
    out.append(_c("values.device_within_rating", P, "device loads within rated kW") if not over else
                _c("values.device_within_rating", B, "device load above rated kW", offenders=over))

    sol_over = float(df["solar_kw"].max())
    out.append(_c("values.solar_within_dc_capacity", P if sol_over <= cfg.solar.dc_capacity_kw else B,
                  "solar output within DC capacity" if sol_over <= cfg.solar.dc_capacity_kw else "solar output above DC capacity", max_kw=sol_over))

    tol = 0.11
    dsum = (df[DEVICE_COLS].sum(axis=1) - df["site_load_kw"]).abs().max()
    out.append(_c("values.devices_sum_to_site_load", P if dsum < tol else B, "device loads sum to site load" if dsum < tol else "device sum != site load",
                  max_abs_diff_kw=float(dsum), tolerance_kw=tol))

    shares = {c.id: c.critical_share_in_blackout for c in cfg.devices}
    exp_crit = sum(df[f"{k}_kw"] * s for k, s in shares.items())
    cdiff = (exp_crit - df["critical_load_kw"]).abs().max()
    out.append(_c("values.critical_matches_shares", P if cdiff < tol else W,
                  "critical load equals sum(device x critical share)" if cdiff < tol else "critical load differs from configured shares",
                  max_abs_diff_kw=float(cdiff), tolerance_kw=tol))
    c_gt = int((df["critical_load_kw"] > df["site_load_kw"] + 1e-9).sum())
    out.append(_c("values.critical_le_site_load", P if c_gt == 0 else B, "critical <= site load" if c_gt == 0 else f"{c_gt} rows with critical > site load"))

    t_bad = int((~df["temperature_c"].between(-15, 45)).sum())
    out.append(_c("values.temperature_plausible", P if t_bad == 0 else W, "temperature within -15..45 C" if t_bad == 0 else f"{t_bad} implausible temperatures"))
    n_interp = int(df["temperature_interpolated"].astype(bool).sum())
    out.append(_c("values.temperature_interpolated", P if n_interp == 0 else W,
                  "no interpolated temperatures" if n_interp == 0 else f"{n_interp} temperature hour(s) were interpolated upstream by Joseph's generator"))
    out.append(_c("provenance.modelled_inputs", W,
                  "Loads and solar are modelled (ComStock/PVWatts typical year), production/EV are assumptions; not metered."))
    return ValidationReport(subject="scenario_inputs", checks=out)


# --------------------------------------------------------------------------- meter feed
def find_constant_runs(values: np.ndarray, consecutive_ok: np.ndarray, min_run: int) -> list[tuple[int, int]]:
    """Index ranges [start, end] of runs of identical values (continuing only where consecutive_ok[i])."""
    runs, s = [], 0
    n = len(values)
    for i in range(1, n + 1):
        if i == n or not (consecutive_ok[i] and values[i] == values[s]):
            if i - s >= min_run:
                runs.append((s, i - 1))
            s = i
    return runs


def validate_meter_feed(df: pd.DataFrame, cfg: FacilityConfig, strict: bool = False,
                        data_source: str = "actual_meter") -> ValidationReport:
    """Validate the raw meter feed. ``strict=False`` (default): timestamp problems are WARN because the feed is a
    validation demo not used for dispatch; use ``strict=True`` when it would drive a calculation (=> BLOCK).

    ``data_source`` scopes the stuck-meter plateau exemption:
      * ``"actual_meter"`` (default): NO value is exempt. A real meter repeating exactly the peak-shave threshold
        (e.g. 330 kW) is reported as a stuck run (WARN, or BLOCK when ``strict``).
      * ``"generated_rule_based"``: data produced by the rule-based simulation, where holding import at the peak-shave
        threshold for several hours is expected behaviour; such runs are reported as plateaus, not stuck readings.
    """
    if data_source not in ("actual_meter", "generated_rule_based"):
        raise ValueError(f"unknown data_source {data_source!r}")
    sev = B if strict else W  # severity for timestamp problems and stuck readings
    out: list[CheckResult] = []
    missing = [c for c in METER_COLS if c not in df.columns]
    if missing:
        return ValidationReport(subject="meter_feed", checks=[_c("schema.columns", B, f"missing columns: {missing}", missing=missing)])
    out.append(_c("schema.columns", P, "all required columns present"))
    nominal = cfg.assumptions.nominal_interval_hours
    out += check_timeseries(df, nominal, strict=strict, value_cols=["import_kw", "export_kw"])

    bad = _bad_numeric(df, ["import_kw", "export_kw"])
    out.append(_c("values.valid", P, "no NaN/inf/negative readings") if not bad else _c("values.valid", B, "invalid readings", columns=bad))

    conn = cfg.facility.connection_capacity_kw
    mx = float(max(df["import_kw"].max(), df["export_kw"].max()))
    if mx > 10 * conn:
        out.append(_c("units.kw_plausible", B, "readings >10x connection capacity: probable unit error", max_kw=mx))
    elif df["import_kw"].max() > conn:
        out.append(_c("units.kw_plausible", W, "import above connection capacity", max_kw=float(df["import_kw"].max())))
    else:
        out.append(_c("units.kw_plausible", P, "readings plausible for kW and within connection capacity"))

    both = int(((df["import_kw"] > 0) & (df["export_kw"] > 0)).sum())
    out.append(_c("values.import_export_exclusive", P if both == 0 else W, "no simultaneous import and export" if both == 0 else f"{both} rows with import and export both > 0"))

    # stuck readings: view without exact duplicate timestamps (raw frame untouched); gaps break runs
    view = df[~df["ts_utc"].duplicated(keep="first")].reset_index(drop=True)
    step = (view["ts_utc"].diff().dt.total_seconds() / 3600).abs()
    consecutive = (step.fillna(nominal) - nominal).abs().to_numpy() < 1e-9
    min_run = cfg.assumptions.stuck_meter_min_run_intervals
    thr = cfg.battery_dispatch_rule.peak_shave_threshold_kw
    stuck, plateaus = [], []
    for col in ("import_kw", "export_kw"):
        vals = view[col].to_numpy(dtype=float)
        for s, e in find_constant_runs(vals, consecutive, min_run):
            v = float(vals[s])
            rec = {"column": col, "value_kw": v, "length": e - s + 1,
                   "start_local": str(view["interval_end_local"].iloc[s]), "end_local": str(view["interval_end_local"].iloc[e])}
            if col == "export_kw" and v == 0.0:
                continue  # zero export is normal
            (plateaus if (data_source == "generated_rule_based" and col == "import_kw" and abs(v - thr) <= 0.05) else stuck).append(rec)
    out.append(_c("meter.stuck_readings", P if not stuck else sev,
                  "no stuck meter readings" if not stuck else f"{len(stuck)} run(s) of >= {min_run} identical readings (possible stuck meter)",
                  runs=stuck, min_run_intervals=min_run))
    if data_source == "generated_rule_based":
        out.append(_c("meter.threshold_plateaus", P,
                      f"{len(plateaus)} run(s) at the {thr} kW peak-shave threshold treated as expected plateau in GENERATED rule-based "
                      "data (exemption never applies to actual meter feeds)", runs=plateaus))
    else:
        out.append(_c("meter.threshold_plateaus", P, "no plateau exemption applied (actual meter feed)", runs=[]))
    return ValidationReport(subject="meter_feed", checks=out)


# --------------------------------------------------------------------------- reference self-consistency
def reference_soc_step_analysis(golden: pd.DataFrame, battery: BatteryConfig) -> dict:
    """Residual of soc_start + chg*eta_c - dis/eta_d - soc_end on the (rounded) reference file, with the
    analytic rounding bound: each of soc_start/soc_end/chg/dis is rounded to 0.01 (half-ulp 0.005)."""
    ec, ed = battery.charge_efficiency, battery.discharge_efficiency
    res = (golden["soc_start_kwh"] + golden["battery_charge_kw"] * ec - golden["battery_discharge_kw"] / ed - golden["soc_end_kwh"])
    half = 0.005
    bound = half + half + half * ec + half / ed
    return {"max_abs_residual_kwh": float(res.abs().max()), "rounding_bound_kwh": bound,
            "n_over_half_ulp": int((res.abs() > half).sum()), "residual": res}
