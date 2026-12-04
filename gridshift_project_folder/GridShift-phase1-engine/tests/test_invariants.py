"""Hand-calculated single-hour tests (normal, discharge, blackout, override) and invariant sweeps.

Weekly chained-simulation invariants come in the next checkpoint; here every available input interval of
the canonical scenarios is exercised as an *independent* single hour from several starting SoCs.
"""
import pytest

from gridshift.data_loader import load_scenario_inputs
from gridshift.engine import (FLAG_NO_BACKUP, FLAG_REF_COMPAT, FLAG_REF_OVERRIDE, check_hour_invariants,
                              policy_from_config, simulate_hour)
from gridshift.schemas import HourInput, OperatingPolicy
from conftest import DATA

CONN = 600.0


def run(cfg, mode, battery=None, solar=None, policy=None, **kw):
    base = dict(interval_hours=1.0, gross_demand_kw=0.0, critical_load_kw=0.0, solar_available_kw=0.0,
                soc_start_kwh=300.0, local_hour_midpoint=12.0)
    base.update(kw)
    return simulate_hour(HourInput(**base), battery or cfg.battery, solar or cfg.solar,
                         policy or policy_from_config(cfg, mode), CONN)


# ----------------------------------------------------------------------------- 1. normal hour
@pytest.mark.parametrize("mode", ["unmanaged", "rule_based"])
def test_normal_hour(cfg, mode):
    # load 200, solar 50 -> net 150 (below 330, midday): import 150, no export, battery idle in both modes
    r = run(cfg, mode, gross_demand_kw=200, critical_load_kw=100, solar_available_kw=50, soc_start_kwh=400)
    assert r.grid_import_kw == pytest.approx(150.0)
    assert r.export_kw == pytest.approx(0.0)
    assert r.served_load_kw == pytest.approx(200.0)
    assert r.shed_load_kw == 0 and r.unserved_load_kw == 0
    assert r.solar_used_kw == pytest.approx(50.0) and r.solar_curtailed_kw == 0
    assert r.soc_end_kwh == pytest.approx(400.0)
    assert r.grid_import_kwh == pytest.approx(150.0)
    assert r.over_capacity_kw == 0


def test_unmanaged_exports_surplus_solar(cfg):
    # load 100, solar 180 -> export 80, battery idle
    r = run(cfg, "unmanaged", gross_demand_kw=100, solar_available_kw=180)
    assert r.export_kw == pytest.approx(80.0) and r.grid_import_kw == 0 and r.battery_charge_kw == 0


def test_unmanaged_does_not_peak_shave(cfg):
    r = run(cfg, "unmanaged", gross_demand_kw=450, solar_available_kw=20, soc_start_kwh=500)
    assert r.grid_import_kw == pytest.approx(430.0) and r.battery_discharge_kw == 0


def test_overnight_grid_charge_rule_based(cfg):
    # 03:30 midpoint, load 124.1, no solar, soc 300: charge = min(250, 200/0.94=212.77, 330-124.1=205.9) = 205.9
    # import = 124.1 + 205.9 = 330.0; SoC + 205.9*0.94 = 193.546 -> 493.546
    r = run(cfg, "rule_based", gross_demand_kw=124.1, local_hour_midpoint=3.5, soc_start_kwh=300)
    assert r.battery_charge_kw == pytest.approx(205.9, abs=1e-9)
    assert r.grid_import_kw == pytest.approx(330.0, abs=1e-9)
    assert r.soc_end_kwh == pytest.approx(493.546, abs=1e-9)
    assert r.dispatch_reason == "overnight_grid_charge"


def test_no_grid_charge_outside_window(cfg):
    r = run(cfg, "rule_based", gross_demand_kw=124.1, local_hour_midpoint=6.5, soc_start_kwh=300)
    assert r.battery_charge_kw == 0


# ----------------------------------------------------------------------------- 2. battery discharge hour
def test_battery_discharge_hour(cfg):
    # load 450, solar 20: net 430, shave 100 kW; import 330; export 0; served 450
    r = run(cfg, "rule_based", gross_demand_kw=450, solar_available_kw=20, soc_start_kwh=300)
    assert (r.battery_discharge_kw, r.grid_import_kw, r.served_load_kw) == pytest.approx((100.0, 330.0, 450.0))
    # balance by hand: 330 + 20 + 100 = 450 + 0 + 0
    assert r.grid_import_kw + r.solar_used_kw + r.battery_discharge_kw == pytest.approx(450.0)


# ----------------------------------------------------------------------------- 3. blackout, non-islanded solar
BLACKOUT = dict(gross_demand_kw=474.3, critical_load_kw=289.4, solar_available_kw=196.6, soc_start_kwh=500.0,
                grid_import_limit_kw=0.0, local_hour_midpoint=14.5)


def test_blackout_hour_solar_not_islanded_reference_compat(cfg):
    # discharge = min(250 kW rating, (500-100)*0.94 = 376, critical 289.4) = 250
    # served 250; shed = 474.3-289.4 = 184.9; unserved = 289.4-250 = 39.4; solar fully curtailed; import 0
    r = run(cfg, "rule_based", **BLACKOUT)
    assert not cfg.solar.can_run_islanded
    assert r.blackout and r.grid_import_kw == 0 and r.export_kw == 0
    assert r.solar_used_kw == 0 and r.solar_curtailed_kw == pytest.approx(196.6)
    assert r.battery_discharge_kw == pytest.approx(250.0)
    assert r.served_load_kw == pytest.approx(250.0)
    assert r.shed_load_kw == pytest.approx(184.9)
    assert r.unserved_load_kw == pytest.approx(39.4)
    assert r.soc_end_kwh == pytest.approx(234.04255319148937, abs=1e-9)
    assert r.battery_islanding_basis == "reference_compat_assumed"
    assert FLAG_REF_COMPAT in r.flags


def test_blackout_demand_categories_not_double_counted(cfg):
    r = run(cfg, "rule_based", **BLACKOUT)
    assert r.served_load_kw + r.shed_load_kw + r.unserved_load_kw == pytest.approx(474.3)
    assert r.shed_load_kw == pytest.approx(474.3 - 289.4)  # shed is purely non-critical demand
    assert r.unserved_load_kw <= 289.4 + 1e-9               # unserved is purely critical demand


def test_blackout_unmanaged_no_backup_even_with_compat(cfg):
    r = run(cfg, "unmanaged", policy=OperatingPolicy(mode="unmanaged", reference_compat_battery_blackout_discharge=True), **BLACKOUT)
    assert r.battery_discharge_kw == 0 and r.soc_end_kwh == 500.0
    assert r.unserved_load_kw == pytest.approx(289.4) and r.shed_load_kw == pytest.approx(184.9) and r.served_load_kw == 0
    assert r.solar_curtailed_kw == pytest.approx(196.6)
    assert FLAG_NO_BACKUP in r.flags


def test_blackout_unknown_islanding_without_assumption_no_discharge(cfg):
    pol = OperatingPolicy(mode="rule_based", peak_shave_threshold_kw=330.0, reference_compat_battery_blackout_discharge=False)
    r = run(cfg, "rule_based", policy=pol, **BLACKOUT)
    assert cfg.battery.can_island == "unknown"
    assert r.battery_discharge_kw == 0 and r.unserved_load_kw == pytest.approx(289.4)
    assert r.battery_islanding_basis == "unavailable"


def test_blackout_capability_false_overrides_compat_assumption(cfg):
    b = cfg.battery.model_copy(update={"can_island": "false"})
    r = run(cfg, "rule_based", battery=b, **BLACKOUT)
    assert r.battery_discharge_kw == 0 and r.battery_islanding_basis == "unavailable"


def test_blackout_capability_true_is_configured_basis(cfg):
    b = cfg.battery.model_copy(update={"can_island": "true"})
    pol = OperatingPolicy(mode="rule_based", peak_shave_threshold_kw=330.0)  # no compat assumption needed
    r = run(cfg, "rule_based", battery=b, policy=pol, **BLACKOUT)
    assert r.battery_discharge_kw == pytest.approx(250.0) and r.battery_islanding_basis == "configured"
    assert FLAG_REF_COMPAT not in r.flags


def test_blackout_respects_reserve_floor(cfg):
    # soc 110 -> 9.4 kW deliverable; unserved = 289.4-9.4 = 280.0
    r = run(cfg, "rule_based", **{**BLACKOUT, "soc_start_kwh": 110.0})
    assert r.battery_discharge_kw == pytest.approx(9.4, abs=1e-9)
    assert r.unserved_load_kw == pytest.approx(280.0, abs=1e-9)
    assert r.soc_end_kwh == pytest.approx(100.0, abs=1e-9)


def test_blackout_islanded_solar_when_configured(cfg):
    # hypothetical config: solar islandable -> solar serves 196.6; battery covers 289.4-196.6 = 92.8
    # SoC drop 92.8/0.94 = 98.72340425531915 -> 401.27659574468085
    s = cfg.solar.model_copy(update={"can_run_islanded": True})
    r = run(cfg, "rule_based", solar=s, **BLACKOUT)
    assert r.solar_used_kw == pytest.approx(196.6) and r.solar_curtailed_kw == pytest.approx(0.0)
    assert r.battery_discharge_kw == pytest.approx(92.8)
    assert r.unserved_load_kw == pytest.approx(0.0, abs=1e-9)
    assert r.soc_end_kwh == pytest.approx(401.27659574468085, abs=1e-9)


def test_partial_grid_limit_not_implemented(cfg):
    with pytest.raises(NotImplementedError):
        run(cfg, "rule_based", gross_demand_kw=100, grid_import_limit_kw=50.0)


# ----------------------------------------------------------------------------- pre-blackout reference override
def test_pre_outage_override_reports_higher_import_and_peak_shave_override(cfg):
    # load 420, no solar, soc 300, 10:30. Ordinary: shave 90 -> import 330.
    # Override: charge (500-300)/0.94 = 212.7659574468085 -> import 632.7659574468085 (delta 302.7659574468085,
    # 302.7659574468085 above the 330 kW threshold, 32.76595744680851 over the 600 kW connection capacity)
    r = run(cfg, "rule_based", gross_demand_kw=420, soc_start_kwh=300, local_hour_midpoint=10.5, pre_outage_reserve=True)
    o = r.reference_override
    assert o is not None and o.override_active and o.changed_dispatch and o.overrode_peak_shaving
    assert o.ordinary_grid_import_kw == pytest.approx(330.0)
    assert o.override_grid_import_kw == pytest.approx(632.7659574468085, abs=1e-9)
    assert o.grid_import_delta_kw == pytest.approx(302.7659574468085, abs=1e-9)
    assert o.increases_grid_import
    assert o.import_above_peak_shave_threshold_kw == pytest.approx(302.7659574468085, abs=1e-9)
    assert r.over_capacity_kw == pytest.approx(32.76595744680851, abs=1e-9)  # reported, not clamped
    assert r.soc_end_kwh == pytest.approx(500.0, abs=1e-9)
    assert FLAG_REF_OVERRIDE in r.flags


def test_pre_outage_override_full_battery_removes_peak_shaving(cfg):
    # soc already 500: override suppresses the discharge the ordinary policy would do (net 420 -> shave 90)
    r = run(cfg, "rule_based", gross_demand_kw=420, soc_start_kwh=500, local_hour_midpoint=10.5, pre_outage_reserve=True)
    assert r.battery_discharge_kw == 0 and r.grid_import_kw == pytest.approx(420.0)
    assert r.reference_override.changed_dispatch and r.reference_override.increases_grid_import


def test_override_ignored_by_unmanaged(cfg):
    r = run(cfg, "unmanaged", gross_demand_kw=420, soc_start_kwh=300, pre_outage_reserve=True)
    assert r.reference_override is None and r.battery_charge_kw == 0


# ----------------------------------------------------------------------------- invariant sweeps
@pytest.fixture(scope="module")
def inputs(cfg):
    return load_scenario_inputs(DATA / "scenario_inputs_hourly.csv", cfg.facility.timezone)


@pytest.mark.parametrize("mode", ["unmanaged", "rule_based"])
@pytest.mark.parametrize("blackout", [False, True])
@pytest.mark.parametrize("soc", [60.0, 100.0, 300.0, 500.0])
def test_invariants_every_canonical_interval_single_hour(cfg, inputs, mode, blackout, soc):
    pol = policy_from_config(cfg, mode)
    n = 0
    for row in inputs.itertuples(index=False):
        inp = HourInput(interval_hours=row.interval_hours, gross_demand_kw=row.site_load_kw, critical_load_kw=row.critical_load_kw,
                        solar_available_kw=row.solar_kw, soc_start_kwh=soc, local_hour_midpoint=row.local_hour_midpoint,
                        grid_import_limit_kw=0.0 if blackout else None)
        r = simulate_hour(inp, cfg.battery, cfg.solar, pol, CONN)  # raises on any invariant violation
        assert not check_hour_invariants(r, cfg.battery, inp.grid_import_limit_kw)
        if blackout:
            assert r.grid_import_kw == 0 and r.solar_used_kw == 0
        n += 1
    assert n == len(inputs) == 504  # canonical file as supplied; not a universal requirement
