"""Independent, hand-calculated single-hour tests (battery constraints).

Config values used in the hand calculations (read from facility_config.json via fixtures):
capacity 500 kWh, power 250 kW, eta_c = eta_d = 0.94, reserve 20% = 100 kWh, threshold 330 kW.
Expected numbers below are written as literals computed by hand, not by calling engine code.
"""
import pytest

from gridshift.engine import max_charge_kw, max_discharge_kw, policy_from_config, simulate_hour
from gridshift.schemas import HourInput

CONN = 600.0


def hour(**kw):
    base = dict(interval_hours=1.0, gross_demand_kw=0.0, critical_load_kw=0.0, solar_available_kw=0.0,
                soc_start_kwh=300.0, local_hour_midpoint=12.0)
    base.update(kw)
    return HourInput(**base)


def run(cfg, mode, **kw):
    return simulate_hour(hour(**kw), cfg.battery, cfg.solar, policy_from_config(cfg, mode), CONN)


def test_config_parameters_are_read_not_hardcoded(cfg):
    b = cfg.battery
    assert (b.capacity_kwh, b.power_kw, b.charge_efficiency, b.discharge_efficiency) == (500, 250, 0.94, 0.94)
    assert b.reserve_floor_kwh == pytest.approx(100.0)
    assert cfg.battery_dispatch_rule.peak_shave_threshold_kw == 330.0


def test_discharge_efficiency_soc_drop(cfg):
    # net 430, threshold 330 -> discharge 100 kW; SoC drop = 100/0.94 = 106.38297872340425
    r = run(cfg, "rule_based", gross_demand_kw=450, solar_available_kw=20, soc_start_kwh=300)
    assert r.battery_discharge_kw == pytest.approx(100.0, abs=1e-9)
    assert r.soc_end_kwh == pytest.approx(193.61702127659575, abs=1e-9)
    assert r.grid_import_kw == pytest.approx(330.0, abs=1e-9)


def test_charge_efficiency_soc_gain(cfg):
    # surplus 80 kW charges 80 kW; stored = 80*0.94 = 75.2
    r = run(cfg, "rule_based", gross_demand_kw=100, solar_available_kw=180, soc_start_kwh=400)
    assert r.battery_charge_kw == pytest.approx(80.0)
    assert r.soc_end_kwh == pytest.approx(475.2, abs=1e-9)
    assert r.export_kw == pytest.approx(0.0, abs=1e-9)


def test_power_limit_discharge(cfg):
    # wants 370 kW, limited to 250; SoC drop 250/0.94 = 265.95744680851063 -> 234.04255319148937
    r = run(cfg, "rule_based", gross_demand_kw=700, soc_start_kwh=500)
    assert r.battery_discharge_kw == pytest.approx(250.0)
    assert r.grid_import_kw == pytest.approx(450.0)
    assert r.soc_end_kwh == pytest.approx(234.04255319148937, abs=1e-9)


def test_power_limit_charge(cfg):
    # surplus 400 kW, charge limited to 250 kW; export 150 kW; SoC +235
    r = run(cfg, "rule_based", gross_demand_kw=0, solar_available_kw=400, soc_start_kwh=100)
    assert r.battery_charge_kw == pytest.approx(250.0)
    assert r.export_kw == pytest.approx(150.0)
    assert r.soc_end_kwh == pytest.approx(335.0)


def test_reserve_floor_limits_discharge(cfg):
    # 10 kWh above floor -> 9.4 kWh deliverable -> 9.4 kW for 1 h; SoC ends exactly at the 100 kWh floor
    r = run(cfg, "rule_based", gross_demand_kw=430, soc_start_kwh=110)
    assert r.battery_discharge_kw == pytest.approx(9.4, abs=1e-9)
    assert r.soc_end_kwh == pytest.approx(100.0, abs=1e-9)
    assert r.grid_import_kw == pytest.approx(420.6, abs=1e-9)


def test_no_discharge_at_or_below_floor(cfg):
    for soc in (100.0, 60.0):
        r = run(cfg, "rule_based", gross_demand_kw=430, soc_start_kwh=soc)
        assert r.battery_discharge_kw == 0.0
        assert r.soc_end_kwh == pytest.approx(soc)
        assert r.grid_import_kw == pytest.approx(430.0)


def test_capacity_limits_charge(cfg):
    # 20 kWh headroom -> 20/0.94 = 21.27659574468085 kW terminal charge; SoC ends at 500
    r = run(cfg, "rule_based", gross_demand_kw=0, solar_available_kw=100, soc_start_kwh=480)
    assert r.battery_charge_kw == pytest.approx(21.27659574468085, abs=1e-9)
    assert r.soc_end_kwh == pytest.approx(500.0, abs=1e-9)
    assert r.export_kw == pytest.approx(78.72340425531915, abs=1e-9)


def test_full_battery_does_not_charge(cfg):
    r = run(cfg, "rule_based", gross_demand_kw=0, solar_available_kw=100, soc_start_kwh=500)
    assert r.battery_charge_kw == 0.0 and r.export_kw == pytest.approx(100.0)


def test_never_simultaneous_charge_and_discharge(cfg):
    for load, sol in [(450, 20), (100, 180), (200, 0), (700, 0), (0, 400)]:
        for soc in (100, 300, 500):
            r = run(cfg, "rule_based", gross_demand_kw=load, solar_available_kw=sol, soc_start_kwh=soc)
            assert not (r.battery_charge_kw > 0 and r.battery_discharge_kw > 0)


def test_unmanaged_battery_idle_soc_constant(cfg):
    for load, sol, soc in [(450, 20, 300), (100, 180, 300), (700, 0, 500)]:
        r = run(cfg, "unmanaged", gross_demand_kw=load, solar_available_kw=sol, soc_start_kwh=soc)
        assert r.battery_charge_kw == 0 and r.battery_discharge_kw == 0
        assert r.soc_end_kwh == soc == r.soc_start_kwh


def test_interval_duration_half_hour(cfg):
    # dt = 0.5 h: 100 kW for 0.5 h -> SoC drop 100/0.94*0.5 = 53.191489361702125 -> 246.80851063829787; import energy 330*0.5
    r = run(cfg, "rule_based", interval_hours=0.5, gross_demand_kw=450, solar_available_kw=20, soc_start_kwh=300)
    assert r.soc_end_kwh == pytest.approx(246.80851063829787, abs=1e-9)
    assert r.grid_import_kwh == pytest.approx(165.0)
    assert r.grid_import_kw == pytest.approx(330.0)


def test_interval_duration_limits(cfg, battery):
    # usable 10 kWh at dt 0.5: 9.4 kWh / 0.5 h = 18.8 kW; at 500 kWh power limit 250 binds
    assert max_discharge_kw(battery, 110.0, 0.5) == pytest.approx(18.8)
    assert max_discharge_kw(battery, 500.0, 0.5) == pytest.approx(250.0)
    # headroom 5 kWh at dt 2 h: 5/0.94/2 = 2.659574468085106 kW
    assert max_charge_kw(battery, 495.0, 2.0) == pytest.approx(2.6595744680851063, abs=1e-12)


def test_soc_above_capacity_rejected(cfg):
    with pytest.raises(ValueError):
        run(cfg, "rule_based", gross_demand_kw=100, soc_start_kwh=501)
