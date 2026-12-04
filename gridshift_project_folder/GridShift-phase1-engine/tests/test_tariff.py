"""Ratchet and demand-estimate tests (hand-calculated). Tariff values are placeholders (see tariff.py)."""
import pytest

from gridshift.schemas import TariffConfig
from gridshift.tariff import estimate_demand, prior_months, ratchet_floor


@pytest.fixture
def tariff(cfg):
    return cfg.tariff


# Joseph's bill_history.csv billed peaks, Aug 2017 - Jun 2018 (literals copied from the file for hand calculation)
BILLS = {"2017-07": 462.9, "2017-08": 556.2, "2017-09": 485.8, "2017-10": 416.5, "2017-11": 450.9, "2017-12": 363.0,
         "2018-01": 407.6, "2018-02": 363.0, "2018-03": 363.0, "2018-04": 363.0, "2018-05": 438.2, "2018-06": 526.0}


def test_config_tariff_values(tariff):
    assert (tariff.ratchet_pct, tariff.ratchet_lookback_months, tariff.ratchet_exception_threshold_kw) == (80, 11, 20.0)


def test_prior_months_window_excludes_current_and_crosses_year():
    assert prior_months("2018-07", 11) == ["2017-08", "2017-09", "2017-10", "2017-11", "2017-12", "2018-01",
                                           "2018-02", "2018-03", "2018-04", "2018-05", "2018-06"]
    assert prior_months("2018-01", 3) == ["2017-10", "2017-11", "2017-12"]
    assert len(prior_months("2018-07", 11)) == 11 and "2018-07" not in prior_months("2018-07", 11)


def test_ratchet_floor_july_2018_hand_calculated(tariff):
    # window Aug-2017..Jun-2018; max = 556.2 (Aug 2017); floor = 0.8 * 556.2 = 444.96. Jul-2017 (462.9) is outside the window.
    r = ratchet_floor("2018-07", BILLS, tariff)
    assert r.prior_window_peak_kw == pytest.approx(556.2)
    assert r.ratchet_floor_kw == pytest.approx(444.96, abs=1e-9)
    assert not r.exception_applied
    assert "2017-07" not in r.window_peaks_kw


def test_ratchet_window_is_explicit_old_peak_ignored(tariff):
    r = ratchet_floor("2018-07", {**BILLS, "2017-07": 9999.0, "2018-07": 8888.0}, tariff)  # before window / current month
    assert r.prior_window_peak_kw == pytest.approx(556.2)


def test_ratchet_exception_at_threshold_not_applied(tariff):
    # prior peak exactly 20.0 kW (<= 20): ratchet NOT applied -> floor 0 (would otherwise be 16.0)
    r = ratchet_floor("2018-07", {"2018-03": 20.0, "2018-04": 12.0}, tariff)
    assert r.exception_applied and r.ratchet_floor_kw == 0.0


def test_ratchet_applies_just_above_threshold(tariff):
    # 20.01 kW > 20 -> floor = 0.8 * 20.01 = 16.008
    r = ratchet_floor("2018-07", {"2018-03": 20.01}, tariff)
    assert not r.exception_applied and r.ratchet_floor_kw == pytest.approx(16.008, abs=1e-9)


def test_ratchet_exception_threshold_is_configurable(tariff):
    t = tariff.model_copy(update={"ratchet_exception_threshold_kw": 50.0})
    assert ratchet_floor("2018-07", {"2018-03": 40.0}, t).exception_applied
    assert not ratchet_floor("2018-07", {"2018-03": 60.0}, t).exception_applied


def test_ratchet_no_history_is_exception(tariff):
    r = ratchet_floor("2018-07", {}, tariff)
    assert r.prior_window_peak_kw == 0.0 and r.exception_applied and r.ratchet_floor_kw == 0.0


def test_estimate_demand_normal_week_ratchet_binds(tariff):
    # weekly hourly peak 330 -> 15-min proxy 363.0; floor 444.96 binds; charge 444.96 * 8.5 = 3782.16
    d = estimate_demand(330.0, "2018-07", BILLS, tariff)
    assert d.estimated_15min_peak_kw == pytest.approx(363.0)
    assert d.ratchet.ratchet_floor_kw == pytest.approx(444.96)
    assert d.estimated_billing_demand_kw == pytest.approx(444.96) and d.ratchet_binding
    assert d.estimated_demand_charge_usd == pytest.approx(3782.16, abs=1e-6)
    assert "ILLUSTRATIVE" in d.label


def test_estimate_demand_heatwave_peak_binds(tariff):
    # 420.8 * 1.1 = 462.88 > 444.96; charge 462.88 * 8.5 = 3934.48
    d = estimate_demand(420.8, "2018-07", BILLS, tariff)
    assert d.estimated_15min_peak_kw == pytest.approx(462.88)
    assert d.estimated_billing_demand_kw == pytest.approx(462.88) and not d.ratchet_binding
    assert d.estimated_demand_charge_usd == pytest.approx(3934.48, abs=1e-6)
