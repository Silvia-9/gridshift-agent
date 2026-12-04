"""Loader and validation tests. Raw data is never modified; problems are reported, not repaired."""
import json

import numpy as np
import pandas as pd
import pytest

from gridshift.data_loader import (derive_interval_hours, load_bill_history, load_golden_outputs, load_meter_feed_raw,
                                   load_scenario_inputs, parse_utc, sha256_file)
from gridshift.schemas import CheckStatus, InitialSoC
from gridshift.validation import (find_constant_runs, reference_soc_step_analysis, validate_config,
                                  validate_initial_soc, validate_meter_feed, validate_scenario_inputs)

from conftest import DATA, ROOT

TZ = "America/Chicago"


# ----------------------------------------------------------------------------- Joseph's files untouched
def test_josephs_files_unchanged():
    manifest = json.loads((ROOT / "tests" / "joseph_data_manifest.json").read_text(encoding="utf-8-sig"))
    assert len(manifest) >= 12
    for rel, digest in manifest.items():
        assert sha256_file(ROOT / rel) == digest, f"{rel} changed"


# ----------------------------------------------------------------------------- config
def test_config_loads_and_overlay_applied(loaded, cfg):
    assert cfg.dataset_version == "2.0"
    assert cfg.battery.can_island == "unknown"             # not in Joseph's file
    assert "can_island" not in loaded.raw["battery"]        # raw dict unchanged
    assert cfg.solar.can_run_islanded is False
    assert cfg.tariff.ratchet_exception_threshold_kw == 20.0
    assert cfg.battery_dispatch_rule.grid_charge_start_hour == 0 and cfg.battery_dispatch_rule.grid_charge_end_hour == 6
    assert cfg.assumptions.reference_compat.provenance == "assumed"


def test_config_validation_individual_results(cfg, loaded):
    rep = validate_config(cfg, loaded.raw)
    assert rep.status is CheckStatus.WARN and not rep.blocks
    assert rep.get("config.battery_islanding_declared").status is CheckStatus.WARN
    assert rep.get("config.reference_compat_active").status is CheckStatus.WARN
    assert rep.get("config.tariff_placeholders").status is CheckStatus.WARN
    assert rep.get("config.round_trip_consistent").status is CheckStatus.PASS
    assert rep.get("config.threshold_within_connection").status is CheckStatus.PASS
    assert rep.get("config.blackout_hours_consistent").status is CheckStatus.PASS


def test_config_blocks_threshold_over_connection(cfg):
    bad = cfg.model_copy(update={"battery_dispatch_rule": cfg.battery_dispatch_rule.model_copy(update={"peak_shave_threshold_kw": 700.0})})
    assert validate_config(bad).get("config.threshold_within_connection").status is CheckStatus.BLOCK


def test_islanding_known_gives_pass(cfg):
    compat = cfg.assumptions.reference_compat.model_copy(update={"battery_blackout_discharge": False})
    c = cfg.model_copy(update={"battery": cfg.battery.model_copy(update={"can_island": "true"}),
                               "assumptions": cfg.assumptions.model_copy(update={"reference_compat": compat})})
    rep = validate_config(c)
    assert rep.get("config.battery_islanding_declared").status is CheckStatus.PASS
    assert rep.get("config.reference_compat_active").status is CheckStatus.PASS


# ----------------------------------------------------------------------------- initial SoC
def test_initial_soc_validation(battery):
    ok = validate_initial_soc(InitialSoC(soc_kwh=400, provenance="user_supplied"), battery)
    assert ok.status is CheckStatus.PASS
    ref = validate_initial_soc(InitialSoC(soc_kwh=500, provenance="reference_derived", source="golden first row"), battery)
    assert ref.get("soc.provenance").status is CheckStatus.WARN
    assert validate_initial_soc(InitialSoC(soc_kwh=501, provenance="user_supplied"), battery).status is CheckStatus.BLOCK
    assert validate_initial_soc(InitialSoC(soc_kwh=50, provenance="user_supplied"), battery).get("soc.above_reserve").status is CheckStatus.WARN


# ----------------------------------------------------------------------------- interval duration
def test_derive_interval_hours():
    ts = parse_utc(pd.Series(["2018-07-09T06:00Z", "2018-07-09T07:00Z", "2018-07-09T09:00Z", "2018-07-09T09:30Z"]))
    d = derive_interval_hours(ts, 1.0)
    assert d.interval_hours.tolist() == [1.0, 1.0, 2.0, 0.5]
    assert d.interval_hours_source.tolist() == ["nominal_declared", "derived", "derived", "derived"]


def test_scenario_inputs_normalization_midpoints():
    df = load_scenario_inputs(DATA / "scenario_inputs_hourly.csv", TZ)
    assert len(df) == 504 and set(df.interval_hours) == {1.0}
    first = df.iloc[0]  # interval ending 01:00 CDT -> midpoint 00:30
    assert first.local_hour_midpoint == pytest.approx(0.5) and first.local_date == "2018-07-09"
    assert df.iloc[23].local_hour_midpoint == pytest.approx(23.5) and df.iloc[23].local_date == "2018-07-09"  # interval ends 00:00 next day


def test_scenario_inputs_validate_clean(cfg):
    rep = validate_scenario_inputs(load_scenario_inputs(DATA / "scenario_inputs_hourly.csv", TZ), cfg)
    assert not rep.blocks, [b.message for b in rep.blocks]
    assert rep.get("ts.missing_intervals").status is CheckStatus.PASS
    assert rep.get("ts.duplicates").status is CheckStatus.PASS
    assert rep.get("values.devices_sum_to_site_load").status is CheckStatus.PASS
    assert rep.get("values.critical_matches_shares").status is CheckStatus.PASS
    assert rep.get("provenance.modelled_inputs").status is CheckStatus.WARN


@pytest.fixture
def scen():
    return load_scenario_inputs(DATA / "scenario_inputs_hourly.csv", TZ)


def test_scenario_missing_interval_blocks(cfg, scen):
    bad = scen.drop(index=[10, 11]).reset_index(drop=True)
    r = validate_scenario_inputs(bad, cfg).get("ts.missing_intervals")
    assert r.status is CheckStatus.BLOCK and r.details["gaps"][0]["missing_intervals"] == 2


def test_scenario_duplicate_blocks(cfg, scen):
    bad = pd.concat([scen, scen.iloc[[5]]], ignore_index=True)
    assert validate_scenario_inputs(bad, cfg).get("ts.duplicates").status is CheckStatus.BLOCK


def test_scenario_ordering_blocks(cfg, scen):
    bad = scen.copy()
    bad.iloc[[3, 4]] = bad.iloc[[4, 3]].values
    assert validate_scenario_inputs(bad, cfg).get("ts.ordering").status is CheckStatus.BLOCK


def test_scenario_invalid_and_unit_errors_block(cfg, scen):
    neg = scen.copy(); neg.loc[3, "hvac_kw"] = -1.0
    assert validate_scenario_inputs(neg, cfg).get("values.valid").status is CheckStatus.BLOCK
    nan = scen.copy(); nan.loc[3, "solar_kw"] = float("nan")
    assert validate_scenario_inputs(nan, cfg).get("values.valid").status is CheckStatus.BLOCK
    watts = scen.copy(); watts["site_load_kw"] = watts["site_load_kw"] * 1000
    rep = validate_scenario_inputs(watts, cfg)
    assert rep.get("units.kw_plausible").status is CheckStatus.BLOCK
    assert rep.get("values.devices_sum_to_site_load").status is CheckStatus.BLOCK


def test_scenario_missing_column_blocks(cfg, scen):
    rep = validate_scenario_inputs(scen.drop(columns=["solar_kw"]), cfg)
    assert rep.status is CheckStatus.BLOCK and rep.get("schema.columns").status is CheckStatus.BLOCK


# ----------------------------------------------------------------------------- raw meter feed (Joseph's planted issues)
@pytest.fixture(scope="module")
def meter():
    return load_meter_feed_raw(DATA / "meter_feed_raw.csv")


def test_meter_loader_preserves_raw_records(meter):
    assert len(meter) == 167                                 # no repair, no de-dup, no gap filling
    assert int(meter.ts_utc.duplicated().sum()) == 1
    assert meter.source_row.tolist() == list(range(167))


def test_meter_feed_detects_planted_issues(cfg, meter):
    rep = validate_meter_feed(meter, cfg)
    miss = rep.get("ts.missing_intervals")
    assert miss.status is CheckStatus.WARN
    assert sum(g["missing_intervals"] for g in miss.details["gaps"]) == 2
    assert miss.details["gaps"][0]["first_missing"] == "2018-07-10T08:00Z"   # 03:00 CDT hour-ending
    dup = rep.get("ts.duplicates")
    assert dup.status is CheckStatus.WARN and len(dup.details["duplicates"]) == 1
    assert dup.details["duplicates"][0]["ts"] == "2018-07-12T15:00Z" and dup.details["duplicates"][0]["identical_values"] is True
    stuck = rep.get("meter.stuck_readings")
    # meter_feed_raw.csv is classified actual_meter (synthetic but a RAW feed): no 330 kW exemption.
    planted = [r for r in stuck.details["runs"] if r["value_kw"] == 142.0]
    assert stuck.status is CheckStatus.WARN and len(planted) == 1
    run = planted[0]
    assert (run["length"], run["column"]) == (8, "import_kw")
    assert run["start_local"] == "2018-07-14T23:00-05:00" and run["end_local"] == "2018-07-15T06:00-05:00"
    assert rep.status is CheckStatus.WARN and not rep.blocks


def test_meter_feed_strict_mode_blocks(cfg, meter):
    rep = validate_meter_feed(meter, cfg, strict=True)
    assert rep.get("ts.missing_intervals").status is CheckStatus.BLOCK
    assert rep.get("ts.duplicates").status is CheckStatus.BLOCK
    assert rep.get("meter.stuck_readings").status is CheckStatus.BLOCK
    assert rep.status is CheckStatus.BLOCK


def _synthetic_meter(values, start="2018-07-09T06:00Z"):
    ts = pd.date_range(pd.Timestamp(start), periods=len(values), freq="h")
    df = pd.DataFrame({"source_row": range(len(values)), "meter_id": "M",
                       "interval_end_utc": ts.strftime("%Y-%m-%dT%H:%MZ"),
                       "interval_end_local": ts.tz_convert("America/Chicago").strftime("%Y-%m-%dT%H:%M%z"),
                       "import_kw": values, "export_kw": 0.0, "ts_utc": ts})
    return pd.concat([df, derive_interval_hours(df["ts_utc"], 1.0)], axis=1)


def test_actual_meter_repeating_330_is_flagged_stuck(cfg):
    df = _synthetic_meter([200, 330.0, 330.0, 330.0, 330.0, 330.0, 250, 260])
    rep = validate_meter_feed(df, cfg)                       # default data_source = actual_meter
    stuck = rep.get("meter.stuck_readings")
    assert stuck.status is CheckStatus.WARN
    assert [(r["value_kw"], r["length"]) for r in stuck.details["runs"]] == [(330.0, 5)]
    assert validate_meter_feed(df, cfg, strict=True).get("meter.stuck_readings").status is CheckStatus.BLOCK


def test_other_repeated_actual_readings_flagged(cfg):
    df = _synthetic_meter([200, 142.0, 142.0, 142.0, 142.0, 250, 260])
    assert validate_meter_feed(df, cfg).get("meter.stuck_readings").status is CheckStatus.WARN
    short = _synthetic_meter([200, 142.0, 142.0, 142.0, 250, 260])   # 3 < min run of 4
    assert validate_meter_feed(short, cfg).get("meter.stuck_readings").status is CheckStatus.PASS


def test_unknown_data_source_rejected(cfg, meter):
    with pytest.raises(ValueError):
        validate_meter_feed(meter, cfg, data_source="whatever")


@pytest.fixture(scope="module")
def generated_rule_based_feed(loaded):
    """Engine-generated rule-based import/export for the normal week, shaped like a meter feed."""
    from gridshift.engine import reference_initial_soc, simulate_scenario
    cfg = loaded.config
    scen = next(s for s in cfg.scenarios if s.id == "normal")
    rows = load_scenario_inputs(DATA / "scenario_inputs_hourly.csv", TZ)
    rows = rows[rows.scenario == "normal"]
    golden = load_golden_outputs(DATA / "golden_week_outputs_hourly.csv", TZ)
    res = simulate_scenario(cfg, scen, rows, "rule_based", reference_initial_soc(golden, "normal"))
    df = pd.DataFrame({"source_row": range(len(res.intervals)), "meter_id": "GEN",
                       "interval_end_utc": [r.interval_end_utc for r in res.intervals],
                       "interval_end_local": [r.interval_end_local for r in res.intervals],
                       "import_kw": [r.result.grid_import_kw for r in res.intervals],
                       "export_kw": [r.result.export_kw for r in res.intervals]})
    df["ts_utc"] = parse_utc(df["interval_end_utc"])
    return pd.concat([df, derive_interval_hours(df["ts_utc"], 1.0)], axis=1)


def test_generated_rule_based_330_plateaus_not_flagged(cfg, generated_rule_based_feed):
    rep = validate_meter_feed(generated_rule_based_feed, cfg, data_source="generated_rule_based")
    plateaus = rep.get("meter.threshold_plateaus").details["runs"]
    assert plateaus and all(abs(p["value_kw"] - 330.0) <= 0.05 for p in plateaus)
    assert rep.get("meter.stuck_readings").status is CheckStatus.PASS


def test_same_generated_feed_as_actual_meter_is_flagged(cfg, generated_rule_based_feed):
    rep = validate_meter_feed(generated_rule_based_feed, cfg, data_source="actual_meter")
    assert rep.get("meter.stuck_readings").status is CheckStatus.WARN
    assert rep.get("meter.threshold_plateaus").details["runs"] == []


def test_generated_exemption_does_not_hide_other_stuck_values(cfg, meter):
    rep = validate_meter_feed(meter, cfg, data_source="generated_rule_based")
    runs = rep.get("meter.stuck_readings").details["runs"]
    assert [(r["value_kw"], r["length"]) for r in runs] == [(142.0, 8)]
    assert all(p["value_kw"] == 330.0 for p in rep.get("meter.threshold_plateaus").details["runs"])


def test_meter_conflicting_duplicate_blocks(cfg, meter):
    bad = meter.copy()
    dup_idx = bad.index[bad.ts_utc.duplicated(keep="first")][0]
    bad.loc[dup_idx, "import_kw"] += 5.0
    assert validate_meter_feed(bad, cfg).get("ts.duplicates").status is CheckStatus.BLOCK


def test_meter_unit_error_and_negative(cfg, meter):
    kw = meter.copy(); kw["import_kw"] = kw["import_kw"] * 1000
    assert validate_meter_feed(kw, cfg).get("units.kw_plausible").status is CheckStatus.BLOCK
    neg = meter.copy(); neg.loc[0, "import_kw"] = -3.0
    assert validate_meter_feed(neg, cfg).get("values.valid").status is CheckStatus.BLOCK


def test_meter_input_not_mutated_by_validation(cfg, meter):
    before = meter.copy(deep=True)
    validate_meter_feed(meter, cfg)
    pd.testing.assert_frame_equal(before, meter)


def test_find_constant_runs_gap_breaks_run():
    vals = np.array([5, 5, 5, 5, 5, 5.0])
    ok = np.array([True, True, True, False, True, True])  # a gap before index 3
    assert find_constant_runs(vals, ok, 4) == []
    assert find_constant_runs(vals, np.ones(6, bool), 4) == [(0, 5)]


def test_unexpected_ordering_reported_on_meter(cfg, meter):
    bad = meter.iloc[::-1].reset_index(drop=True)
    assert validate_meter_feed(bad, cfg).get("ts.ordering").status is CheckStatus.WARN


# ----------------------------------------------------------------------------- reference file self-consistency (SoC discrepancy)
def test_reference_soc_step_residual_explained_by_rounding(battery):
    """Joseph's validation reported a max SoC-step residual of 0.0096 kWh. That is a rounding artefact: every
    field in golden_week_outputs_hourly.csv is rounded to 0.01 (half-ulp 0.005). The analytic bound is
    0.005 + 0.005 + 0.005*eta_c + 0.005/eta_d = 0.02002 kWh. We check against that bound, not a loosened tolerance."""
    g = load_golden_outputs(DATA / "golden_week_outputs_hourly.csv", TZ)
    a = reference_soc_step_analysis(g, battery)
    assert a["rounding_bound_kwh"] == pytest.approx(0.005 * (2 + 0.94 + 1 / 0.94), abs=1e-12)
    assert a["max_abs_residual_kwh"] <= a["rounding_bound_kwh"]


def test_reference_soc_chain_continuity():
    g = load_golden_outputs(DATA / "golden_week_outputs_hourly.csv", TZ)
    for _, grp in g.groupby("scenario"):
        assert grp.soc_start_kwh.values[1:] == pytest.approx(grp.soc_end_kwh.values[:-1], abs=1e-9)


def test_bill_history_loads():
    b = load_bill_history(DATA / "bill_history.csv")
    assert len(b) == 12 and b.billing_month.iloc[0] == "2017-07"
    assert "proxy" in b.provenance.iloc[0]
