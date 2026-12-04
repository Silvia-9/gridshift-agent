"""End-to-end SimulationRun and four-layer receipt tests."""
import ast
import hashlib
import json
from pathlib import Path

import pytest

from conftest import ASSUMPTIONS, DATA, ROOT
from gridshift import receipts as receipts_module
from gridshift.data_loader import load_golden_outputs, sha256_file
from gridshift.engine import FLAG_REF_COMPAT, FLAG_REF_OVERRIDE, reference_initial_soc
from gridshift.receipts import build_receipts
from gridshift.runner import build_simulation_run
from gridshift.schemas import CheckStatus, InitialSoC, SimulationRun
from gridshift.tariff import energy_cost, estimate_demand

SCENARIOS = ["normal", "heatwave", "grid_restriction"]
METRICS = {"projected_peak", "estimated_billing_demand", "energy_cost", "demand_charge", "battery_soc", "blackout_shortfall"}
FIXED = dict(run_id="test-run", created_utc=None)


@pytest.fixture(scope="module")
def golden(cfg):
    return load_golden_outputs(DATA / "golden_week_outputs_hourly.csv", cfg.facility.timezone)


@pytest.fixture(scope="module")
def runs(golden):
    return {s: build_simulation_run(DATA, ASSUMPTIONS, s, reference_initial_soc(golden, s), run_id=f"run-{s}") for s in SCENARIOS}


def canon_hash(run):
    payload = {"results": json.loads(run.results.model_dump_json()), "comparison": json.loads(run.comparison.model_dump_json()),
               "receipts": [json.loads(r.model_dump_json()) for r in run.receipts]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# ----------------------------------------------------------------------------- structure
@pytest.mark.parametrize("sid", SCENARIOS)
def test_run_structure(runs, sid, cfg):
    run = runs[sid]
    assert run.metadata.scenario_id == sid and run.metadata.modes == ["unmanaged", "rule_based"] and run.metadata.engine_version
    assert run.inputs.scenario.id == sid and run.inputs.n_intervals == 168
    assert run.inputs.facility_config == cfg                       # full configuration snapshot (incl. assumptions overlay)
    assert run.inputs.initial_soc.provenance == "reference_derived"
    assert run.results.unmanaged.mode == "unmanaged" and run.results.rule_based.mode == "rule_based" and run.results.optimized is None
    assert len(run.results.rule_based.intervals) == len(run.results.unmanaged.intervals) == 168
    assert run.validation.status is CheckStatus.WARN and run.validation.checks and run.validation.warnings
    assert not [c for c in run.validation.checks if c.status is CheckStatus.BLOCK]
    assert {c.check_id.split(":")[0] for c in run.validation.checks} == {"config", "scenario_inputs", "initial_soc"}
    assert any("REFERENCE-DERIVED" in x for x in run.limitations) and any("not independent ground truth" in x for x in run.limitations)
    assert any("UNKNOWN" in x for x in run.limitations)            # islanding capability disclosed as unverified
    assert not any("hardware-verified" in x.lower() and "not" not in x.lower() for x in run.limitations)


def test_reference_compat_warning_only_where_assumption_matters(runs):
    w = lambda s: [x for x in runs[s].validation.warnings if FLAG_REF_COMPAT in x]  # noqa: E731
    assert w("grid_restriction") and "[rule_based]" in w("grid_restriction")[0] and not any("[unmanaged]" in x for x in w("grid_restriction"))
    assert not w("normal") and not w("heatwave")
    assert any(FLAG_REF_OVERRIDE in x for x in runs["grid_restriction"].validation.warnings)
    assert any("REFERENCE_COMPAT" in x for x in runs["grid_restriction"].limitations)
    assert not any("REFERENCE_COMPAT" in x for x in runs["normal"].limitations)


def test_json_round_trip(runs):
    run = runs["grid_restriction"]
    again = SimulationRun.model_validate_json(run.model_dump_json())
    assert again == run


def test_comparison_reconciles_with_results(runs):
    for run in runs.values():
        u, r = run.results.unmanaged.totals, run.results.rule_based.totals
        c, ds = run.comparison, run.comparison.demand_summary
        assert c.delta_grid_import_kwh == pytest.approx(r.grid_import_kwh - u.grid_import_kwh)
        assert c.delta_peak_hourly_import_kw == pytest.approx(r.peak_hourly_import_kw - u.peak_hourly_import_kw)
        assert c.delta_unserved_load_kwh == pytest.approx(r.unserved_load_kwh - u.unserved_load_kwh)
        assert c.delta_shed_load_kwh == pytest.approx(r.shed_load_kwh - u.shed_load_kwh)
        assert c.delta_energy_cost_usd == pytest.approx(ds["rule_based"].energy_cost_usd - ds["unmanaged"].energy_cost_usd)
        assert c.delta_estimated_demand_charge_usd == pytest.approx(ds["rule_based"].estimated_demand_charge_usd - ds["unmanaged"].estimated_demand_charge_usd)
    assert runs["normal"].comparison.delta_peak_hourly_import_kw < 0       # rule-based shaves the unmanaged peak


# ----------------------------------------------------------------------------- receipts
@pytest.mark.parametrize("sid", SCENARIOS)
def test_six_four_layer_receipts_per_mode(runs, sid):
    rs = runs[sid].receipts
    assert len(rs) == 12 and len({r.receipt_id for r in rs}) == 12
    for mode in ("unmanaged", "rule_based"):
        assert {r.metric for r in rs if r.mode == mode} == METRICS
    for r in rs:
        assert r.layer1_result.unit and r.layer1_result.statement                    # layer 1
        assert r.layer2_inputs and all(i.provenance for i in r.layer2_inputs)        # layer 2
        assert r.layer3_calculation.formula and r.layer3_calculation.steps           # layer 3
        assert r.layer4_provenance.provenance and r.layer4_provenance.limitations    # layer 4


@pytest.mark.parametrize("sid", SCENARIOS)
def test_receipts_reconcile_with_outputs(runs, sid):
    run = runs[sid]
    for mode in ("unmanaged", "rule_based"):
        t, ds = getattr(run.results, mode).totals, run.comparison.demand_summary[mode]
        rec = {r.metric: r for r in run.receipts if r.mode == mode}
        assert rec["projected_peak"].layer1_result.value == t.peak_hourly_import_kw
        assert rec["estimated_billing_demand"].layer1_result.value == ds.estimated_billing_demand_kw
        assert rec["energy_cost"].layer1_result.value == ds.energy_cost_usd
        assert rec["demand_charge"].layer1_result.value == ds.estimated_demand_charge_usd
        assert rec["battery_soc"].layer1_result.value == t.soc_end_kwh
        assert rec["blackout_shortfall"].layer1_result.value == t.unserved_load_kwh
        # the final calculation step carries the same number as the headline result
        for metric in ("energy_cost", "demand_charge", "estimated_billing_demand"):
            assert rec[metric].layer3_calculation.steps[-1].value == rec[metric].layer1_result.value
        soc_steps = {s.description: s.value for s in rec["battery_soc"].layer3_calculation.steps}
        assert soc_steps["energy stored"] == t.battery_energy_stored_kwh and soc_steps["energy withdrawn"] == t.battery_energy_withdrawn_kwh
        assert soc_steps["closure residual (should be ~0)"] == pytest.approx(0.0, abs=1e-9)
        inputs = {i.name: i for i in rec["battery_soc"].layer2_inputs}
        assert inputs["initial_soc_kwh"].provenance == "reference_derived"


def test_receipts_cross_check_independent_tariff_call(runs, cfg):
    run = runs["normal"]
    t = run.results.rule_based.totals
    bills = {"2017-08": 556.2, "2017-09": 485.8, "2017-10": 416.5, "2017-11": 450.9, "2017-12": 363.0, "2018-01": 407.6, "2018-02": 363.0,
             "2018-03": 363.0, "2018-04": 363.0, "2018-05": 438.2, "2018-06": 526.0}
    d = estimate_demand(t.peak_hourly_import_kw, "2018-07", bills, cfg.tariff)
    rec = {r.metric: r for r in run.receipts if r.mode == "rule_based"}
    assert rec["estimated_billing_demand"].layer1_result.value == pytest.approx(d.estimated_billing_demand_kw)
    assert d.ratchet_binding and rec["estimated_billing_demand"].layer3_calculation.steps[1].value == pytest.approx(444.96)
    assert rec["energy_cost"].layer1_result.value == pytest.approx(energy_cost(t.grid_import_kwh, cfg.tariff).energy_cost_usd)


def test_receipts_do_not_recalculate_they_reflect_inputs(runs, cfg):
    """Mutating the engine/tariff outputs changes the receipt; the receipt layer has no independent maths."""
    run = runs["grid_restriction"]
    res = run.results.rule_based
    changed = res.model_copy(update={"totals": res.totals.model_copy(update={"unserved_load_kwh": 123.456, "peak_hourly_import_kw": 777.0})})
    d = estimate_demand(777.0, "2018-07", {"2018-03": 100.0}, cfg.tariff)
    en = energy_cost(1000.0, cfg.tariff)
    rec = {r.metric: r for r in build_receipts(changed, d, en, cfg)}
    assert rec["blackout_shortfall"].layer1_result.value == 123.456
    assert rec["projected_peak"].layer1_result.value == 777.0
    assert rec["energy_cost"].layer1_result.value == en.energy_cost_usd == pytest.approx(75.0)
    assert rec["estimated_billing_demand"].layer1_result.value == d.estimated_billing_demand_kw == pytest.approx(854.7)


def test_receipt_module_contains_no_arithmetic():
    tree = ast.parse(Path(receipts_module.__file__).read_text(encoding="utf-8"))
    ops = [n for n in ast.walk(tree) if isinstance(n, (ast.BinOp, ast.AugAssign))]
    assert ops == [], f"receipts.py must only format upstream values, found arithmetic at lines {[n.lineno for n in ops]}"


def test_blackout_receipt_discloses_assumption(runs):
    rb = {r.metric: r for r in runs["grid_restriction"].receipts if r.mode == "rule_based"}["blackout_shortfall"]
    assert FLAG_REF_COMPAT in rb.layer4_provenance.assumption_flags
    assert any(FLAG_REF_COMPAT in w for w in rb.layer4_provenance.warnings)
    assert any("NOT confirmed real-world backup" in x for x in rb.layer4_provenance.limitations)
    assert next(i for i in rb.layer2_inputs if i.name == "battery_can_island").provenance == "unverified"
    assert rb.layer1_result.value == pytest.approx(745.3, abs=0.05)
    um = {r.metric: r for r in runs["grid_restriction"].receipts if r.mode == "unmanaged"}["blackout_shortfall"]
    assert FLAG_REF_COMPAT not in um.layer4_provenance.assumption_flags
    assert um.layer1_result.value > rb.layer1_result.value                      # without backup, more critical load is unserved


def test_no_blackout_receipt_is_zero_by_construction(runs):
    r = {x.metric: x for x in runs["normal"].receipts if x.mode == "rule_based"}["blackout_shortfall"]
    assert r.layer1_result.value == 0 and "No blackout" in r.layer1_result.statement


# ----------------------------------------------------------------------------- integrity
def test_integrity_hashes(runs, golden):
    run = runs["normal"]
    assert len(run.integrity.output_sha256) == 64 and run.integrity.output_sha256 == canon_hash(run)
    for name in ("facility_config.json", "scenario_inputs_hourly.csv", "bill_history.csv"):
        assert run.integrity.input_sha256[name] == sha256_file(DATA / name)
    assert run.integrity.input_sha256["assumptions.json"] == sha256_file(ASSUMPTIONS)
    assert run.integrity.input_sha256 == run.inputs.dataset_reference
    # deterministic: same inputs -> same output hash even with different run id / timestamp
    again = build_simulation_run(DATA, ASSUMPTIONS, "normal", reference_initial_soc(golden, "normal"), run_id="other-id")
    assert again.integrity.output_sha256 == run.integrity.output_sha256 and again.metadata.run_id != run.metadata.run_id
    # sensitive to inputs
    other = build_simulation_run(DATA, ASSUMPTIONS, "normal", InitialSoC(soc_kwh=300.0, provenance="metered", source="BMS"))
    assert other.integrity.output_sha256 != run.integrity.output_sha256


def test_integrity_detects_tampering(runs):
    run = runs["heatwave"].model_copy(deep=True)
    assert canon_hash(run) == run.integrity.output_sha256
    run.results.rule_based.intervals[5].result.grid_import_kw += 1.0
    assert canon_hash(run) != run.integrity.output_sha256
    run2 = runs["heatwave"].model_copy(deep=True)
    run2.receipts[0].layer1_result.value += 1.0
    assert canon_hash(run2) != run2.integrity.output_sha256


def test_josephs_data_hashes_unchanged_after_runs(runs):
    manifest = json.loads((ROOT / "tests" / "joseph_data_manifest.json").read_text(encoding="utf-8-sig"))
    for rel, digest in manifest.items():
        assert sha256_file(ROOT / rel) == digest


# ----------------------------------------------------------------------------- user initial SoC / blocking
def test_user_supplied_initial_soc_run_is_distinguished(cfg):
    run = build_simulation_run(DATA, ASSUMPTIONS, "normal", InitialSoC(soc_kwh=300.0, provenance="metered", source="BMS reading 2018-07-09"))
    assert run.inputs.initial_soc.provenance == "metered" and run.results.rule_based.intervals[0].result.soc_start_kwh == 300.0
    assert not any("REFERENCE-DERIVED" in x for x in run.limitations)
    assert any("metered" in x for x in run.limitations)
    rec = {r.metric: r for r in run.receipts if r.mode == "rule_based"}["battery_soc"]
    assert next(i for i in rec.layer2_inputs if i.name == "initial_soc_kwh").provenance == "metered"
    assert not any("REFERENCE-DERIVED" in x for x in rec.layer4_provenance.limitations)


def test_blocked_input_yields_no_results(cfg):
    bad = cfg.model_copy(update={"battery_dispatch_rule": cfg.battery_dispatch_rule.model_copy(update={"peak_shave_threshold_kw": 700.0})})
    run = build_simulation_run(DATA, ASSUMPTIONS, "normal", InitialSoC(soc_kwh=300.0, provenance="user_supplied"), cfg_override=bad)
    assert run.validation.status is CheckStatus.BLOCK
    assert run.results.unmanaged is None and run.results.rule_based is None and run.receipts == []
    assert any("BLOCKED" in x for x in run.limitations)


def test_initial_soc_over_capacity_blocks_run():
    run = build_simulation_run(DATA, ASSUMPTIONS, "normal", InitialSoC(soc_kwh=600.0, provenance="user_supplied"))
    assert run.validation.status is CheckStatus.BLOCK and run.results.rule_based is None


def test_can_island_false_weekly_run_end_to_end(cfg, golden):
    c = cfg.model_copy(update={"battery": cfg.battery.model_copy(update={"can_island": "false"})})
    run = build_simulation_run(DATA, ASSUMPTIONS, "grid_restriction", reference_initial_soc(golden, "grid_restriction"), cfg_override=c)
    assert run.results.rule_based.totals.blackout_battery_discharge_kwh == 0
    assert not any(FLAG_REF_COMPAT in w for w in run.validation.warnings if w.startswith("[rule_based]"))
    assert run.results.rule_based.totals.unserved_load_kwh == pytest.approx(run.results.unmanaged.totals.unserved_load_kwh)
