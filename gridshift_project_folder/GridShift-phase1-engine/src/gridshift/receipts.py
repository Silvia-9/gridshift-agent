"""Four-layer calculation receipts.

Receipts are generated from the *engine's and tariff module's actual outputs* (ModeTotals, DemandEstimate,
EnergyCost). This module does no arithmetic on physical or tariff quantities: every number shown is a field
already computed upstream. Expressions are formatted strings that display those fields.

Layers (as implemented):
  1. layer1_result       - the result, unit and a one-line statement.
  2. layer2_inputs       - inputs used, each with provenance and source.
  3. layer3_calculation  - formula and the calculation steps with the values that appear in the outputs.
  4. layer4_provenance   - provenance class, limitations, warnings and assumption flags.
"""
from __future__ import annotations

from .engine import FLAG_REF_COMPAT, FLAG_REF_OVERRIDE
from .schemas import (CalcStep, FacilityConfig, ModeResult, Receipt, ReceiptCalculation, ReceiptInput,
                      ReceiptProvenance, ReceiptResult)
from .tariff import DemandEstimate, EnergyCost

COMMON_LIMITATIONS = [
    "Loads, solar and temperature are modelled (NREL ComStock / PVWatts typical year); production and EV schedules are assumptions; nothing here is metered.",
    "Outputs of the engine are checked against Joseph's generated reference outputs, which are regression evidence, not independent ground truth.",
]
TARIFF_LIMITATIONS = [
    "Energy rate, demand charge and fixed charges are PLACEHOLDERS from Joseph's config; this is not an exact utility bill.",
    "Hourly-to-15-minute uplift (x1.10) is an illustrative proxy; true 15-minute metering is unavailable.",
    "Weekly peak stands in for the billing-month peak; the result is not a complete monthly bill reconstruction.",
    "Bill history is modelled; Jul-Dec 2017 months use the same 2018 months as a proxy. 4CP transmission charges are not modelled.",
]


def _f(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}"


def _flags(res: ModeResult) -> list[str]:
    out = []
    if res.totals.reference_compat_intervals:
        out.append(FLAG_REF_COMPAT)
    if res.totals.reference_override_intervals:
        out.append(FLAG_REF_OVERRIDE)
    return out


def build_receipts(res: ModeResult, demand: DemandEstimate, energy: EnergyCost, cfg: FacilityConfig) -> list[Receipt]:
    t, m, b = res.totals, res.mode, cfg.battery
    flags, warns = _flags(res), list(res.warnings)
    sid = res.scenario_id
    rid = lambda name: f"{sid}.{m}.{name}"  # noqa: E731
    soc_prov = res.initial_soc.provenance
    out: list[Receipt] = []

    # --- projected peak
    out.append(Receipt(
        receipt_id=rid("projected_peak"), metric="projected_peak", mode=m,
        layer1_result=ReceiptResult(value=t.peak_hourly_import_kw, unit="kW",
                                    statement=f"Highest hourly-average grid import in the scenario week: {_f(t.peak_hourly_import_kw, 1)} kW (interval ending {t.peak_interval_end_local})."),
        layer2_inputs=[
            ReceiptInput(name="n_intervals", value=t.n_intervals, unit="intervals", provenance="derived", source="engine"),
            ReceiptInput(name="peak_shave_threshold_kw", value=cfg.battery_dispatch_rule.peak_shave_threshold_kw, unit="kW", provenance="assumed", source="facility_config.battery_dispatch_rule (Joseph's)") if m == "rule_based" else
            ReceiptInput(name="peak_shave_policy", value="not applied (unmanaged)", provenance="assumed", source="approved unmanaged policy"),
            ReceiptInput(name="initial_soc_kwh", value=t.soc_start_kwh, unit="kWh", provenance=soc_prov, source=res.initial_soc.source),
            ReceiptInput(name="connection_capacity_kw", value=cfg.facility.connection_capacity_kw, unit="kW", provenance="assumed", source="facility_config (placeholder)"),
        ],
        layer3_calculation=ReceiptCalculation(formula="peak = max over intervals of grid_import_kw; grid_import_kw = max(0, load - solar + charge - discharge)",
                                              steps=[CalcStep(description="maximum interval-average grid import", expression=f"max of {t.n_intervals} intervals", value=t.peak_hourly_import_kw, unit="kW"),
                                                     CalcStep(description="intervals above connection capacity (reported, not clamped)", expression="count(import > connection_capacity_kw)", value=float(t.over_capacity_hours), unit="intervals"),
                                                     CalcStep(description="largest excess over connection capacity", expression="max(import - connection_capacity_kw, 0)", value=t.max_over_capacity_kw, unit="kW")]),
        layer4_provenance=ReceiptProvenance(provenance="modelled",
                                            limitations=[*COMMON_LIMITATIONS, "Hourly-average power; the true 15-minute peak (what Oncor bills) is higher or equal."],
                                            warnings=warns, assumption_flags=flags)))

    # --- estimated billing demand
    r = demand.ratchet
    ratchet_text = (f"exception applied (prior peak {_f(r.prior_window_peak_kw, 1)} kW <= {_f(r.exception_threshold_kw, 1)} kW): floor 0" if r.exception_applied
                    else f"{_f(r.ratchet_pct, 0)}% x prior-window peak {_f(r.prior_window_peak_kw, 1)} kW")
    out.append(Receipt(
        receipt_id=rid("estimated_billing_demand"), metric="estimated_billing_demand", mode=m,
        layer1_result=ReceiptResult(value=demand.estimated_billing_demand_kw, unit="kW",
                                    statement=f"Estimated billing demand {_f(demand.estimated_billing_demand_kw, 2)} kW ({'ratchet floor binds' if demand.ratchet_binding else 'estimated 15-min peak binds'}). Illustrative proxy."),
        layer2_inputs=[
            ReceiptInput(name="weekly_peak_hourly_kw", value=demand.weekly_peak_hourly_kw, unit="kW", provenance="modelled", source="engine"),
            ReceiptInput(name="uplift_factor_hourly_to_15min", value=demand.uplift_factor, provenance="assumed", source="facility_config.tariff (illustrative proxy)"),
            ReceiptInput(name="ratchet_pct", value=r.ratchet_pct, unit="%", provenance="assumed", source="facility_config.tariff"),
            ReceiptInput(name="ratchet_window", value=f"{r.window_months[0]}..{r.window_months[-1]} ({len(r.window_months)} months, excl. {r.billing_month})", provenance="derived", source="tariff.prior_months"),
            ReceiptInput(name="prior_window_peak_kw", value=r.prior_window_peak_kw, unit="kW", provenance="billed", source="bill_history.csv (modelled; 2017 months proxied from 2018)"),
            ReceiptInput(name="ratchet_exception_threshold_kw", value=r.exception_threshold_kw, unit="kW", provenance="user_supplied", source="config/assumptions.json (not in Joseph's config)"),
        ],
        layer3_calculation=ReceiptCalculation(
            formula="billing = max(weekly_peak x uplift, ratchet_floor); ratchet_floor = pct x max(prior 11-month billed peaks), 0 if that max <= exception threshold",
            steps=[CalcStep(description="estimated 15-minute peak (proxy)", expression=f"{_f(demand.weekly_peak_hourly_kw, 3)} x {_f(demand.uplift_factor, 2)}", value=demand.estimated_15min_peak_kw, unit="kW"),
                   CalcStep(description="ratchet floor", expression=ratchet_text, value=r.ratchet_floor_kw, unit="kW"),
                   CalcStep(description="billing demand", expression=f"max({_f(demand.estimated_15min_peak_kw, 3)}, {_f(r.ratchet_floor_kw, 3)})", value=demand.estimated_billing_demand_kw, unit="kW")]),
        layer4_provenance=ReceiptProvenance(provenance="derived", limitations=[*COMMON_LIMITATIONS, *TARIFF_LIMITATIONS],
                                            warnings=warns, assumption_flags=flags)))

    # --- energy cost
    out.append(Receipt(
        receipt_id=rid("energy_cost"), metric="energy_cost", mode=m,
        layer1_result=ReceiptResult(value=energy.energy_cost_usd, unit="USD", statement=f"Estimated weekly energy cost USD {_f(energy.energy_cost_usd, 2)} at the placeholder flat rate (energy only)."),
        layer2_inputs=[ReceiptInput(name="grid_import_kwh", value=energy.grid_import_kwh, unit="kWh", provenance="modelled", source="engine"),
                       ReceiptInput(name="energy_rate_usd_per_kwh", value=energy.rate_usd_per_kwh, unit="USD/kWh", provenance="assumed", source="facility_config.tariff (PLACEHOLDER)")],
        layer3_calculation=ReceiptCalculation(formula="energy_cost = grid_import_kwh x energy_rate",
                                              steps=[CalcStep(description="energy cost", expression=f"{_f(energy.grid_import_kwh, 3)} kWh x {energy.rate_usd_per_kwh} USD/kWh", value=energy.energy_cost_usd, unit="USD")]),
        layer4_provenance=ReceiptProvenance(provenance="derived", limitations=[*TARIFF_LIMITATIONS, energy.excluded], warnings=warns, assumption_flags=flags)))

    # --- demand charge
    out.append(Receipt(
        receipt_id=rid("demand_charge"), metric="demand_charge", mode=m,
        layer1_result=ReceiptResult(value=demand.estimated_demand_charge_usd, unit="USD", statement=f"Estimated demand charge USD {_f(demand.estimated_demand_charge_usd, 2)} (one month, illustrative proxy)."),
        layer2_inputs=[ReceiptInput(name="estimated_billing_demand_kw", value=demand.estimated_billing_demand_kw, unit="kW", provenance="derived", source="tariff.estimate_demand"),
                       ReceiptInput(name="demand_charge_usd_per_kw", value=demand.demand_charge_rate_usd_per_kw, unit="USD/kW", provenance="assumed", source="facility_config.tariff (PLACEHOLDER)")],
        layer3_calculation=ReceiptCalculation(formula="demand_charge = billing_demand_kw x demand_charge_rate",
                                              steps=[CalcStep(description="demand charge", expression=f"{_f(demand.estimated_billing_demand_kw, 3)} kW x {demand.demand_charge_rate_usd_per_kw} USD/kW", value=demand.estimated_demand_charge_usd, unit="USD")]),
        layer4_provenance=ReceiptProvenance(provenance="derived", limitations=[*TARIFF_LIMITATIONS, "Fixed charges (USD/month) are excluded."], warnings=warns, assumption_flags=flags)))

    # --- battery SoC
    out.append(Receipt(
        receipt_id=rid("battery_soc"), metric="battery_soc", mode=m,
        layer1_result=ReceiptResult(value=t.soc_end_kwh, unit="kWh", statement=f"Battery SoC ends at {_f(t.soc_end_kwh, 2)} kWh (min {_f(t.soc_min_kwh, 2)} kWh = {_f(t.soc_min_pct, 1)}%)."),
        layer2_inputs=[
            ReceiptInput(name="initial_soc_kwh", value=t.soc_start_kwh, unit="kWh", provenance=soc_prov, source=res.initial_soc.source),
            ReceiptInput(name="capacity_kwh", value=b.capacity_kwh, unit="kWh", provenance="assumed", source="facility_config.battery (datasheet values assumed)"),
            ReceiptInput(name="reserve_floor_kwh", value=b.reserve_floor_kwh, unit="kWh", provenance="assumed", source="facility_config.battery.reserve_floor_pct"),
            ReceiptInput(name="charge_efficiency", value=b.charge_efficiency, provenance="assumed", source="facility_config.battery"),
            ReceiptInput(name="discharge_efficiency", value=b.discharge_efficiency, provenance="assumed", source="facility_config.battery"),
            ReceiptInput(name="battery_charge_kwh_terminal", value=t.battery_charge_kwh, unit="kWh", provenance="modelled", source="engine"),
            ReceiptInput(name="battery_discharge_kwh_terminal", value=t.battery_discharge_kwh, unit="kWh", provenance="modelled", source="engine")],
        layer3_calculation=ReceiptCalculation(
            formula="soc_end = soc_start + sum(charge x eta_c x dt) - sum(discharge / eta_d x dt)",
            steps=[CalcStep(description="starting SoC", expression="soc_start", value=t.soc_start_kwh, unit="kWh"),
                   CalcStep(description="energy stored", expression="sum(charge x eta_c x dt)", value=t.battery_energy_stored_kwh, unit="kWh"),
                   CalcStep(description="energy withdrawn", expression="sum(discharge / eta_d x dt)", value=t.battery_energy_withdrawn_kwh, unit="kWh"),
                   CalcStep(description="ending SoC (chained interval by interval)", expression=f"{_f(t.soc_start_kwh)} + {_f(t.battery_energy_stored_kwh)} - {_f(t.battery_energy_withdrawn_kwh)}", value=t.soc_end_kwh, unit="kWh"),
                   CalcStep(description="closure residual (should be ~0)", expression="soc_end - (soc_start + stored - withdrawn)", value=t.soc_closure_residual_kwh, unit="kWh")]),
        layer4_provenance=ReceiptProvenance(
            provenance="modelled",
            limitations=[*COMMON_LIMITATIONS,
                         "Battery parameters are datasheet values assumed by Joseph; battery islanding capability is UNVERIFIED." ,
                         *(["Initial SoC is REFERENCE-DERIVED from the golden file's first row, not a measured value."] if soc_prov == "reference_derived" else [])],
            warnings=warns, assumption_flags=flags)))

    # --- blackout shortfall
    has_bo = t.blackout_hours > 0
    stmt = (f"Blackout ({_f(t.blackout_hours, 1)} h): {_f(t.unserved_load_kwh, 1)} kWh critical demand unserved, {_f(t.shed_load_kwh, 1)} kWh non-critical shed."
            if has_bo else "No blackout in this scenario: shortfall is zero by construction.")
    out.append(Receipt(
        receipt_id=rid("blackout_shortfall"), metric="blackout_shortfall", mode=m,
        layer1_result=ReceiptResult(value=t.unserved_load_kwh, unit="kWh", statement=stmt),
        layer2_inputs=[ReceiptInput(name="blackout_hours", value=t.blackout_hours, unit="h", provenance="assumed", source="facility_config.scenarios (hypothetical blackout)"),
                       ReceiptInput(name="critical_demand_kwh_in_blackout", value=t.blackout_critical_demand_kwh, unit="kWh", provenance="modelled", source="engine (critical shares from config)"),
                       ReceiptInput(name="battery_discharge_kwh_in_blackout", value=t.blackout_battery_discharge_kwh, unit="kWh", provenance="modelled", source="engine"),
                       ReceiptInput(name="solar_curtailed_kwh_in_blackout", value=t.blackout_solar_curtailed_kwh, unit="kWh", provenance="modelled", source=f"engine; solar can_run_islanded={cfg.solar.can_run_islanded} (config)"),
                       ReceiptInput(name="battery_can_island", value=b.can_island, provenance="unverified", source="config/assumptions.json (not in Joseph's config)")],
        layer3_calculation=ReceiptCalculation(
            formula="unserved = critical demand - solar_used - battery_discharge; shed = gross demand - critical demand (blackout intervals)",
            steps=[CalcStep(description="critical demand in blackout", expression="sum(critical x dt)", value=t.blackout_critical_demand_kwh, unit="kWh"),
                   CalcStep(description="supplied by battery", expression="sum(discharge x dt)", value=t.blackout_battery_discharge_kwh, unit="kWh"),
                   CalcStep(description="unserved critical demand", expression=f"{_f(t.blackout_critical_demand_kwh)} - {_f(t.blackout_battery_discharge_kwh)} - solar_used", value=t.unserved_load_kwh, unit="kWh"),
                   CalcStep(description="shed non-critical demand (not counted as unserved)", expression="sum(gross - critical)", value=t.shed_load_kwh, unit="kWh")]),
        layer4_provenance=ReceiptProvenance(
            provenance="modelled",
            limitations=[*COMMON_LIMITATIONS, "Blackout is hypothetical. Battery backup rests on the reference-compatibility ASSUMPTION unless battery_can_island is verified; results are NOT confirmed real-world backup capability."],
            warnings=warns, assumption_flags=flags)))
    return out
