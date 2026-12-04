"""Pydantic v2 schemas for GridShift Phase 1.

Units are encoded in field names (``_kw``, ``_kwh``, ``_pct``, ``_hours``, ``_usd``).
Config models mirror Joseph's v2.0 ``facility_config.json`` (extra keys ignored, raw dict kept
by the loader). Supplemental assumptions live in ``config/assumptions.json`` and carry provenance.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

ENGINE_VERSION = "0.2.0-phase1-checkpoint2"

Provenance = Literal[
    "metered", "billed", "modelled", "assumed", "derived",
    "reference_derived", "user_supplied", "unverified",
]
IslandingState = Literal["true", "false", "unknown"]
OperatingMode = Literal["unmanaged", "rule_based"]


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


# --------------------------------------------------------------------------- configuration
class FacilityInfo(_Cfg):
    name: str
    timezone: str
    currency: str = "USD"
    connection_capacity_kw: float = Field(gt=0)


class DeviceConfig(_Cfg):
    id: str
    name: str
    rated_kw: float = Field(gt=0)
    critical_share_in_blackout: float = Field(ge=0, le=1)


class BatteryConfig(_Cfg):
    capacity_kwh: float = Field(gt=0)
    power_kw: float = Field(gt=0)
    charge_efficiency: float = Field(gt=0, le=1)
    discharge_efficiency: float = Field(gt=0, le=1)
    reserve_floor_pct: float = Field(ge=0, lt=100)
    soc_on_2018_01_01_pct: Optional[float] = Field(default=None, ge=0, le=100)
    round_trip_efficiency: Optional[float] = None
    provenance: str = ""
    # Supplemental (NOT in Joseph's file): hardware capability, independent of dispatch policy.
    can_island: IslandingState = "unknown"

    @property
    def reserve_floor_kwh(self) -> float:
        return self.capacity_kwh * self.reserve_floor_pct / 100.0


class SolarConfig(_Cfg):
    dc_capacity_kw: float = Field(gt=0)
    can_run_islanded: bool


class TariffConfig(_Cfg):
    ratchet_pct: float = Field(ge=0, le=100)
    ratchet_lookback_months: int = Field(gt=0)
    peak_uplift_factor_hourly_to_15min: float = Field(ge=1.0)
    energy_rate_usd_per_kwh: float = Field(ge=0)
    demand_charge_usd_per_kw: float = Field(ge=0)
    fixed_charges_usd_per_month: float = Field(ge=0)
    power_factor_assumed: Optional[float] = None
    notes: str = ""
    # Supplemental (user-approved, not in Joseph's file)
    ratchet_exception_threshold_kw: float = Field(default=20.0, ge=0)


class DispatchRuleConfig(_Cfg):
    peak_shave_threshold_kw: float = Field(gt=0)
    grid_charging_hours_local: str

    def _window(self) -> tuple[float, float]:
        try:
            a, b = self.grid_charging_hours_local.split("-")
            f = lambda s: int(s.split(":")[0]) + int(s.split(":")[1]) / 60  # noqa: E731
            return f(a), f(b)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"unparseable grid_charging_hours_local: {self.grid_charging_hours_local!r}") from exc

    @model_validator(mode="after")
    def _check_window(self):
        self._window()
        return self

    @property
    def grid_charge_start_hour(self) -> float:
        return self._window()[0]

    @property
    def grid_charge_end_hour(self) -> float:
        return self._window()[1]


class BlackoutWindow(_Cfg):
    start_local: str
    end_local: str
    hours: float
    load_policy: str = ""


class ScenarioConfig(_Cfg):
    id: str
    name: str
    week_start_local: str
    week_end_local: str
    blackout: Optional[BlackoutWindow] = None


class ReferenceCompat(_Cfg):
    """Reference-compatibility assumption: reproduces Joseph's blackout battery discharge.

    ASSUMED, not verified hardware capability.
    """
    battery_blackout_discharge: bool = False
    provenance: Provenance = "assumed"


class Assumptions(_Cfg):
    battery_can_island: IslandingState = "unknown"
    reference_compat: ReferenceCompat = ReferenceCompat()
    ratchet_exception_threshold_kw: float = 20.0
    nominal_interval_hours: float = Field(default=1.0, gt=0)
    stuck_meter_min_run_intervals: int = Field(default=4, ge=2)


class FacilityConfig(_Cfg):
    dataset_version: str
    facility: FacilityInfo
    devices: list[DeviceConfig]
    battery: BatteryConfig
    solar: SolarConfig
    tariff: TariffConfig
    battery_dispatch_rule: DispatchRuleConfig
    scenarios: list[ScenarioConfig]
    assumptions: Assumptions = Assumptions()


class InitialSoC(BaseModel):
    """Initial state of charge with mandatory provenance (never silently assumed)."""
    model_config = ConfigDict(frozen=True)
    soc_kwh: float = Field(ge=0)
    provenance: Provenance
    source: str = ""


# --------------------------------------------------------------------------- validation
class CheckStatus(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    BLOCK = "BLOCK"


_RANK = {CheckStatus.PASS: 0, CheckStatus.WARN: 1, CheckStatus.BLOCK: 2}


class CheckResult(BaseModel):
    check_id: str
    status: CheckStatus
    message: str
    details: dict = Field(default_factory=dict)


class ValidationReport(BaseModel):
    subject: str
    checks: list[CheckResult]

    @property
    def status(self) -> CheckStatus:
        return max((c.status for c in self.checks), key=_RANK.__getitem__, default=CheckStatus.PASS)

    @property
    def warnings(self) -> list[CheckResult]:
        return [c for c in self.checks if c.status is CheckStatus.WARN]

    @property
    def blocks(self) -> list[CheckResult]:
        return [c for c in self.checks if c.status is CheckStatus.BLOCK]

    def get(self, check_id: str) -> CheckResult:
        return next(c for c in self.checks if c.check_id == check_id)


# --------------------------------------------------------------------------- engine I/O
class OperatingPolicy(BaseModel):
    """Dispatch strategy. Separate from physical capability (see BatteryConfig.can_island)."""
    model_config = ConfigDict(frozen=True)
    mode: OperatingMode
    peak_shave_threshold_kw: Optional[float] = None
    grid_charge_start_hour: float = 0.0
    grid_charge_end_hour: float = 6.0
    # Reference-compatibility assumption (assumed, not verified): see ReferenceCompat.
    reference_compat_battery_blackout_discharge: bool = False


class HourInput(BaseModel):
    """One interval. Power values are interval-average kW; energy = kW x interval_hours."""
    model_config = ConfigDict(frozen=True)
    interval_hours: float = Field(gt=0)
    gross_demand_kw: float = Field(ge=0)
    critical_load_kw: float = Field(ge=0)
    solar_available_kw: float = Field(ge=0)
    soc_start_kwh: float = Field(ge=0)
    # None = unconstrained import; 0 = grid outage/blackout (islanded). Other values: not implemented.
    grid_import_limit_kw: Optional[float] = Field(default=None, ge=0)
    local_hour_midpoint: float = Field(default=12.0, ge=0, lt=24)
    pre_outage_reserve: bool = False  # reference-policy override flag (Joseph's pre-blackout charging)

    @model_validator(mode="after")
    def _critical_le_gross(self):
        if self.critical_load_kw > self.gross_demand_kw + 1e-9:
            raise ValueError("critical_load_kw cannot exceed gross_demand_kw")
        return self


class ReferenceOverrideReport(BaseModel):
    """Reported whenever the pre-blackout reference override is active for an interval."""
    override_active: bool
    changed_dispatch: bool
    overrode_peak_shaving: bool
    ordinary_grid_import_kw: float
    override_grid_import_kw: float
    grid_import_delta_kw: float
    increases_grid_import: bool
    import_above_peak_shave_threshold_kw: float
    note: str = ("Reference-policy override reproducing Joseph's generator; "
                 "not an independently validated optimal operating policy.")


class HourResult(BaseModel):
    mode: OperatingMode
    critical_load_kw: float = 0.0
    interval_hours: float
    blackout: bool
    gross_demand_kw: float
    served_load_kw: float
    shed_load_kw: float
    unserved_load_kw: float
    solar_available_kw: float
    solar_used_kw: float
    solar_curtailed_kw: float
    battery_charge_kw: float
    battery_discharge_kw: float
    soc_start_kwh: float
    soc_end_kwh: float
    grid_import_kw: float
    export_kw: float
    grid_import_kwh: float
    export_kwh: float
    over_capacity_kw: float
    dispatch_reason: str
    battery_islanding_basis: Literal["not_applicable", "configured", "reference_compat_assumed", "unavailable"] = "not_applicable"
    reference_override: Optional[ReferenceOverrideReport] = None
    flags: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- weekly (chained) results
class IntervalRecord(BaseModel):
    source_row: int
    interval_end_utc: str
    interval_end_local: str
    result: HourResult


class ModeTotals(BaseModel):
    """Aggregates computed by the engine from its own interval results (receipts only read these)."""
    n_intervals: int
    total_hours: float
    gross_demand_kwh: float
    served_load_kwh: float
    shed_load_kwh: float
    unserved_load_kwh: float
    solar_available_kwh: float
    solar_used_kwh: float
    solar_curtailed_kwh: float
    battery_charge_kwh: float            # terminal side
    battery_discharge_kwh: float         # terminal side
    battery_energy_stored_kwh: float     # sum(charge * eta_c * dt)
    battery_energy_withdrawn_kwh: float  # sum(discharge / eta_d * dt)
    soc_start_kwh: float
    soc_end_kwh: float
    soc_min_kwh: float
    soc_min_pct: float
    soc_closure_residual_kwh: float      # soc_end - (soc_start + stored - withdrawn)
    grid_import_kwh: float
    export_kwh: float
    peak_hourly_import_kw: float
    peak_interval_end_local: str
    over_capacity_hours: int
    max_over_capacity_kw: float
    blackout_hours: float
    blackout_critical_demand_kwh: float
    blackout_battery_discharge_kwh: float
    blackout_solar_curtailed_kwh: float
    reference_compat_intervals: int
    reference_override_intervals: int
    reference_override_changed_intervals: int
    reference_override_max_import_delta_kw: float
    reference_override_max_import_above_threshold_kw: float
    energy_balance_max_abs_residual_kw: float


class ModeResult(BaseModel):
    mode: OperatingMode
    scenario_id: str
    initial_soc: InitialSoC
    intervals: list[IntervalRecord]
    totals: ModeTotals
    warnings: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- four-layer receipts
class ReceiptResult(BaseModel):
    """Layer 1: the result."""
    value: float
    unit: str
    statement: str


class ReceiptInput(BaseModel):
    name: str
    value: float | str | bool
    unit: str = ""
    provenance: Provenance
    source: str = ""


class CalcStep(BaseModel):
    description: str
    expression: str
    value: Optional[float] = None
    unit: str = ""


class ReceiptCalculation(BaseModel):
    """Layer 3: formula and the steps, using only values taken from engine/tariff outputs."""
    formula: str
    steps: list[CalcStep]


class ReceiptProvenance(BaseModel):
    """Layer 4: provenance, limitations, warnings and assumption flags."""
    provenance: Provenance
    limitations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    assumption_flags: list[str] = Field(default_factory=list)


class Receipt(BaseModel):
    receipt_id: str
    metric: str
    mode: OperatingMode
    layer1_result: ReceiptResult
    layer2_inputs: list[ReceiptInput]
    layer3_calculation: ReceiptCalculation
    layer4_provenance: ReceiptProvenance


# --------------------------------------------------------------------------- SimulationRun
class RunMetadata(BaseModel):
    run_id: str
    created_utc: datetime
    engine_version: str = ENGINE_VERSION
    scenario_id: str
    scenario_name: str = ""
    modes: list[OperatingMode] = Field(default_factory=list)


class RunInputs(BaseModel):
    facility_config: FacilityConfig
    scenario: ScenarioConfig
    dataset_reference: dict[str, str] = Field(default_factory=dict)  # file -> sha256
    initial_soc: InitialSoC
    n_intervals: int = 0
    first_interval_end_utc: Optional[str] = None
    last_interval_end_utc: Optional[str] = None


class RunValidation(BaseModel):
    status: CheckStatus
    checks: list[CheckResult]
    warnings: list[str] = Field(default_factory=list)


class RunResults(BaseModel):
    unmanaged: Optional[ModeResult] = None
    rule_based: Optional[ModeResult] = None
    optimized: Optional[ModeResult] = None   # Phase 1: never populated


class DemandSummary(BaseModel):
    """Illustrative proxy fields, per mode (see tariff.py)."""
    weekly_peak_hourly_kw: float
    estimated_15min_peak_kw: float
    ratchet_floor_kw: float
    estimated_billing_demand_kw: float
    estimated_demand_charge_usd: float
    ratchet_binding: bool
    energy_cost_usd: float


class RunComparison(BaseModel):
    """rule_based minus unmanaged. Negative grid/peak/cost deltas mean rule_based is lower."""
    delta_grid_import_kwh: Optional[float] = None
    delta_export_kwh: Optional[float] = None
    delta_peak_hourly_import_kw: Optional[float] = None
    delta_estimated_billing_demand_kw: Optional[float] = None
    delta_energy_cost_usd: Optional[float] = None
    delta_estimated_demand_charge_usd: Optional[float] = None
    delta_shed_load_kwh: Optional[float] = None
    delta_unserved_load_kwh: Optional[float] = None
    delta_solar_curtailed_kwh: Optional[float] = None
    delta_min_soc_pct: Optional[float] = None
    delta_battery_discharge_kwh: Optional[float] = None
    demand_summary: dict[str, DemandSummary] = Field(default_factory=dict)
    note: str = ("Differences between two modelled operating modes under identical modelled inputs; "
                 "illustrative tariff proxy, not a bill.")


class RunIntegrity(BaseModel):
    input_sha256: dict[str, str] = Field(default_factory=dict)
    output_sha256: Optional[str] = None
    output_hash_basis: str = "sha256 of canonical JSON (sorted keys, compact) of `results`, `comparison`, `receipts`"


class SimulationRun(BaseModel):
    metadata: RunMetadata
    inputs: RunInputs
    validation: RunValidation
    results: RunResults
    comparison: RunComparison = RunComparison()
    receipts: list[Receipt] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    integrity: RunIntegrity = RunIntegrity()
