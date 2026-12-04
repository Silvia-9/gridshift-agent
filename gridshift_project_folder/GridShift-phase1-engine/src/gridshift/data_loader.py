"""Dataset loading and normalization. No physics here.

Raw files are never modified. Loaders return a *separate* normalized DataFrame that keeps every raw
row in file order (``source_row`` = 0-based data-row index in the CSV) and adds parsed columns.
Nothing is interpolated, de-duplicated, sorted, or repaired; problems are reported by ``validation``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from .schemas import Assumptions, FacilityConfig, ReferenceCompat

_TS_FORMAT = "%Y-%m-%dT%H:%MZ"


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class LoadedConfig:
    def __init__(self, config: FacilityConfig, raw: dict, raw_assumptions: dict, hashes: dict[str, str]):
        self.config = config
        self.raw = raw
        self.raw_assumptions = raw_assumptions
        self.hashes = hashes


def load_config(config_path: str | Path, assumptions_path: str | Path | None = None) -> LoadedConfig:
    """Load Joseph's facility_config.json and overlay the supplemental assumptions file (if any).

    Joseph's file has no battery islanding flag, so ``battery.can_island`` comes only from the
    assumptions overlay and defaults to ``"unknown"``.
    """
    config_path = Path(config_path)
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    hashes = {config_path.name: sha256_file(config_path)}

    raw_assump: dict = {}
    if assumptions_path is not None and Path(assumptions_path).exists():
        raw_assump = json.loads(Path(assumptions_path).read_text(encoding="utf-8"))
        hashes[Path(assumptions_path).name] = sha256_file(assumptions_path)

    def val(key: str, default):
        v = raw_assump.get(key, {})
        return v.get("value", default) if isinstance(v, dict) else default

    compat_raw = raw_assump.get("reference_compat", {})
    assumptions = Assumptions(
        battery_can_island=val("battery_can_island", "unknown"),
        reference_compat=ReferenceCompat(
            battery_blackout_discharge=bool(compat_raw.get("battery_blackout_discharge", False)),
            provenance=compat_raw.get("provenance", "assumed"),
        ),
        ratchet_exception_threshold_kw=float(val("ratchet_exception_threshold_kw", 20.0)),
        nominal_interval_hours=float(val("nominal_interval_hours", 1.0)),
        stuck_meter_min_run_intervals=int(val("stuck_meter_min_run_intervals", 4)),
    )
    merged = dict(raw)
    merged["battery"] = {**raw["battery"], "can_island": assumptions.battery_can_island}
    merged["tariff"] = {**raw["tariff"], "ratchet_exception_threshold_kw": assumptions.ratchet_exception_threshold_kw}
    merged["assumptions"] = assumptions.model_dump()
    return LoadedConfig(FacilityConfig.model_validate(merged), raw, raw_assump, hashes)


def parse_utc(series: pd.Series) -> pd.Series:
    """Parse ``YYYY-MM-DDTHH:MMZ`` to tz-aware UTC; unparseable values become NaT (never repaired)."""
    return pd.to_datetime(series, format=_TS_FORMAT, utc=True, errors="coerce")


def derive_interval_hours(ts_utc: pd.Series, nominal_hours: float) -> pd.DataFrame:
    """Derive each interval's duration from consecutive interval-END UTC timestamps.

    * First row has no predecessor: the declared nominal duration is used (source ``nominal_declared``).
    * Later rows: ``derived`` hours = difference to the previous row. Non-positive, or different from
      nominal, differences are *kept as derived* so validation can flag gaps/duplicates/disorder.
    """
    dt = ts_utc.diff().dt.total_seconds() / 3600.0
    source = pd.Series("derived", index=ts_utc.index)
    if len(ts_utc):
        dt.iloc[0] = nominal_hours
        source.iloc[0] = "nominal_declared"
    return pd.DataFrame({"interval_hours": dt, "interval_hours_source": source})


def _read(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.insert(0, "source_row", range(len(df)))
    return df


def load_scenario_inputs(path: str | Path, tz: str, nominal_hours: float = 1.0) -> pd.DataFrame:
    """Normalized scenario inputs: adds ``ts_utc``, ``interval_hours`` (per scenario), local midpoint hour."""
    df = _read(path)
    df["ts_utc"] = parse_utc(df["interval_end_utc"])
    parts = []
    for _, g in df.groupby("scenario", sort=False):
        parts.append(derive_interval_hours(g["ts_utc"], nominal_hours))
    d = pd.concat(parts).loc[df.index]
    df = pd.concat([df, d], axis=1)
    mid = (df["ts_utc"] - pd.to_timedelta(df["interval_hours"].where(df["interval_hours"] > 0, nominal_hours), unit="h") / 2).dt.tz_convert(tz)
    df["local_hour_midpoint"] = mid.dt.hour + mid.dt.minute / 60.0
    df["local_date"] = mid.dt.strftime("%Y-%m-%d")
    return df


def load_golden_outputs(path: str | Path, tz: str, nominal_hours: float = 1.0) -> pd.DataFrame:
    df = _read(path)
    df["ts_utc"] = parse_utc(df["interval_end_utc"])
    return df


def load_meter_feed_raw(path: str | Path, nominal_hours: float = 1.0) -> pd.DataFrame:
    """Raw meter feed exactly as in the file (row order, duplicates, gaps, stuck values preserved)."""
    df = _read(path)
    df["ts_utc"] = parse_utc(df["interval_end_utc"])
    df = pd.concat([df, derive_interval_hours(df["ts_utc"], nominal_hours)], axis=1)
    return df


def load_bill_history(path: str | Path) -> pd.DataFrame:
    return _read(path)
