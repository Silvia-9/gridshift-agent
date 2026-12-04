"""Tariff calculations, separate from physical dispatch.

ILLUSTRATIVE PROXY ONLY. Energy rate, demand charge and fixed charges are placeholders from Joseph's config.
The 1.10 hourly->15-minute uplift is an illustrative proxy (true 15-minute metering is not available), the weekly
peak stands in for a billing-month peak, and part of the bill history is proxied. This is NOT a utility bill.
"""
from __future__ import annotations

from pydantic import BaseModel

from .schemas import TariffConfig


class RatchetResult(BaseModel):
    billing_month: str
    window_months: list[str]
    window_peaks_kw: dict[str, float]
    prior_window_peak_kw: float
    ratchet_pct: float
    exception_threshold_kw: float
    exception_applied: bool
    ratchet_floor_kw: float


class DemandEstimate(BaseModel):
    """Separate fields as approved. Labelled illustrative; not a complete monthly bill reconstruction."""
    weekly_peak_hourly_kw: float
    uplift_factor: float
    estimated_15min_peak_kw: float
    ratchet: RatchetResult
    estimated_billing_demand_kw: float
    ratchet_binding: bool
    demand_charge_rate_usd_per_kw: float
    estimated_demand_charge_usd: float
    label: str = ("ILLUSTRATIVE PROXY: weekly peak x 1.10 uplift; placeholder rates; historical bills partly proxied; "
                  "not a complete monthly utility bill reconstruction.")


def prior_months(billing_month: str, lookback: int) -> list[str]:
    """The ``lookback`` calendar months immediately BEFORE ``billing_month`` (YYYY-MM), oldest first.
    The current month is excluded."""
    y, m = int(billing_month[:4]), int(billing_month[5:7])
    idx = y * 12 + (m - 1)
    out = []
    for k in range(lookback, 0, -1):
        j = idx - k
        out.append(f"{j // 12:04d}-{j % 12 + 1:02d}")
    return out


def ratchet_floor(billing_month: str, billed_peaks_kw: dict[str, float], tariff: TariffConfig) -> RatchetResult:
    """floor = ratchet_pct% x max(billed peaks in the prior ``ratchet_lookback_months`` months).

    Exception: if that prior-window peak is <= ``ratchet_exception_threshold_kw`` the ratchet is NOT applied (floor = 0).
    Months absent from ``billed_peaks_kw`` are simply not part of the max (reported via window_peaks_kw).
    """
    window = prior_months(billing_month, tariff.ratchet_lookback_months)
    peaks = {m: billed_peaks_kw[m] for m in window if m in billed_peaks_kw}
    prior = max(peaks.values()) if peaks else 0.0
    exception = prior <= tariff.ratchet_exception_threshold_kw
    floor = 0.0 if exception else prior * tariff.ratchet_pct / 100.0
    return RatchetResult(billing_month=billing_month, window_months=window, window_peaks_kw=peaks,
                         prior_window_peak_kw=prior, ratchet_pct=tariff.ratchet_pct,
                         exception_threshold_kw=tariff.ratchet_exception_threshold_kw,
                         exception_applied=exception, ratchet_floor_kw=floor)


def estimate_demand(weekly_peak_hourly_kw: float, billing_month: str, billed_peaks_kw: dict[str, float],
                    tariff: TariffConfig) -> DemandEstimate:
    peak15 = weekly_peak_hourly_kw * tariff.peak_uplift_factor_hourly_to_15min
    r = ratchet_floor(billing_month, billed_peaks_kw, tariff)
    billing = max(peak15, r.ratchet_floor_kw)
    return DemandEstimate(weekly_peak_hourly_kw=weekly_peak_hourly_kw, uplift_factor=tariff.peak_uplift_factor_hourly_to_15min,
                          estimated_15min_peak_kw=peak15, ratchet=r, estimated_billing_demand_kw=billing,
                          ratchet_binding=r.ratchet_floor_kw > peak15,
                          demand_charge_rate_usd_per_kw=tariff.demand_charge_usd_per_kw,
                          estimated_demand_charge_usd=billing * tariff.demand_charge_usd_per_kw)


class EnergyCost(BaseModel):
    """Energy-only cost of grid imports at the (placeholder) flat rate. Excludes demand and fixed charges."""
    grid_import_kwh: float
    rate_usd_per_kwh: float
    energy_cost_usd: float
    excluded: str = "demand charge, fixed charges (USD/month) and 4CP transmission charges are not included"
    label: str = "ILLUSTRATIVE: placeholder flat energy rate; not a utility bill."


def energy_cost(grid_import_kwh: float, tariff: TariffConfig) -> EnergyCost:
    return EnergyCost(grid_import_kwh=grid_import_kwh, rate_usd_per_kwh=tariff.energy_rate_usd_per_kwh,
                      energy_cost_usd=grid_import_kwh * tariff.energy_rate_usd_per_kwh)


def hourly_energy_cost_usd(grid_import_kw: float, interval_hours: float, tariff: TariffConfig) -> float:
    """Per-interval energy cost (supports configurable flat rate; hourly schedules can replace this later)."""
    return grid_import_kw * interval_hours * tariff.energy_rate_usd_per_kwh
