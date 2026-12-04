"""GridShift MVP dataset v2.0: rebuilt on real public data.

Usage: python3 build_gridshift_data_v2.py <raw_dir> <out_dir>

raw_dir must hold:
  *15_minute_timeseries_data.csv   NREL ComStock (AMY2018, Texas), timestamps EST (UTC-5), interval ending
  *LCD_USW00003927_2018.csv        NOAA Local Climatological Data, DFW Airport, Local Standard Time (CST, UTC-6)
  *pvwatts_hourly.csv              NREL PVWatts, 300 kW DC, hour-beginning, Local Standard Time (CST)
"""
import glob
import json
import os
import sys
from datetime import date
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

RAW, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
TZ = ZoneInfo("America/Chicago")


def find(pattern):
    hits = glob.glob(os.path.join(RAW, pattern))
    if len(hits) != 1:
        raise SystemExit(f"Expected one file matching {pattern}, found {hits}")
    return hits[0]


# ----------------------------------------------------------------------------- master hourly index
# 8760 hours of 2018 in Central Standard Time, keyed by interval END in UTC.
idx = pd.date_range("2018-01-01 07:00", "2019-01-01 06:00", freq="h", tz="UTC")
assert len(idx) == 8760

# ----------------------------------------------------------------------------- ComStock (EST = UTC-5, interval ending, 15 min)
cs = pd.read_csv(find("*15_minute_timeseries_data.csv"))
ts_col = cs.columns[0]
assert "EST" in ts_col, ts_col
cs["utc"] = pd.to_datetime(cs[ts_col].str[:19]) + pd.Timedelta(hours=5)
cs["utc"] = cs["utc"].dt.tz_localize("UTC")
pre = "baseline.out.electricity."
suf = ".energy_consumption.kwh"
eu = lambda name: pre + name + suf
hvac_cols = [eu(x) for x in ["cooling", "fans", "pumps", "heat_rejection", "heat_recovery", "heating"]]
light_cols = [eu(x) for x in ["interior_lighting", "exterior_lighting"]]
other_cols = [eu(x) for x in ["interior_equipment", "water_systems", "refrigeration"]]
cs = cs.set_index("utc")
cs_h = pd.DataFrame({
    "cs_hvac": cs[hvac_cols].sum(axis=1),
    "cs_lighting": cs[light_cols].sum(axis=1),
    "cs_other": cs[other_cols].sum(axis=1),
    "cs_total": cs[eu("total")],
}).resample("h", label="right", closed="right").sum(min_count=4)
cs_h = cs_h.reindex(idx)
cs_gaps = int(cs_h.isna().any(axis=1).sum())
cs_h = cs_h.ffill().bfill()

# ----------------------------------------------------------------------------- NOAA LCD (FM-15, Local Standard Time = UTC-6)
lcd = pd.read_csv(find("*LCD_USW00003927_2018.csv"), low_memory=False,
                  usecols=["STATION", "DATE", "REPORT_TYPE", "HourlyDryBulbTemperature"])
lcd = lcd[lcd.REPORT_TYPE.str.strip() == "FM-15"].copy()
lcd["temp"] = pd.to_numeric(lcd.HourlyDryBulbTemperature.astype(str).str.replace("s", "").str.strip(), errors="coerce")
lcd["utc"] = (pd.to_datetime(lcd.DATE).dt.ceil("h") + pd.Timedelta(hours=6)).dt.tz_localize("UTC")
temp = lcd.groupby("utc").temp.mean().reindex(idx)
temp_filled_flag = temp.isna()
temp = temp.interpolate(limit_direction="both")

# ----------------------------------------------------------------------------- PVWatts (hour-beginning, CST)
with open(find("*pvwatts_hourly.csv"), encoding="utf-8-sig") as f:
    lines = f.read().splitlines()
hdr = next(i for i, ln in enumerate(lines) if ln.startswith('"Month"'))
meta = {ln.split(",")[0].strip('"'): ln.split(",", 1)[1].strip().strip('"') for ln in lines[:hdr] if "," in ln and ln.split(",")[0].strip('"')}
pv = pd.read_csv(find("*pvwatts_hourly.csv"), skiprows=hdr, encoding="utf-8-sig")
pv = pv[pd.to_numeric(pv.Month, errors="coerce").notna()].astype(float)
assert len(pv) == 8760
start_cst = pd.to_datetime(dict(year=2018, month=pv.Month.astype(int), day=pv.Day.astype(int), hour=pv.Hour.astype(int)))
pv["utc"] = (start_cst + pd.Timedelta(hours=1 + 6)).dt.tz_localize("UTC")
solar = (pv.set_index("utc")["AC System Output (W)"] / 1000).reindex(idx)
assert solar.notna().all()

# ----------------------------------------------------------------------------- config
HOLIDAYS = {date(2018, 1, 1), date(2018, 5, 28), date(2018, 7, 4), date(2018, 9, 3), date(2018, 11, 22), date(2018, 12, 25)}
CONFIG = {
    "dataset_version": "2.0",
    "generated_on": "2026-11-15",
    "data_basis": "Real public data (NREL ComStock AMY2018, NOAA LCD 2018, NREL PVWatts) scaled to an assumed facility; production, EV and tariff values are assumptions",
    "facility": {
        "name": "GridShift Demo Facility", "type": "Light industrial site with offices",
        "location": "Dallas-Fort Worth, Texas", "utility": "Oncor (delivery), ERCOT market",
        "timezone": "America/Chicago", "currency": "USD",
        "metering": "Main meter only, hourly, net of solar", "connection_capacity_kw": 600,
        "holidays_2018": sorted(str(d) for d in HOLIDAYS),
    },
    "time_conventions": {
        "output": "Every timestamp marks the END of its hourly interval. interval_end_utc is the key; interval_end_local is America/Chicago with offset (CDT -05:00 in summer, CST -06:00 in winter).",
        "comstock_source": "Labelled EST (UTC-5), 15-min, interval ending. Confirmed by exterior lighting switching on at local sunset in July and December.",
        "noaa_lcd_source": "Local Standard Time (UTC-6) all year; FM-15 observations at about :53, assigned to the hour ending at the next full hour.",
        "pvwatts_source": "Local Standard Time (UTC-6), hour beginning. Confirmed by output centred on solar noon (about 12:34 CST).",
    },
    "sources": [
        {"input": "HVAC, lighting, other load shapes", "source": "NREL ComStock AMY2018, Texas state aggregate, all commercial building types",
         "url": "https://comstock.nlr.gov/", "provenance": "Modelled by NREL (calibrated); scaled to facility ratings",
         "hvac_end_uses": "cooling, fans, pumps, heat rejection, heat recovery, heating", "lighting_end_uses": "interior and exterior lighting",
         "other_end_uses": "interior equipment, water systems, refrigeration"},
        {"input": "Outdoor temperature", "source": "NOAA Local Climatological Data, DFW Airport (USW00003927), 2018, FM-15 hourly",
         "url": "https://www.ncei.noaa.gov/", "provenance": "Measured", "hours_interpolated": int(temp_filled_flag.sum())},
        {"input": "Solar output", "source": "NREL PVWatts, DFW Airport, 300 kW DC, fixed roof mount, tilt 20, azimuth 180, losses 14.08%, DC/AC 1.2",
         "url": "https://pvwatts.nlr.gov/", "provenance": "Modelled (typical meteorological year, not actual 2018 weather)",
         "file_metadata": {k: meta[k] for k in ["Requested Location", "Solar Resource Data Location", "DC System Size (kW)", "Array Tilt (deg)", "Array Azimuth (deg)", "System Losses (%)", "DC to AC Size Ratio"] if k in meta}},
        {"input": "Production machinery, EV charging", "source": "Shift and arrival schedules (assumption)", "provenance": "Estimate"},
    ],
    "devices": [
        {"id": "hvac", "name": "HVAC", "rated_kw": 220, "shape": "ComStock HVAC end uses, scaled so the 2018 maximum hour = rated kW", "flexibility": "Weather-driven", "critical_share_in_blackout": 0.30},
        {"id": "lighting", "name": "Lighting", "rated_kw": 60, "shape": "ComStock lighting, scaled to rated kW", "flexibility": "Fixed schedule", "critical_share_in_blackout": 0.30},
        {"id": "production", "name": "Production machinery", "rated_kw": 250, "shape": "Weekdays 07-19 at 80% (60% 12-13), Saturdays 07-13 at 60%, otherwise 4% standby; holidays standby", "flexibility": "Fixed", "critical_share_in_blackout": 1.00},
        {"id": "ev", "name": "EV chargers", "rated_kw": 86.4, "units": 12, "kw_per_unit": 7.2, "shape": "Weekday workplace charging: 30% 07-08, 60% 08-12, 40% 12-14, 20% 14-17; weekends 5% 09-15", "flexibility": "Shiftable", "critical_share_in_blackout": 0.00},
        {"id": "other", "name": "Other / unmetered", "rated_kw": 25, "shape": "ComStock equipment and water systems, scaled to rated kW", "flexibility": "Fixed", "critical_share_in_blackout": 1.00},
    ],
    "battery": {"capacity_kwh": 500, "power_kw": 250, "charge_efficiency": 0.94, "discharge_efficiency": 0.94,
                "round_trip_efficiency": round(0.94 * 0.94, 4), "reserve_floor_pct": 20, "soc_on_2018_01_01_pct": 80,
                "provenance": "Datasheet values assumed"},
    "solar": {"dc_capacity_kw": 300, "can_run_islanded": False},
    "tariff": {"demand_window": "Highest 15-minute interval in the billing month (Oncor)", "ratchet_pct": 80, "ratchet_lookback_months": 11,
               "peak_uplift_factor_hourly_to_15min": 1.10, "energy_rate_usd_per_kwh": 0.075, "demand_charge_usd_per_kw": 8.50,
               "fixed_charges_usd_per_month": 50.0, "power_factor_assumed": 0.90,
               "notes": "Energy rate, demand charge and fixed charges are PLACEHOLDERS. 4CP transmission charges not modelled."},
    "battery_dispatch_rule": {"peak_shave_threshold_kw": None, "grid_charging_hours_local": "00:00-06:00",
                              "description": "Discharge when net load (load - solar) exceeds the threshold; charge from solar surplus, and from the grid overnight without exceeding the threshold. On the blackout day the battery is held in reserve (no discharge) and charged to full beforehand."},
    "scenarios": [
        {"id": "normal", "name": "Normal peak", "week_start_local": "2018-07-09T00:00", "week_end_local": "2018-07-16T00:00",
         "basis": "Real typical July week (highs up to 37.2 C)", "blackout": None},
        {"id": "heatwave", "name": "Heatwave", "week_start_local": "2018-07-16T00:00", "week_end_local": "2018-07-23T00:00",
         "basis": "Real heatwave week (highs 38.3 to 42.2 C), hottest week of summer 2018", "blackout": None},
        {"id": "grid_restriction", "name": "Grid restriction (blackout)", "week_start_local": "2018-07-16T00:00", "week_end_local": "2018-07-23T00:00",
         "basis": "Heatwave week plus a hypothetical blackout",
         "blackout": {"start_local": "2018-07-18T14:00", "end_local": "2018-07-18T18:00", "hours": 4,
                      "load_policy": "Shed non-critical load; battery only (solar cannot run islanded)"}},
    ],
}

# ----------------------------------------------------------------------------- annual inputs
loc_end = idx.tz_convert(TZ)
loc_mid = (idx - pd.Timedelta(minutes=30)).tz_convert(TZ)
h = loc_mid.hour + loc_mid.minute / 60
wd = loc_mid.weekday
hol = np.array([d in HOLIDAYS for d in loc_mid.date])
weekday = (wd < 5) & ~hol
saturday = (wd == 5) & ~hol

prod_lf = np.where(weekday & (h >= 7) & (h < 19), np.where((h >= 12) & (h < 13), 0.6, 0.8),
                   np.where(saturday & (h >= 7) & (h < 13), 0.6, 0.04))
ev_c = np.where(weekday,
                np.select([(h >= 7) & (h < 8), (h >= 8) & (h < 12), (h >= 12) & (h < 14), (h >= 14) & (h < 17)], [0.3, 0.6, 0.4, 0.2], 0.0),
                np.where(~weekday & (h >= 9) & (h < 15), 0.05, 0.0))

ann = pd.DataFrame(index=idx)
ann["interval_end_utc"] = idx.strftime("%Y-%m-%dT%H:%MZ")
ann["interval_end_local"] = [t.isoformat(timespec="minutes") for t in loc_end]
ann["local_date"] = [str(d) for d in loc_mid.date]
ann["day"] = loc_mid.strftime("%a")
ann["hour_ending_local"] = [(t.hour if t.hour != 0 else 24) for t in loc_end]
ann["temperature_c"] = temp.round(1).values
ann["temperature_interpolated"] = temp_filled_flag.values
ann["hvac_kw"] = (220 * cs_h.cs_hvac / cs_h.cs_hvac.max()).round(1).values
ann["lighting_kw"] = (60 * cs_h.cs_lighting / cs_h.cs_lighting.max()).round(1).values
ann["production_kw"] = (250 * prod_lf).round(1)
ann["ev_kw"] = (86.4 * ev_c).round(1)
ann["other_kw"] = (25 * cs_h.cs_other / cs_h.cs_other.max()).round(1).values
ann["solar_kw"] = solar.round(1).values
dev_cols = ["hvac_kw", "lighting_kw", "production_kw", "ev_kw", "other_kw"]
ann["site_load_kw"] = ann[dev_cols].sum(axis=1).round(1)
crit = {"hvac_kw": 0.30, "lighting_kw": 0.30, "production_kw": 1.0, "ev_kw": 0.0, "other_kw": 1.0}
ann["critical_load_kw"] = sum(ann[c] * s for c, s in crit.items()).round(1)

# peak-shave threshold: lowest level at which the battery's usable energy can flatten a summer weekday,
# taken at the 75th percentile of summer weekdays and rounded up to 10 kW
net = ann.site_load_kw - ann.solar_kw
summer = pd.Series(net.values, index=loc_mid)["2018-06-01":"2018-08-31"]
summer = summer[summer.index.weekday < 5]
usable = (500 - 500 * 0.20) * 0.94


def day_threshold(s):
    for t in np.arange(0, s.max() + 1, 1.0):
        if (s - t).clip(lower=0).sum() <= usable and (s - t).max() <= 250:
            return t
    return s.max()


day_thr = summer.groupby(summer.index.date).apply(day_threshold)
thr = float(np.ceil(day_thr.quantile(0.75) / 10) * 10)
CONFIG["battery_dispatch_rule"]["peak_shave_threshold_kw"] = thr
CONFIG["battery_dispatch_rule"]["threshold_method"] = "Lowest import level the battery's usable energy (376 kWh) can hold on a summer weekday; 75th percentile of June-August 2018 weekdays, rounded up to 10 kW"

# ----------------------------------------------------------------------------- dispatch over the full year
B = CONFIG["battery"]
cap, rate = B["capacity_kwh"], B["power_kw"]
eta_c, eta_d = B["charge_efficiency"], B["discharge_efficiency"]
floor = cap * B["reserve_floor_pct"] / 100
conn = CONFIG["facility"]["connection_capacity_kw"]
T = CONFIG["tariff"]


def run_year(blackout):
    if blackout:
        bo_s = pd.Timestamp(blackout["start_local"], tz=TZ)
        bo_e = pd.Timestamp(blackout["end_local"], tz=TZ)
    soc = cap * B["soc_on_2018_01_01_pct"] / 100
    recs = []
    for i, r in enumerate(ann.itertuples(index=False)):
        end, mid = loc_end[i], loc_mid[i]
        in_bo = bool(blackout) and bo_s < end <= bo_e
        pre_bo = bool(blackout) and mid.date() == bo_s.date() and end <= bo_s
        soc0 = soc
        chg = dis = shed = unserved = curt = 0.0
        load, sol = r.site_load_kw, r.solar_kw
        if in_bo:
            target = r.critical_load_kw
            shed = load - target
            curt = sol
            dis = min(rate, target, max(0.0, (soc - floor) * eta_d))
            soc -= dis / eta_d
            unserved = target - dis
            grid = exp_ = 0.0
            served = dis
        else:
            n = load - sol
            hh = mid.hour + mid.minute / 60
            if pre_bo:
                chg = min(rate, (cap - soc) / eta_c) if soc < cap else 0.0
            elif n > thr:
                dis = min(rate, n - thr, max(0.0, (soc - floor) * eta_d))
            elif n < 0:
                chg = min(rate, -n, (cap - soc) / eta_c)
            elif hh < 6:
                chg = max(0.0, min(rate, (cap - soc) / eta_c, thr - n))
            soc += chg * eta_c - dis / eta_d
            flow = n + chg - dis
            grid, exp_ = max(0.0, flow), max(0.0, -flow)
            served = load
        recs.append((in_bo, served, shed, curt, chg, dis, soc0, soc, grid, exp_, unserved))
    o = pd.DataFrame(recs, columns=["blackout", "load_served_kw", "load_shed_kw", "solar_curtailed_kw", "battery_charge_kw",
                                    "battery_discharge_kw", "soc_start_kwh", "soc_end_kwh", "grid_import_kw", "export_kw", "unserved_kw"])
    o.insert(0, "interval_end_utc", ann.interval_end_utc.values)
    o.insert(1, "interval_end_local", ann.interval_end_local.values)
    o["site_load_kw"] = ann.site_load_kw.values
    o["solar_kw"] = ann.solar_kw.values
    o["soc_end_pct"] = 100 * o.soc_end_kwh / cap
    o["grid_import_kwh"] = o.grid_import_kw
    o["over_capacity_kw"] = (o.grid_import_kw - conn).clip(lower=0)
    o["energy_cost_usd"] = o.grid_import_kw * T["energy_rate_usd_per_kwh"]
    cols = ["interval_end_utc", "interval_end_local", "blackout", "site_load_kw", "load_served_kw", "load_shed_kw", "solar_kw",
            "solar_curtailed_kw", "battery_charge_kw", "battery_discharge_kw", "soc_start_kwh", "soc_end_kwh", "soc_end_pct",
            "grid_import_kw", "export_kw", "grid_import_kwh", "over_capacity_kw", "unserved_kw", "energy_cost_usd"]
    return o[cols].round(2)


base = run_year(None)
bo_run = run_year(CONFIG["scenarios"][2]["blackout"])

# ----------------------------------------------------------------------------- bill history (Jul 2017 - Jun 2018)
mon = pd.Series(base.grid_import_kw.values, index=loc_mid)
kwh = mon.groupby(mon.index.month).sum()
pk = mon.groupby(mon.index.month).max()
bill_rows = []
for p in pd.period_range("2017-07", "2018-06", freq="M"):
    proxy = p.year == 2017
    bill_rows.append({
        "billing_month": str(p),
        "billed_peak_kw_15min": round(pk[p.month] * T["peak_uplift_factor_hourly_to_15min"], 1),
        "energy_kwh": round(kwh[p.month], 0),
        "power_factor": 0.91 if p.month in (6, 7, 8, 9) else 0.93,
        "provenance": ("Modelled from same month of 2018 (proxy for 2017)" if proxy else "Modelled from 2018 data") + "; power factor assumed",
    })
bills = pd.DataFrame(bill_rows)
prior11 = bills[bills.billing_month >= "2017-08"].billed_peak_kw_15min.max()
ratchet_floor = round(prior11 * T["ratchet_pct"] / 100, 1)

# ----------------------------------------------------------------------------- scenario slices
def week_mask(sc):
    s = pd.Timestamp(sc["week_start_local"], tz=TZ)
    e = pd.Timestamp(sc["week_end_local"], tz=TZ)
    return np.array([(s < t <= e) for t in loc_end])


inputs_list, outputs_list, summ = [], [], []
for sc in CONFIG["scenarios"]:
    m = week_mask(sc)
    i_df = ann[m].drop(columns=["local_date"]).copy()
    i_df.insert(0, "scenario", sc["id"])
    o_df = (bo_run if sc["blackout"] else base)[m].copy()
    o_df.insert(0, "scenario", sc["id"])
    inputs_list.append(i_df)
    outputs_list.append(o_df)
    peak = o_df.grid_import_kw.max()
    f08 = round(peak * T["peak_uplift_factor_hourly_to_15min"], 1)
    f09 = max(f08, ratchet_floor)
    summ.append({
        "scenario": sc["id"], "scenario_name": sc["name"], "week_start_local": sc["week_start_local"],
        "max_temperature_c": i_df.temperature_c.max(), "mean_temperature_c": round(i_df.temperature_c.mean(), 1),
        "site_load_kwh": round(o_df.site_load_kw.sum(), 1),
        "solar_kwh": round(o_df.solar_kw.sum() - o_df.solar_curtailed_kw.sum(), 1),
        "grid_import_kwh": round(o_df.grid_import_kwh.sum(), 1), "export_kwh": round(o_df.export_kw.sum(), 1),
        "peak_hourly_import_kw": round(peak, 1),
        "peak_hour_local": o_df.loc[o_df.grid_import_kw.idxmax(), "interval_end_local"],
        "est_billing_peak_kw_F08": f08, "ratchet_floor_kw": ratchet_floor, "billing_kw_F09": round(f09, 1),
        "ratchet_binding": bool(ratchet_floor > f08),
        "energy_cost_week_usd": round(o_df.energy_cost_usd.sum(), 2),
        "monthly_demand_charge_usd_F11": round(f09 * T["demand_charge_usd_per_kw"], 2),
        "over_capacity_hours": int((o_df.over_capacity_kw > 0).sum()), "blackout_hours": int(o_df.blackout.sum()),
        "load_shed_kwh": round(o_df.load_shed_kw.sum(), 1), "unserved_kwh": round(o_df.unserved_kw.sum(), 1),
        "battery_min_soc_pct": round(o_df.soc_end_pct.min(), 1),
    })
inputs = pd.concat(inputs_list, ignore_index=True)
outputs = pd.concat(outputs_list, ignore_index=True)
summary = pd.DataFrame(summ)

# ----------------------------------------------------------------------------- raw meter feed (normal week) with planted issues
meter = outputs[outputs.scenario == "normal"][["interval_end_utc", "interval_end_local", "grid_import_kw", "export_kw"]].rename(columns={"grid_import_kw": "import_kw"}).reset_index(drop=True)
meter[["import_kw", "export_kw"]] = meter[["import_kw", "export_kw"]].round(1)
miss = meter.interval_end_local.isin(["2018-07-10T03:00-05:00", "2018-07-10T04:00-05:00"])
dup = meter[meter.interval_end_local == "2018-07-12T10:00-05:00"]
s0 = meter.index[meter.interval_end_local == "2018-07-14T23:00-05:00"][0]
stuck = (meter.index >= s0) & (meter.index < s0 + 8)
meter.loc[stuck, "import_kw"] = meter.loc[s0, "import_kw"]
meter = pd.concat([meter[~miss], dup]).sort_values("interval_end_utc", kind="stable").reset_index(drop=True)
meter.insert(0, "meter_id", "MAIN-01")

# ----------------------------------------------------------------------------- validation
checks = []
def add(name, ok, detail=""):
    checks.append((name, bool(ok), detail))

for nm, o in [("baseline year", base), ("blackout year", bo_run)]:
    bal = o.load_served_kw + o.battery_charge_kw + o.export_kw - o.grid_import_kw - o.battery_discharge_kw - (o.solar_kw - o.solar_curtailed_kw)
    add(f"Energy balance closes every hour ({nm})", (bal.abs() < 0.05).all(), round(bal.abs().max(), 4))
    add(f"SoC within floor and capacity ({nm})", ((o.soc_end_kwh >= floor - 0.01) & (o.soc_end_kwh <= cap + 0.01)).all(), f"{o.soc_end_kwh.min()}..{o.soc_end_kwh.max()}")
    step = o.soc_start_kwh + o.battery_charge_kw * eta_c - o.battery_discharge_kw / eta_d - o.soc_end_kwh
    add(f"SoC step follows F05 ({nm})", (step.abs() < 0.05).all(), round(step.abs().max(), 4))
    add(f"Battery power within rating ({nm})", (o[["battery_charge_kw", "battery_discharge_kw"]] <= rate + 1e-6).all().all(), rate)
    add(f"No simultaneous charge and discharge ({nm})", ((o.battery_charge_kw > 0) & (o.battery_discharge_kw > 0)).sum() == 0)
add("Grid import = 0 in blackout hours", (bo_run[bo_run.blackout].grid_import_kw == 0).all(), int(bo_run.blackout.sum()))
add("Blackout run identical to baseline before blackout day",
    base[ann.local_date.values < "2018-07-18"].equals(bo_run[ann.local_date.values < "2018-07-18"]))
add("8760 hours in the year", len(ann) == 8760, len(ann))
days = ann.groupby("local_date").size()
add("DST spring-forward day has 23 hours (2018-03-11)", days["2018-03-11"] == 23, int(days["2018-03-11"]))
add("DST fall-back day has 25 hours (2018-11-04)", days["2018-11-04"] == 25, int(days["2018-11-04"]))
add("168 intervals per scenario week", (outputs.groupby("scenario").size() == 168).all(), outputs.groupby("scenario").size().to_dict())
add("ComStock hours missing after alignment (filled)", cs_gaps <= 1, cs_gaps)
add("NOAA temperature hours interpolated", int(temp_filled_flag.sum()) <= 24, int(temp_filled_flag.sum()))
add("Temperature within plausible DFW range (-15 to 45 C)", ann.temperature_c.between(-15, 45).all(), f"{ann.temperature_c.min()}..{ann.temperature_c.max()}")
add("Solar 0 between 22:00 and 05:00 local", (ann[ann.hour_ending_local.isin([23, 24, 1, 2, 3, 4, 5])].solar_kw == 0).all())
add("Solar never above AC rating (250 kW)", ann.solar_kw.max() <= 250, ann.solar_kw.max())
add("Device sum equals site load", ((ann[dev_cols].sum(axis=1) - ann.site_load_kw).abs() < 0.11).all())
add("Device loads never above rated kW", all(ann[c].max() <= r for c, r in [("hvac_kw", 220), ("lighting_kw", 60), ("production_kw", 250), ("ev_kw", 86.4), ("other_kw", 25)]))
gi = inputs[inputs.scenario == "grid_restriction"].drop(columns="scenario").reset_index(drop=True)
hi = inputs[inputs.scenario == "heatwave"].drop(columns="scenario").reset_index(drop=True)
add("Scenario invariance: grid restriction inputs equal heatwave inputs", gi.equals(hi))
add("Meter feed planted issues present (2 missing, 1 duplicate, 8h stuck)", len(meter) == 167, len(meter))
val = pd.DataFrame(checks, columns=["check", "passed", "detail"])

# ----------------------------------------------------------------------------- write
annual = ann.drop(columns=["local_date"]).reset_index(drop=True)
annual = pd.concat([annual, base[["battery_charge_kw", "battery_discharge_kw", "soc_end_pct", "grid_import_kw", "export_kw"]].reset_index(drop=True)], axis=1)
annual.to_csv(os.path.join(OUT, "annual_baseline_hourly_2018.csv"), index=False)
inputs.to_csv(os.path.join(OUT, "scenario_inputs_hourly.csv"), index=False)
outputs.to_csv(os.path.join(OUT, "golden_week_outputs_hourly.csv"), index=False)
summary.to_csv(os.path.join(OUT, "scenario_summary.csv"), index=False)
bills.to_csv(os.path.join(OUT, "bill_history.csv"), index=False)
meter.to_csv(os.path.join(OUT, "meter_feed_raw.csv"), index=False)
val.to_csv(os.path.join(OUT, "validation_report.csv"), index=False)
with open(os.path.join(OUT, "facility_config.json"), "w") as f:
    json.dump(CONFIG, f, indent=2, default=str)
with open(os.path.join(OUT, "gridshift_dataset.json"), "w") as f:
    json.dump({"config": CONFIG, "scenario_summary": summary.to_dict(orient="records"),
               "inputs_hourly": inputs.to_dict(orient="records"), "outputs_hourly": outputs.to_dict(orient="records"),
               "bill_history": bills.to_dict(orient="records")}, f, default=str)

pd.set_option("display.width", 200)
print(val.to_string())
print("\nthreshold", thr, "ratchet floor", ratchet_floor)
print(summary.T.to_string())
print(bills.to_string())
