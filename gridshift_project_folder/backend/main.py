import json
import re
import zipfile
import sys
from io import BytesIO
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "gridshift_datasets" / "gridshift_dataset.json"
ENGINE_PACKAGE_PATH = PROJECT_ROOT / "GridShift-phase1-engine.zip"
ENGINE_PACKAGE_DIR = PROJECT_ROOT / "GridShift-phase1-engine"
ENGINE_SOURCE_PATH = ENGINE_PACKAGE_DIR / "src"
FRONTEND_PATH = PROJECT_ROOT / "frontend"
INDEX_PATH = FRONTEND_PATH / "gridshift_dashboard_v2.html"
DATASET_MARKER = "/* GRIDSHIFT_DATASET */"
DEVICE_FIELDS = {
    "HVAC": "hvac_kw",
    "Production Machinery": "production_kw",
    "Lighting": "lighting_kw",
    "Other / Unmetered": "other_kw",
    "EV Chargers": "ev_kw",
}

if ENGINE_SOURCE_PATH.is_dir():
    engine_source = str(ENGINE_SOURCE_PATH)
    if engine_source not in sys.path:
        sys.path.insert(0, engine_source)

try:
    from gridshift.runner import build_simulation_run
    from gridshift.schemas import InitialSoC
    ENGINE_IMPORT_ERROR = None
except Exception as error:
    build_simulation_run = None
    InitialSoC = None
    ENGINE_IMPORT_ERROR = str(error)


class PlanRecommendationRequest(BaseModel):
    scenario: str
    energy_source: str = Field(pattern="^(grid|combined)$")
    grid_connection_limit_kw: float = Field(default=600, ge=1)


class AgentQuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    scenario: str
    energy_source: str = Field(pattern="^(grid|combined)$")


class FacilityPlanRequest(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    scenario: str
    energy_source: str = Field(pattern="^(grid|combined)$")
    hvac_pct: float = Field(ge=0, le=200)
    production_pct: float = Field(ge=0, le=200)
    ev_pct: float = Field(ge=0, le=200)
    peak_shave_threshold_kw: float = Field(ge=100, le=600)
    grid_connection_limit_kw: float = Field(ge=200, le=1000)


class EngineRunRequest(BaseModel):
    initial_soc_kwh: float = Field(default=400, ge=0)
    initial_soc_provenance: str = Field(default="user_supplied")
    initial_soc_source: str = Field(default="User-supplied dashboard plan")


def load_dataset() -> dict[str, Any]:
    with DATASET_PATH.open(encoding="utf-8") as file:
        return json.load(file)


def build_dashboard_dataset(dataset: dict[str, Any]) -> dict[str, Any]:
    inputs = dataset["inputs_hourly"]
    outputs = dataset["outputs_hourly"]
    input_rows = {}
    output_rows = {}

    for row in inputs:
        key = (row["scenario"], row["interval_end_utc"])
        if key in input_rows:
            raise ValueError(f"Duplicate input interval: {key}")
        input_rows[key] = row

    for row in outputs:
        key = (row["scenario"], row["interval_end_utc"])
        if key in output_rows:
            raise ValueError(f"Duplicate output interval: {key}")
        output_rows[key] = row

    if input_rows.keys() != output_rows.keys():
        raise ValueError("Input and output intervals do not match")

    inputs_by_scenario: dict[str, list[dict[str, Any]]] = {}
    outputs_by_scenario: dict[str, list[dict[str, Any]]] = {}
    for row in inputs:
        inputs_by_scenario.setdefault(row["scenario"], []).append(row)
    for row in outputs:
        outputs_by_scenario.setdefault(row["scenario"], []).append(row)

    device_breakdown = {}
    hourly_series = {}
    for summary in dataset["scenario_summary"]:
        scenario = summary["scenario"]
        scenario_inputs = inputs_by_scenario.get(scenario, [])
        scenario_outputs = outputs_by_scenario.get(scenario, [])
        if not scenario_inputs or not scenario_outputs:
            raise ValueError(f"Scenario has no hourly data: {scenario}")

        device_breakdown[scenario] = {
            name: round(sum(row[field] for row in scenario_inputs), 1)
            for name, field in DEVICE_FIELDS.items()
        }
        hourly_series[scenario] = []
        for output in scenario_outputs:
            source = input_rows[(scenario, output["interval_end_utc"])]
            hourly_series[scenario].append(
                {
                    "interval_end_local": output["interval_end_local"],
                    "day": source["day"],
                    "hour_ending_local": source["hour_ending_local"],
                    "temperature_c": source["temperature_c"],
                    "site_load_kw": output["site_load_kw"],
                    "solar_kw": output["solar_kw"],
                    "grid_import_kw": output["grid_import_kw"],
                    "battery_discharge_kw": output["battery_discharge_kw"],
                    "battery_charge_kw": output["battery_charge_kw"],
                    "soc_end_pct": output["soc_end_pct"],
                    "blackout": output["blackout"],
                    "load_shed_kw": output["load_shed_kw"],
                    "unserved_kw": output["unserved_kw"],
                    "energy_cost_usd": output["energy_cost_usd"],
                }
            )

    return {
        "config": dataset["config"],
        "scenario_summary": dataset["scenario_summary"],
        "device_breakdown": device_breakdown,
        "hourly_series": hourly_series,
    }


def load_engine_package_context() -> dict[str, str]:
    context: dict[str, str] = {}
    allowed_prefixes = (
        "README.md",
        "pyproject.toml",
        "config/",
        "docs/",
        "src/",
        "tests/",
    )
    allowed_extensions = (".md", ".py", ".toml", ".json")

    if ENGINE_PACKAGE_DIR.is_dir():
        for path in ENGINE_PACKAGE_DIR.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(ENGINE_PACKAGE_DIR).as_posix()
            if not relative.startswith(allowed_prefixes):
                continue
            if not relative.endswith(allowed_extensions):
                continue
            context[relative] = path.read_text(encoding="utf-8", errors="replace")[:12000]
        return context

    if not ENGINE_PACKAGE_PATH.is_file():
        return context

    with zipfile.ZipFile(ENGINE_PACKAGE_PATH) as package:
        for entry in package.infolist():
            if entry.is_dir() or not entry.filename.startswith(allowed_prefixes):
                continue
            if not entry.filename.endswith(allowed_extensions):
                continue
            with package.open(entry) as content:
                text = content.read(12000).decode("utf-8", errors="replace")
            context[entry.filename] = text
    return context


def answer_from_engine_package(question: str) -> str:
    stop_words = {
        "about", "does", "from", "have", "into", "package", "please",
        "that", "the", "what", "where", "which", "with", "zip",
    }
    terms = {
        term
        for term in re.findall(r"[a-z0-9_-]+", question.lower())
        if len(term) >= 3 and term not in stop_words
    }

    ranked: list[tuple[int, str, str]] = []
    for filename, text in engine_package_context.items():
        for line in text.splitlines():
            clean_line = " ".join(line.strip().split())
            if not clean_line:
                continue
            lower_line = clean_line.lower()
            matches = sum(1 for term in terms if term in lower_line)
            if matches:
                ranked.append((matches, filename, clean_line[:500]))

    ranked.sort(key=lambda item: item[0], reverse=True)
    if not ranked:
        file_names = ", ".join(
            sorted(
                name.removeprefix("GridShift-phase1-engine/")
                for name in engine_package_context
            )[:12]
        )
        return (
            "The GridShift Phase 1 engine package is available in the local ZIP and "
            "contains the README, configuration, documentation, Python source modules, "
            f"and tests. Example package files include: {file_names}. "
            "Ask about a module, tariff, battery, validation, or test to get a more specific result."
        )

    seen: set[str] = set()
    excerpts: list[str] = []
    for _, filename, line in ranked:
        key = f"{filename}:{line}"
        if key in seen:
            continue
        seen.add(key)
        excerpts.append(f"{filename.removeprefix('GridShift-phase1-engine/')}: {line}")
        if len(excerpts) == 3:
            break

    return "Relevant context from GridShift-phase1-engine.zip:\n" + "\n".join(excerpts)


dataset = load_dataset()
dashboard_dataset = build_dashboard_dataset(dataset)
engine_package_context = load_engine_package_context()
dashboard_json = json.dumps(
    dashboard_dataset, ensure_ascii=False, separators=(",", ":")
).replace("<", "\\u003c")
dashboard_template = INDEX_PATH.read_text(encoding="utf-8")
if dashboard_template.count(DATASET_MARKER) > 1:
    raise RuntimeError("The dashboard must contain no more than one dataset marker")

app = FastAPI(title="GridShift API", version=dataset["config"]["dataset_version"])
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
@app.get("/index.html", response_class=HTMLResponse, include_in_schema=False)
def get_dashboard() -> HTMLResponse:
    html = dashboard_template.replace(
        DATASET_MARKER, f"window.GRIDSHIFT_DATASET = {dashboard_json};"
    )
    return HTMLResponse(content=html, headers={"Cache-Control": "no-store"})


@app.get("/api/health")
def get_health() -> dict[str, str]:
    return {
        "status": "ok",
        "dataset_version": dataset["config"]["dataset_version"],
    }


@app.get("/api/dataset")
def get_dataset() -> dict[str, Any]:
    return dataset


@app.get("/api/dashboard")
def get_dashboard_dataset() -> dict[str, Any]:
    return dashboard_dataset


@app.get("/api/engine/status")
def get_engine_status() -> dict[str, Any]:
    return {
        "integrated": ENGINE_PACKAGE_DIR.is_dir(),
        "import_available": build_simulation_run is not None,
        "package_path": str(ENGINE_PACKAGE_DIR),
        "import_error": ENGINE_IMPORT_ERROR,
    }


@app.post("/api/engine/run/{scenario}")
def run_phase1_engine(scenario: str, request: EngineRunRequest) -> dict[str, Any]:
    if build_simulation_run is None or InitialSoC is None:
        raise HTTPException(
            status_code=503,
            detail=f"Phase 1 engine is unavailable: {ENGINE_IMPORT_ERROR}",
        )
    if not (ENGINE_PACKAGE_DIR / "data").is_dir():
        raise HTTPException(status_code=503, detail="Phase 1 engine data directory is unavailable")

    valid_scenarios = {"normal", "heatwave", "grid_restriction"}
    if scenario not in valid_scenarios:
        raise HTTPException(status_code=404, detail="Unknown Phase 1 scenario")

    initial_soc = InitialSoC(
        soc_kwh=request.initial_soc_kwh,
        provenance=request.initial_soc_provenance,
        source=request.initial_soc_source,
    )
    run = build_simulation_run(
        data_dir=ENGINE_PACKAGE_DIR / "data",
        assumptions_path=ENGINE_PACKAGE_DIR / "config" / "assumptions.json",
        scenario_id=scenario,
        initial_soc=initial_soc,
    )
    return json.loads(run.model_dump_json())


@app.post("/api/plans/download")
def download_facility_plan(request: FacilityPlanRequest) -> StreamingResponse:
    summary = next(
        (
            item
            for item in dataset["scenario_summary"]
            if item["scenario"] == request.scenario
        ),
        None,
    )
    if summary is None:
        raise HTTPException(status_code=404, detail="Unknown scenario")

    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill

    sc = dashboard_dataset
    device_breakdown = sc["device_breakdown"][request.scenario]
    delta_kwh = (
        device_breakdown["HVAC"] * (request.hvac_pct / 100 - 1)
        + device_breakdown["Production Machinery"] * (request.production_pct / 100 - 1)
        + device_breakdown["EV Chargers"] * (request.ev_pct / 100 - 1)
    )
    combined_solar = request.energy_source == "combined"
    electricity_only_import = summary["grid_import_kwh"] + summary["solar_kwh"]
    simulated_import = max(
        0,
        (summary["grid_import_kwh"] if combined_solar else electricity_only_import)
        + delta_kwh,
    )
    scale_ratio = (
        (summary["site_load_kwh"] + delta_kwh) / summary["site_load_kwh"]
        if summary["site_load_kwh"] > 0
        else 1
    )
    estimated_peak = max(
        0,
        min(
            summary["peak_hourly_import_kw"] * scale_ratio,
            max(
                request.peak_shave_threshold_kw,
                summary["peak_hourly_import_kw"] * scale_ratio - 40,
            ),
        ),
    )
    peak_solar_kw = max(
        row["solar_kw"]
        for row in sc["hourly_series"][request.scenario]
    )
    source_adjusted_peak = estimated_peak if combined_solar else estimated_peak + peak_solar_kw
    est_billing_peak = (
        estimated_peak * 1.1
        if combined_solar
        else source_adjusted_peak * 1.1
    )
    billing_kw = max(est_billing_peak, 445.0)
    estimated_cost = simulated_import * 0.075 + billing_kw * 8.50

    workbook = Workbook()
    plan_sheet = workbook.active
    plan_sheet.title = "Facility Plan"
    plan_sheet.append(["GridShift Facility Plan"])
    plan_sheet.append(["Plan Name", request.name])
    plan_sheet.append(["Scenario", summary["scenario_name"]])
    plan_sheet.append(["Energy Source", "Electricity and solar" if combined_solar else "Electricity only"])
    plan_sheet.append(["HVAC Load Scaling (%)", request.hvac_pct])
    plan_sheet.append(["Production Load Scaling (%)", request.production_pct])
    plan_sheet.append(["EV Charging Load Scaling (%)", request.ev_pct])
    plan_sheet.append(["Peak-Shave Threshold (kW)", request.peak_shave_threshold_kw])
    plan_sheet.append(["Grid Connection Limit (kW)", request.grid_connection_limit_kw])
    plan_sheet.append([])
    plan_sheet.append(["Projected Result", "Value"])
    plan_sheet.append(["Weekly Grid Import (kWh)", round(simulated_import, 1)])
    plan_sheet.append(["Estimated Peak Import (kW)", round(source_adjusted_peak, 1)])
    plan_sheet.append(["Effective Billed Demand (kW)", round(billing_kw, 1)])
    plan_sheet.append(["Projected Weekly Energy + Monthly Demand Cost ($)", round(estimated_cost, 2)])
    plan_sheet.append(["Grid Limit Status", "Within Limit" if source_adjusted_peak <= request.grid_connection_limit_kw else "Exceeds Limit"])

    for cell in plan_sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="064F78")
    for row in (10,):
        for cell in plan_sheet[row]:
            cell.font = Font(bold=True)
    plan_sheet.column_dimensions["A"].width = 52
    plan_sheet.column_dimensions["B"].width = 34

    hourly_sheet = workbook.create_sheet("Hourly Data")
    headers = [
        "Local Interval End", "Temperature (C)", "Site Load (kW)",
        "Solar (kW)", "Battery Charge (kW)", "Battery Discharge (kW)",
        "SoC (%)", "Grid Import (kW)", "Load Shed (kW)",
        "Unserved (kW)", "Cost ($)",
    ]
    hourly_sheet.append(headers)
    for row in sc["hourly_series"][request.scenario]:
        hourly_sheet.append([
            row["interval_end_local"],
            row["temperature_c"],
            row["site_load_kw"],
            row["solar_kw"],
            row["battery_charge_kw"],
            row["battery_discharge_kw"],
            row["soc_end_pct"],
            row["grid_import_kw"],
            row["load_shed_kw"],
            row["unserved_kw"],
            row["energy_cost_usd"],
        ])
    for cell in hourly_sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="064F78")
    for column in hourly_sheet.columns:
        hourly_sheet.column_dimensions[column[0].column_letter].width = 22

    output = BytesIO()
    workbook.save(output)
    output.seek(0)
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "-", request.name).strip("-") or "GridShift-plan"
    filename = f"{safe_name}.xlsx"
    return StreamingResponse(
        output,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/ai/recommend-plan")
def recommend_plan(request: PlanRecommendationRequest) -> dict[str, Any]:
    summary = next(
        (
            item
            for item in dataset["scenario_summary"]
            if item["scenario"] == request.scenario
        ),
        None,
    )
    if summary is None:
        raise HTTPException(status_code=404, detail="Unknown scenario")

    peak_import = summary["peak_hourly_import_kw"]
    peak_solar = max(
        row["solar_kw"]
        for row in dashboard_dataset["hourly_series"][request.scenario]
    )
    expected_peak = (
        peak_import
        if request.energy_source == "combined"
        else peak_import + peak_solar
    )
    threshold = min(
        600,
        max(100, round(min(expected_peak * 0.8, request.grid_connection_limit_kw), -1)),
    )

    return {
        "scenario": request.scenario,
        "energy_source": request.energy_source,
        "recommended_threshold_kw": threshold,
        "load_scaling_pct": 100,
        "explanation": (
            f"Use the {request.energy_source} supply option. "
            f"A {threshold:.0f} kW peak-shave threshold keeps the modeled "
            f"{expected_peak:.1f} kW peak within the "
            f"{request.grid_connection_limit_kw:.0f} kW connection limit."
        ),
    }


@app.post("/api/ai/answer")
def answer_agent_question(request: AgentQuestionRequest) -> dict[str, Any]:
    summary = next(
        (
            item
            for item in dataset["scenario_summary"]
            if item["scenario"] == request.scenario
        ),
        None,
    )
    if summary is None:
        raise HTTPException(status_code=404, detail="Unknown scenario")

    question = request.question.lower()
    package_terms = (
        "engine package", "phase 1", "zip", "source code", "module",
        "readme", "repository", "test suite", "pyproject", "package contents",
    )
    gridshift_terms = (
        "gridshift", "solar", "electric", "energy source", "battery", "dispatch",
        "cost", "price", "tariff", "limit", "capacity", "grid", "scenario",
        "load", "demand", "blackout", "outage", "peak", "ratchet",
    )
    if not any(term in question for term in (*package_terms, *gridshift_terms)):
        raise HTTPException(
            status_code=400,
            detail="Ask a question about GridShift scenarios, energy, battery, costs, grid capacity, or its engine package.",
        )

    if any(term in question for term in package_terms):
        answer = answer_from_engine_package(question)
    elif "compare" in question or "scenarios" in question or "differ" in question:
        answer = "GridShift scenarios:\n" + "\n".join(
            f"- {item['scenario_name']}: peak import {item['peak_hourly_import_kw']:.1f} kW, "
            f"weekly site load {item['site_load_kwh']:.1f} kWh, "
            f"blackout hours {item['blackout_hours']}."
            for item in dataset["scenario_summary"]
        )
    elif "blackout" in question or "outage" in question or "restriction" in question:
        answer = (
            f"In {summary['scenario_name']}, the model includes {summary['blackout_hours']} blackout hours, "
            f"{summary['unserved_kwh']:.1f} kWh of unserved critical load, and "
            f"{summary['load_shed_kwh']:.1f} kWh of shed load. "
            "The results depend on the modeled battery and solar backup assumptions."
        )
    elif "solar" in question or "electric" in question or "energy source" in question:
        answer = (
            "Electricity only uses grid power for the whole site. Electricity and solar uses on-site solar "
            "alongside grid power. "
            f"For {summary['scenario_name']}, modeled solar generation is {summary['solar_kwh']:.1f} kWh "
            f"and grid import is {summary['grid_import_kwh']:.1f} kWh."
        )
    elif "battery" in question or "dispatch" in question:
        answer = (
            f"In {summary['scenario_name']}, the modeled battery minimum state of charge is "
            f"{summary['battery_min_soc_pct']:.1f}%. The rule-based dispatch charges when permitted and "
            "discharges to reduce grid import during peak demand."
        )
    elif "cost" in question or "price" in question or "tariff" in question or "ratchet" in question:
        answer = (
            f"For {summary['scenario_name']}, estimated weekly energy cost is "
            f"${summary['energy_cost_week_usd']:.2f} and monthly demand charge is "
            f"${summary['monthly_demand_charge_usd_F11']:.2f}. The MVP uses placeholder rates of "
            "$0.075/kWh and $8.50/kW, with an 80% demand ratchet."
        )
    elif "limit" in question or "capacity" in question or "grid" in question or "peak" in question:
        answer = (
            f"In {summary['scenario_name']}, peak grid import is {summary['peak_hourly_import_kw']:.1f} kW "
            f"against a 600 kW connection limit; {summary['over_capacity_hours']} hourly intervals exceed "
            "the modeled limit."
        )
    else:
        answer = (
            f"In {summary['scenario_name']}, weekly site load is {summary['site_load_kwh']:.1f} kWh, "
            f"peak grid import is {summary['peak_hourly_import_kw']:.1f} kW, and "
            f"solar generation is {summary['solar_kwh']:.1f} kWh."
        )

    return {
        "scenario": request.scenario,
        "scenario_name": summary["scenario_name"],
        "answer": answer,
    }


app.mount("/", StaticFiles(directory=FRONTEND_PATH), name="frontend")
