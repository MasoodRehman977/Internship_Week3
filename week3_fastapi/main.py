from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.exceptions import HTTPException as StarletteHTTPException

# Base directory used to resolve templates, static files, and model path.
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"

app = FastAPI(title="Steel Industry Energy Consumption Prediction Dashboard")
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

# Load the full preprocessing + model pipeline once at startup for efficient inference.
model_pipeline = joblib.load(MODEL_PATH)

# Fallback list of expected training features if the model lacks feature metadata.
DEFAULT_FEATURE_NAMES = [
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "CO2(tCO2)",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
    "NSM",
    "Hour",
    "Month",
    "Day_Number",
    "Power_Factor_Ratio",
    "High_Load",
    "WeekStatus_Weekend",
    "Day_of_week_Monday",
    "Day_of_week_Saturday",
    "Day_of_week_Sunday",
    "Day_of_week_Thursday",
    "Day_of_week_Tuesday",
    "Day_of_week_Wednesday",
    "Load_Type_Maximum_Load",
    "Load_Type_Medium_Load",
]

# Features expected by the saved pipeline, resolved from model metadata when available.
FEATURE_NAMES = list(getattr(model_pipeline, "feature_names_in_", DEFAULT_FEATURE_NAMES))

# Metadata controls how each input appears on the prediction form.
FEATURE_CONFIG: dict[str, dict[str, Any]] = {
    "Lagging_Current_Reactive.Power_kVarh": {
        "label": "Lagging Current Reactive Power (kVarh)",
        "type": "number",
        "step": "0.01",
        "min": 0,
    },
    "Leading_Current_Reactive_Power_kVarh": {
        "label": "Leading Current Reactive Power (kVarh)",
        "type": "number",
        "step": "0.01",
        "min": 0,
    },
    "CO2(tCO2)": {
        "label": "CO2 Emissions (tCO2)",
        "type": "number",
        "step": "0.0001",
        "min": 0,
    },
    "Lagging_Current_Power_Factor": {
        "label": "Lagging Current Power Factor",
        "type": "number",
        "step": "0.01",
        "min": 0,
        "max": 100,
    },
    "Leading_Current_Power_Factor": {
        "label": "Leading Current Power Factor",
        "type": "number",
        "step": "0.01",
        "min": 0,
        "max": 100,
    },
    "NSM": {
        "label": "NSM (Seconds from Midnight)",
        "type": "number",
        "step": "1",
        "min": 0,
        "max": 86340,
    },
    "Hour": {
        "label": "Hour",
        "type": "dropdown",
        "options": list(range(24)),
    },
    "Month": {
        "label": "Month",
        "type": "dropdown",
        "options": list(range(1, 13)),
    },
    "Day_Number": {
        "label": "Day of Month",
        "type": "dropdown",
        "options": list(range(1, 32)),
    },
    "Power_Factor_Ratio": {
        "label": "Power Factor Ratio",
        "type": "number",
        "step": "0.0001",
        "min": 0,
    },
    "High_Load": {
        "label": "High Load",
        "type": "checkbox",
    },
    "WeekStatus_Weekend": {
        "label": "Weekend",
        "type": "checkbox",
    },
    "Day_of_week_Monday": {
        "label": "Monday",
        "type": "checkbox",
    },
    "Day_of_week_Saturday": {
        "label": "Saturday",
        "type": "checkbox",
    },
    "Day_of_week_Sunday": {
        "label": "Sunday",
        "type": "checkbox",
    },
    "Day_of_week_Thursday": {
        "label": "Thursday",
        "type": "checkbox",
    },
    "Day_of_week_Tuesday": {
        "label": "Tuesday",
        "type": "checkbox",
    },
    "Day_of_week_Wednesday": {
        "label": "Wednesday",
        "type": "checkbox",
    },
    "Load_Type_Maximum_Load": {
        "label": "Load Type: Maximum Load",
        "type": "checkbox",
    },
    "Load_Type_Medium_Load": {
        "label": "Load Type: Medium Load",
        "type": "checkbox",
    },
}

# In-memory session history used for rendering recent predictions in the UI.
PREDICTION_HISTORY: list[dict[str, Any]] = []


def _now_text() -> str:
    """Return current server date-time as a formatted string.

    Parameters:
    - None.

    Returns:
    - str: Human-friendly timestamp for UI rendering.
    """
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _base_context(request: Request) -> dict[str, Any]:
    """Build common template context shared by all pages.

    Parameters:
    - request: Current FastAPI request object.

    Returns:
    - dict[str, Any]: Context values consumed by Jinja templates.
    """
    return {
        "request": request,
        "current_datetime": _now_text(),
        "year": datetime.now().year,
        "project_title": "Steel Industry Energy Consumption Prediction Dashboard",
    }


def _get_form_value(form_data: Any, field_name: str, field_type: str) -> str:
    """Extract and normalize a single form value from multipart form data.

    Parameters:
    - form_data: Submitted form object from Starlette/FastAPI.
    - field_name: Feature name to extract.
    - field_type: Input type declared in FEATURE_CONFIG.

    Returns:
    - str: Normalized raw string value suitable for parsing.
    """
    if field_type == "checkbox":
        return "1" if form_data.get(field_name) else "0"
    return str(form_data.get(field_name, "")).strip()


def _parse_feature_value(name: str, raw_value: str, config: dict[str, Any]) -> float:
    """Validate and parse one feature value into numeric format.

    Parameters:
    - name: Feature name.
    - raw_value: Raw input string value.
    - config: Metadata for validation constraints and input type.

    Returns:
    - float: Parsed numeric value ready for model prediction.

    Raises:
    - ValueError: If the input is empty, invalid, or violates constraints.
    """
    input_type = config.get("type", "number")

    if raw_value == "":
        raise ValueError(f"{name} is required.")

    if input_type in {"number", "dropdown", "checkbox"}:
        try:
            numeric_value = float(raw_value)
        except ValueError as exc:
            raise ValueError(f"{name} must be numeric.") from exc

        min_value = config.get("min")
        max_value = config.get("max")

        if min_value is not None and numeric_value < float(min_value):
            raise ValueError(f"{name} must be >= {min_value}.")
        if max_value is not None and numeric_value > float(max_value):
            raise ValueError(f"{name} must be <= {max_value}.")

        return numeric_value

    raise ValueError(f"Unsupported input type for {name}.")


def _build_input_schema() -> list[dict[str, Any]]:
    """Create ordered UI schema entries based on model feature list.

    Parameters:
    - None.

    Returns:
    - list[dict[str, Any]]: Form field metadata for template rendering.
    """
    fields: list[dict[str, Any]] = []
    for feature in FEATURE_NAMES:
        config = FEATURE_CONFIG.get(feature, {"label": feature, "type": "number", "step": "0.01"})
        fields.append({"name": feature, **config})
    return fields


@app.get("/", response_class=HTMLResponse)
def home(request: Request) -> HTMLResponse:
    """Render the home page with navigation and project introduction.

    Parameters:
    - request: Current FastAPI request object.

    Returns:
    - HTMLResponse: Rendered home page.
    """
    context = _base_context(request)
    context["active_page"] = "home"
    return templates.TemplateResponse(request, "home.html", context)


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard(request: Request) -> HTMLResponse:
    """Render dashboard page with EDA charts and project summary.

    Parameters:
    - request: Current FastAPI request object.

    Returns:
    - HTMLResponse: Rendered dashboard page.
    """
    context = _base_context(request)
    context.update(
        {
            "active_page": "dashboard",
            "model_info": {
                "model_name": "Random Forest Regressor",
                "preprocessing": "StandardScaler + PCA",
                "pca_variance": "95%",
                "target": "Usage_kWh",
                "pipeline_steps": ["scaler", "pca", "model"],
            },
            "dataset_stats": {
                "rows": 35040,
                "columns": 16,
                "target_column": "Usage_kWh",
                "source": "UCI Steel Industry Energy Consumption Dataset",
            },
        }
    )
    return templates.TemplateResponse(request, "dashboard.html", context)


@app.get("/predict", response_class=HTMLResponse)
def predict_page(request: Request) -> HTMLResponse:
    """Render prediction form with dynamic feature inputs.

    Parameters:
    - request: Current FastAPI request object.

    Returns:
    - HTMLResponse: Rendered prediction page.
    """
    context = _base_context(request)
    context.update(
        {
            "active_page": "predict",
            "input_fields": _build_input_schema(),
            "prediction": None,
            "error": None,
            "success": None,
            "submitted_values": {},
            "history": PREDICTION_HISTORY,
        }
    )
    return templates.TemplateResponse(request, "predict.html", context)


@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request) -> HTMLResponse:
    """Validate form input, run model inference, and render prediction result.

    Parameters:
    - request: Current FastAPI request object.

    Returns:
    - HTMLResponse: Rendered prediction page containing success or error state.
    """
    form_data = await request.form()
    parsed_values: dict[str, float] = {}
    submitted_values: dict[str, str] = {}

    try:
        for feature in FEATURE_NAMES:
            config = FEATURE_CONFIG.get(feature, {"type": "number"})
            raw_value = _get_form_value(form_data, feature, config.get("type", "number"))
            submitted_values[feature] = raw_value
            parsed_values[feature] = _parse_feature_value(feature, raw_value, config)

        input_frame = pd.DataFrame([parsed_values], columns=FEATURE_NAMES)
        predicted_value = float(model_pipeline.predict(input_frame)[0])

        history_row = {
            "timestamp": _now_text(),
            "prediction": round(predicted_value, 4),
            "hour": int(parsed_values["Hour"]),
            "month": int(parsed_values["Month"]),
            "high_load": int(parsed_values["High_Load"]),
        }
        PREDICTION_HISTORY.insert(0, history_row)
        del PREDICTION_HISTORY[10:]

        context = _base_context(request)
        context.update(
            {
                "active_page": "predict",
                "input_fields": _build_input_schema(),
                "prediction": round(predicted_value, 4),
                "error": None,
                "success": "Prediction completed successfully.",
                "submitted_values": submitted_values,
                "history": PREDICTION_HISTORY,
            }
        )
        return templates.TemplateResponse(request, "predict.html", context)

    except ValueError as exc:
        context = _base_context(request)
        context.update(
            {
                "active_page": "predict",
                "input_fields": _build_input_schema(),
                "prediction": None,
                "error": str(exc),
                "success": None,
                "submitted_values": submitted_values,
                "history": PREDICTION_HISTORY,
            }
        )
        return templates.TemplateResponse(request, "predict.html", context, status_code=400)
    except Exception as exc:  # pragma: no cover
        context = _base_context(request)
        context.update(
            {
                "active_page": "predict",
                "input_fields": _build_input_schema(),
                "prediction": None,
                "error": f"Prediction failed due to an internal error: {exc}",
                "success": None,
                "submitted_values": submitted_values,
                "history": PREDICTION_HISTORY,
            }
        )
        return templates.TemplateResponse(request, "predict.html", context, status_code=500)


@app.get("/about", response_class=HTMLResponse)
def about(request: Request) -> HTMLResponse:
    """Render a concise about page section using the home template shell.

    Parameters:
    - request: Current FastAPI request object.

    Returns:
    - HTMLResponse: Rendered about content.
    """
    context = _base_context(request)
    context["active_page"] = "about"
    return templates.TemplateResponse(request, "home.html", context)


@app.exception_handler(StarletteHTTPException)
def http_exception_handler(request: Request, exc: StarletteHTTPException) -> HTMLResponse:
    """Render a friendly custom 404/HTTP error page.

    Parameters:
    - request: Current FastAPI request object.
    - exc: Raised HTTP exception.

    Returns:
    - HTMLResponse: Rendered error template with proper status code.
    """
    context = _base_context(request)
    context.update({"status_code": exc.status_code, "detail": exc.detail, "active_page": ""})
    return templates.TemplateResponse(request, "404.html", context, status_code=exc.status_code)


@app.exception_handler(RequestValidationError)
def request_validation_exception_handler(request: Request, exc: RequestValidationError) -> HTMLResponse:
    """Render request validation errors in a user-friendly error page.

    Parameters:
    - request: Current FastAPI request object.
    - exc: FastAPI request validation exception.

    Returns:
    - HTMLResponse: Rendered error page with validation details.
    """
    context = _base_context(request)
    context.update({"status_code": 422, "detail": str(exc), "active_page": ""})
    return templates.TemplateResponse(request, "404.html", context, status_code=422)


if __name__ == "__main__":
    import uvicorn

    # Local development entry-point for running the FastAPI server directly.
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
