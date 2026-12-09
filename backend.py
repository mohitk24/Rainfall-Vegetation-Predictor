from pathlib import Path
import joblib
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"

months = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

# Load the model bundle once at startup; guard missing file cleanly
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model bundle not found at {MODEL_PATH}")

bundle = joblib.load(MODEL_PATH)
n_months = int(bundle["window_months"])

app = FastAPI(title="Rwanda Rainfall to Vegetation Index API")

class PredictRequest(BaseModel):
    district: str
    rainfall_mm: list[float]

def find_district(name: str) -> str:
    # Match district names case-insensitively and strip accidental whitespace
    cleaned = (name or "").strip().lower()
    for d in bundle["districts"]:
        if d.lower() == cleaned:
            return d
    raise HTTPException(status_code=404, detail=f"Unknown district: {name}")

def get_info_payload() -> dict:
    return {
        "model_name": bundle["model_name"],
        "window_months": n_months,
        "last_observed_month": bundle["last_observed_month"],
        "districts": bundle["districts"],
        "model_comparison": bundle["model_comparison"],
    }

def get_district_payload(district: str) -> dict:
    d = find_district(district)
    sma = np.array(bundle["training_data"][d]["sma_rainfall"], dtype=float)
    grid = np.linspace(sma.min(), sma.max(), 100)
    curve = bundle["models"][d].predict(grid.reshape(-1, 1))
    return {
        "district": d,
        "recent_rainfall_mm": bundle["recent_rainfall"][d],
        "cv_r2": bundle["district_cv"][d]["cv_r2"],
        "cv_rmse": bundle["district_cv"][d]["cv_rmse"],
        "training_data": bundle["training_data"][d],
        "curve": {"sma_rainfall": grid.tolist(), "vegetation_index": curve.tolist()},
    }

def predict_rainfall_payload(district: str, rainfall_mm: list[float]) -> dict:
    d = find_district(district)

    if len(rainfall_mm) != n_months:
        raise HTTPException(422, f"Send exactly {n_months} monthly rainfall values.")
    rain = np.array(rainfall_mm, dtype=float)
    if not np.isfinite(rain).all() or (rain < 0).any():
        raise HTTPException(422, "Rainfall values must be numbers that are 0 or higher.")

    sma = float(rain.mean())
    pred = float(bundle["models"][d].predict([[sma]])[0])

    train_sma = bundle["training_data"][d]["sma_rainfall"]
    return {
        "district": d,
        "model_name": bundle["model_name"],
        "sma_rainfall_mm": sma,
        "predicted_vegetation_index": pred,
        "typical_error_rmse": bundle["district_cv"][d]["cv_rmse"],
        "outside_training_range": not (min(train_sma) <= sma <= max(train_sma)),
    }

def predict_month_payload(district: str, month: str, rainfall_change_pct: float = 0.0) -> dict:
    if "monthly_rainfall_mean" not in bundle:
        raise HTTPException(500, "model.joblib is outdated. Re-run the save-model cells in app.py.")
    if not (-100.0 <= rainfall_change_pct <= 200.0) or not np.isfinite(rainfall_change_pct):
        raise HTTPException(422, "rainfall_change_pct must be between -100 and 200.")

    d = find_district(district)
    month_clean = (month or "").strip().lower()
    lower_months = [m.lower() for m in months]
    if month_clean not in lower_months:
        raise HTTPException(404, f"Unknown month: {month}")
    m = lower_months.index(month_clean)

    mean = bundle["monthly_rainfall_mean"][d]
    std = bundle["monthly_rainfall_std"][d]
    factor = 1.0 + rainfall_change_pct / 100.0

    # Trailing n-month window ending in selected month
    idx = [(m - n_months + 1 + i) % 12 for i in range(n_months)]
    window = [mean[i] * factor for i in idx]
    sma = float(np.mean(window))
    model = bundle["models"][d]
    pred = float(model.predict([[sma]])[0])

    train = bundle["training_data"][d]
    grid = np.linspace(min(train["sma_rainfall"]), max(train["sma_rainfall"]), 100)
    curve = model.predict(grid.reshape(-1, 1))

    return {
        "district": d,
        "month": months[m],
        "model_name": bundle["model_name"],
        "usual_rainfall_mm": mean[m],
        "rainfall_mm": mean[m] * factor,
        "rainfall_std_mm": std[m],
        "window_months": [months[i][:3] for i in idx],
        "sma_rainfall_mm": sma,
        "predicted_vegetation_index": pred,
        "typical_error_rmse": bundle["district_cv"][d]["cv_rmse"],
        "cv_r2": bundle["district_cv"][d]["cv_r2"],
        "outside_training_range": not (min(train["sma_rainfall"]) <= sma <= max(train["sma_rainfall"])),
        "training": train,
        "curve": {"sma_rainfall": grid.tolist(), "vegetation_index": curve.tolist()},
    }

@app.get("/")
def home():
    return {"message": "Rwanda Rainfall to Vegetation Index API is running"}

@app.get("/info")
def info():
    return get_info_payload()

@app.get("/districts/{district}")
def district_info(district: str):
    return get_district_payload(district)

@app.post("/predict")
def predict(req: PredictRequest):
    return predict_rainfall_payload(req.district, req.rainfall_mm)

@app.get("/predict_month")
def predict_month(district: str, month: str, rainfall_change_pct: float = Query(0, ge=-100, le=200)):
    return predict_month_payload(district, month, rainfall_change_pct)

if __name__ == "__main__":
    uvicorn.run("backend:app", host="localhost", port=8000, reload=False)