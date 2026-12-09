from pathlib import Path
import socket
import subprocess
import sys
import time
import altair as alt
from fastapi import HTTPException
import pandas as pd
import requests
import streamlit as st
import backend
from backend import months

BASE_DIR = Path(__file__).resolve().parent
BACKEND_SCRIPT = BASE_DIR / "backend.py"
API_HOST = "127.0.0.1"
API_PORT = 8000
api_url = f"http://{API_HOST}:{API_PORT}"

st.set_page_config(page_title="Rainfall Vegetation Predictor", page_icon="🌿")
st.title("🌿 Rainfall Vegetation Predictor for Rwanda Districts")
st.write("Select a district and a month to check the expected rainfall and the predicted vegetation index (NDVI).")

def _port_open(host: str, port: int, timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False

def _ensure_backend_subprocess() -> bool:
    # Start backend.py as a subprocess once per Streamlit session if not already listening
    if _port_open(API_HOST, API_PORT):
        return True

    proc_key = "backend_subprocess"
    existing = st.session_state.get(proc_key)
    if existing is None or existing.poll() is not None:
        try:
            proc = subprocess.Popen(
                [sys.executable, str(BACKEND_SCRIPT)],
                cwd=str(BASE_DIR),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            st.session_state[proc_key] = proc
        except OSError:
            return False

    deadline = time.time() + 6.0
    while time.time() < deadline:
        if _port_open(API_HOST, API_PORT):
            return True
        time.sleep(0.15)

    return _port_open(API_HOST, API_PORT)

def _call_backend_direct(path: str, params: dict) -> dict:
    # Direct fallback so predictions still work if subprocess/HTTP port is blocked
    try:
        if path == "/info":
            return backend.get_info_payload()
        if path == "/predict_month":
            return backend.predict_month_payload(
                district=params["district"],
                month=params["month"],
                rainfall_change_pct=float(params.get("rainfall_change_pct", 0.0)),
            )
        raise HTTPException(status_code=404, detail=f"Unsupported path: {path}")
    except HTTPException as exc:
        st.error(exc.detail)
        st.stop()

def call_api(path: str, **params) -> dict:
    if _ensure_backend_subprocess():
        try:
            r = requests.get(api_url + path, params=params, timeout=10)
            if r.status_code == 200:
                return r.json()
            st.error(r.json().get("detail", "API error"))
            st.stop()
        except requests.exceptions.RequestException:
            pass

    return _call_backend_direct(path, params)

@st.cache_data
def get_info() -> dict:
    return call_api("/info")

info = get_info()

# Inputs
col1, col2 = st.columns(2)
district = col1.selectbox("District", sorted(info["districts"]), index=None, placeholder="Select")
month = col2.selectbox("Month", months, index=None, placeholder="Select")

if district is None or month is None:
    st.stop()

rain_choices = {
    "Much Drier": -40,
    "Slightly Drier": -20,
    "Normal": 0,
    "Slightly Wetter": 20,
    "Much Wetter": 40,
}
choice = st.select_slider(
    f"How much rain compared with a normal {month}?",
    options=list(rain_choices),
    value="Normal",
    key="rain_choice",
)
change = rain_choices[choice]

# Prediction
with st.spinner("Calculating..."):
    r = call_api("/predict_month", district=district, month=month, rainfall_change_pct=change)

st.subheader(f"{district} in {month}")

m1, m2 = st.columns(2)
m1.metric(
    f"Rainfall in {month}",
    f"{r['rainfall_mm']:.0f} mm",
    f"± {r['rainfall_std_mm']:.0f} mm usual variation",
    delta_color="off",
    delta_arrow="off",
)
m2.metric(
    "Predicted Vegetation Index (NDVI)",
    f"{r['predicted_vegetation_index']:.2f}",
    f"± {r['typical_error_rmse']:.2f} typical error",
    delta_color="off",
    delta_arrow="off",
)

if change != 0:
    st.caption(f"A normal {month} has about {r['usual_rainfall_mm']:.0f} mm of rain. You picked \"{choice}\".")

if r["outside_training_range"]:
    st.warning("This rainfall is more extreme than anything in the 2000–2014 records, so the prediction may be less reliable.")

# Chart
if "show_chart" not in st.session_state:
    st.session_state.show_chart = False

def toggle_chart():
    st.session_state.show_chart = not st.session_state.show_chart


st.button("Hide chart" if st.session_state.show_chart else "Show chart", on_click=toggle_chart)

if st.session_state.show_chart:
    names = ["Past months", "Trend line", "Prediction"]

    history = pd.DataFrame({
        "rain": r["training"]["sma_rainfall"],
        "veg": r["training"]["vegetation_index"],
        "series": names[0],
    })
    fit = pd.DataFrame({
        "rain": r["curve"]["sma_rainfall"],
        "veg": r["curve"]["vegetation_index"],
        "series": names[1],
    })
    you = pd.DataFrame({
        "rain": [r["sma_rainfall_mm"]],
        "veg": [r["predicted_vegetation_index"]],
        "series": names[2],
    })

    x = alt.X("rain:Q", title=f"Average Rainfall over {info['window_months']} months (mm)", scale=alt.Scale(zero=False))
    y = alt.Y("veg:Q", title="Vegetation Index (NDVI)", scale=alt.Scale(zero=False))
    color = alt.Color(
        "series:N",
        title=None,
        sort=names,
        scale=alt.Scale(domain=names, range=["#2ec4b6", "#ff9f1c", "#ff3366"]),
        legend=alt.Legend(orient="bottom"),
    )
    tip = [
        alt.Tooltip("rain:Q", title="Average Rainfall (mm)", format=".1f"),
        alt.Tooltip("veg:Q", title="Vegetation Index (NDVI)", format=".1f"),
    ]

    chart = (
        alt.Chart(history).mark_circle(size=60, opacity=0.7).encode(x, y, color, tooltip=tip)
        + alt.Chart(fit).mark_line(strokeWidth=3, opacity=1).encode(x, y, color)
        + alt.Chart(you).mark_point(
            shape="diamond", size=400, filled=True, opacity=1, stroke="white", strokeWidth=2
        ).encode(x, y, color, tooltip=tip)
    ).properties(width="container", height=380, title=f"How Rainfall Affects Vegetation in {district}")

    st.altair_chart(chart)