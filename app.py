
import joblib
import pandas as pd
import requests
import streamlit as st

from collect_data import DISTRICTS, VARIABLES
from train import build_features

LABELS = {
    "temperature_2m_max": "Max temperature (°C)",
    "temperature_2m_min": "Min temperature (°C)",
    "relative_humidity_2m_mean": "Mean humidity (%)",
    "pressure_msl_mean": "Sea level pressure (hPa)",
    "cloud_cover_mean": "Mean cloud cover (%)",
    "wind_speed_10m_max": "Max wind speed (km/h)",
    "wind_direction_10m_dominant": "Wind direction (degrees)",
    "precipitation_sum": "Rainfall (mm)",
    "shortwave_radiation_sum": "Solar radiation (MJ/m²)",
}


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


@st.cache_data
def load_saved():
    return pd.read_csv("data/sri_lanka_daily_weather.csv", parse_dates=["date"])


@st.cache_data(ttl=3600)
def load_live(district):
    lat, lon = DISTRICTS[district]
    response = requests.get("https://api.open-meteo.com/v1/forecast", timeout=60, params={
        "latitude": lat, "longitude": lon, "daily": ",".join(VARIABLES),
        "past_days": 40, "forecast_days": 1, "timezone": "Asia/Colombo"})
    response.raise_for_status()
    frame = pd.DataFrame(response.json()["daily"]).rename(columns={"time": "date"})
    frame["date"] = pd.to_datetime(frame["date"])
    frame["district"], frame["latitude"], frame["longitude"] = district, lat, lon
    return frame


st.title("☀️ Solar Tomorrow: Sri Lanka")
bundle, saved = load_model(), load_saved()

district = st.selectbox("District", sorted(DISTRICTS))
size = st.number_input("Rooftop system size (kW)", 0.5, 100.0, 3.0, 0.5)
source = st.radio("Weather data", ["Live (needs internet)", "Saved dataset"], horizontal=True)

history = saved[saved["district"] == district].sort_values("date")
if source.startswith("Live"):
    try:
        recent = load_live(district)
    except requests.RequestException:
        st.error("Could not get live data. Choose 'Saved dataset'.")
        st.stop()
else:
    day = st.date_input("Treat this date as today", history["date"].max().date(),
                        history["date"].iloc[30].date(), history["date"].max().date())
    recent = history[history["date"] <= pd.Timestamp(day)].tail(40)

recent = recent.copy().reset_index(drop=True)
today = recent["date"].iloc[-1]

st.subheader(f"Weather on {today:%d %b %Y} (you can change these)")
columns = st.columns(3)
for i, name in enumerate(VARIABLES):
    value = columns[i % 3].number_input(
        LABELS[name], value=float(recent[name].iloc[-1]),
        key=f"{name}-{district}-{today.date()}-{source}")
    recent.loc[recent.index[-1], name] = value

if st.button("Predict tomorrow", type="primary"):
    row = build_features(recent).tail(1).copy()
    row["district"] = pd.Categorical(row["district"], categories=bundle["districts"])
    if row[bundle["features"]].isna().any(axis=None):
        st.error("Some recent weather values are missing, so no prediction was made.")
        st.stop()
    solar = float(bundle["model"].predict(row[bundle["features"]])[0])

    tomorrow = today + pd.Timedelta(days=1)
    usual = history[history["date"].dt.month == tomorrow.month][
        "shortwave_radiation_sum"].mean() / 3.6
    units = size * solar * 0.75  # 0.75 = assumed system losses

    left, right = st.columns(2)
    left.metric("Sunlight (kWh/m²)", f"{solar:.2f}", f"{solar - usual:+.2f} vs usual")
    right.metric("Estimated output (units)", f"{units:.1f}")
    if solar >= usual:
        st.success("Sunnier than usual: a good day to run the pump or washing machine.")
    else:
        st.warning("Less sun than usual: delay heavy appliances if you can.")

    actual = history[history["date"] == tomorrow]
    if source == "Saved dataset" and not actual.empty:
        st.info(f"Actual value: {actual['shortwave_radiation_sum'].iloc[0] / 3.6:.2f} kWh/m²")
    st.caption("Estimate only, from modelled weather data (Weather data by Open-Meteo.com).")