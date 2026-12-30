
import time
from pathlib import Path

import pandas as pd
import requests

# Approximate coordinates of each district capital (latitude, longitude)
DISTRICTS = {
    "Colombo": (6.93, 79.85), "Gampaha": (7.09, 79.99), "Kalutara": (6.58, 79.96),
    "Kandy": (7.29, 80.63), "Matale": (7.47, 80.62), "Nuwara Eliya": (6.97, 80.77),
    "Galle": (6.05, 80.22), "Matara": (5.95, 80.54), "Hambantota": (6.12, 81.12),
    "Jaffna": (9.66, 80.02), "Kilinochchi": (9.38, 80.40), "Mannar": (8.98, 79.90),
    "Vavuniya": (8.75, 80.50), "Mullaitivu": (9.27, 80.81), "Batticaloa": (7.72, 81.70),
    "Ampara": (7.30, 81.67), "Trincomalee": (8.59, 81.21), "Kurunegala": (7.49, 80.36),
    "Puttalam": (8.04, 79.83), "Anuradhapura": (8.31, 80.40),
    "Polonnaruwa": (7.94, 81.00), "Badulla": (6.99, 81.06),
    "Monaragala": (6.87, 81.35), "Ratnapura": (6.68, 80.40), "Kegalle": (7.25, 80.35),
}

VARIABLES = [
    "temperature_2m_max", "temperature_2m_min", "relative_humidity_2m_mean",
    "pressure_msl_mean", "cloud_cover_mean", "wind_speed_10m_max",
    "wind_direction_10m_dominant", "precipitation_sum", "shortwave_radiation_sum",
]

URL = "https://archive-api.open-meteo.com/v1/archive"
RAW = Path("data/raw")


def fetch(lat, lon):
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": "2020-01-01", "end_date": "2026-11-30",
        "daily": ",".join(VARIABLES), "timezone": "Asia/Colombo",
    }
    for _ in range(5):
        try:
            response = requests.get(URL, params=params, timeout=180)
        except (requests.ConnectionError, requests.Timeout):
            print("  Network problem, retrying in 30 seconds")
            time.sleep(30)
            continue
        if response.status_code == 429:  # rate limit reached
            print("  Rate limited:", response.text)
            time.sleep(90)
            continue
        response.raise_for_status()
        return pd.DataFrame(response.json()["daily"])
    raise SystemExit("Download failed 5 times. Check your connection and run again.")


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (lat, lon) in DISTRICTS.items():
        path = RAW / f"{name.replace(' ', '_')}.csv"
        if path.exists():
            continue
        print("Downloading", name)
        frame = fetch(lat, lon)
        frame.insert(0, "district", name)
        frame["latitude"], frame["longitude"] = lat, lon
        frame.to_csv(path, index=False)
        time.sleep(25)  # stay within the free per-minute limit

    data = pd.concat([pd.read_csv(p) for p in sorted(RAW.glob("*.csv"))])
    data = data.rename(columns={"time": "date"})
    data.to_csv("data/sri_lanka_daily_weather.csv", index=False)
    print(f"Saved {len(data):,} rows")


if __name__ == "__main__":
    main()