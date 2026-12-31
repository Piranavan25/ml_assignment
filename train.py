import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_features(data):
    """Each row uses data up to 'date'; the target is the following day."""
    data = data.sort_values(["district", "date"]).reset_index(drop=True)
    data["solar"] = data.pop("shortwave_radiation_sum") / 3.6  # MJ/m2 -> kWh/m2
    angle = np.radians(data.pop("wind_direction_10m_dominant"))
    data["wind_sin"], data["wind_cos"] = np.sin(angle), np.cos(angle)
    season = 2 * np.pi * data["date"].dt.dayofyear / 365.25
    data["season_sin"], data["season_cos"] = np.sin(season), np.cos(season)

    groups = data.groupby("district")
    for column in ["solar", "precipitation_sum", "cloud_cover_mean"]:
        for lag in (1, 2, 6):
            data[f"{column}_lag{lag}"] = groups[column].shift(lag)
        for window in (7, 30):
            data[f"{column}_mean{window}"] = groups[column].transform(
                lambda s: s.rolling(window).mean())
    data["target"] = groups["solar"].shift(-1)
    data["target_date"] = data["date"] + pd.Timedelta(days=1)
    return data


def report(name, actual, predicted):
    print(f"{name:<20} MAE {mean_absolute_error(actual, predicted):.3f}  "
          f"RMSE {mean_squared_error(actual, predicted) ** 0.5:.3f}  "
          f"R2 {r2_score(actual, predicted):.3f}")


def main():
    raw = pd.read_csv("data/sri_lanka_daily_weather.csv", parse_dates=["date"])
    data = build_features(raw).dropna()
    data["district"] = data["district"].astype("category")
    features = [c for c in data.columns if c not in ("date", "target", "target_date")]

    # Split by time: train to 2024, validate on 2025, test on 2026
    year = data["target_date"].dt.year
    train, valid, test = data[year <= 2024], data[year == 2025], data[year == 2026]

    # Tune on the validation year only
    rng = np.random.default_rng(42)
    best = None
    for trial in range(25):
        params = {
            "learning_rate": float(rng.choice([0.01, 0.03, 0.05])),
            "num_leaves": int(rng.choice([15, 31, 63])),
            "min_child_samples": int(rng.choice([20, 50, 100, 200])),
            "colsample_bytree": float(rng.choice([0.7, 0.85, 1.0])),
            "reg_lambda": float(rng.choice([0, 1, 5])),
        }
        model = lgb.LGBMRegressor(n_estimators=3000, random_state=42,
                                  verbosity=-1, **params)
        model.fit(train[features], train["target"],
                  eval_set=[(valid[features], valid["target"])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
        score = mean_absolute_error(valid["target"], model.predict(valid[features]))
        if best is None or score < best[0]:
            best = (score, params, model.best_iteration_ or 3000)
            print(f"trial {trial + 1}: validation MAE {score:.3f}")
    _, params, rounds = best
    print("Best settings:", params, "trees:", rounds)

    # Refit on 2020-2025, then score once on 2026
    full = pd.concat([train, valid])
    model = lgb.LGBMRegressor(n_estimators=rounds, random_state=42,
                              verbosity=-1, **params)
    model.fit(full[features], full["target"])

    numeric = [c for c in features if c != "district"]
    linear = make_pipeline(
        make_column_transformer(
            (make_pipeline(SimpleImputer(), StandardScaler()), numeric),
            (OneHotEncoder(), ["district"])),
        LinearRegression())
    linear.fit(full[features], full["target"])

    print("\nTest results (2026)")
    report("Same as today", test["target"], test["solar"])
    report("Linear regression", test["target"], linear.predict(test[features]))
    report("LightGBM", test["target"], model.predict(test[features]))

    joblib.dump({"model": model, "features": features,
                 "districts": list(data["district"].cat.categories)}, "model.joblib")
    print("Saved model.joblib")


if __name__ == "__main__":
    main()