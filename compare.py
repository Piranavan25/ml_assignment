from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.base import clone
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from train import build_features


def main():
    raw = pd.read_csv("data/sri_lanka_daily_weather.csv", parse_dates=["date"])
    data = build_features(raw).dropna()
    bundle = joblib.load("model.joblib")
    features = bundle["features"]
    data["district"] = pd.Categorical(data["district"], categories=bundle["districts"])
    numeric = [c for c in features if c != "district"]

    def prepared(estimator):
        columns = make_column_transformer(
            (make_pipeline(SimpleImputer(), StandardScaler()), numeric),
            (OneHotEncoder(), ["district"]))
        return make_pipeline(columns, estimator)

    models = {
        "Linear Regression": prepared(LinearRegression()),
        "Decision Tree": prepared(DecisionTreeRegressor(max_depth=8, random_state=42)),
        "Random Forest": prepared(RandomForestRegressor(
            n_estimators=200, min_samples_leaf=10, max_features=0.5,
            n_jobs=-1, random_state=42)),
        "CatBoost": CatBoostRegressor(
            iterations=600, learning_rate=0.03, depth=6, random_seed=42,
            cat_features=["district"], verbose=False, allow_writing_files=False),
        "LightGBM (tuned)": clone(bundle["model"]),
    }

    year = data["target_date"].dt.year
    splits = {"validation_2025": (data[year <= 2024], data[year == 2025]),
              "test_2026": (data[year <= 2025], data[year == 2026])}

    rows = []
    for split, (train, test) in splits.items():
        predictions = {"Same as today": test["solar"]}
        for name, model in models.items():
            print("Training", name, "for", split)
            model.fit(train[features], train["target"])
            predictions[name] = model.predict(test[features])
        for name, predicted in predictions.items():
            rows.append({
                "split": split, "model": name,
                "MAE": mean_absolute_error(test["target"], predicted),
                "RMSE": mean_squared_error(test["target"], predicted) ** 0.5,
                "R2": r2_score(test["target"], predicted)})

    results = pd.DataFrame(rows).round(3)
    Path("results").mkdir(exist_ok=True)
    results.to_csv("results/comparison.csv", index=False)
    print(results.to_string(index=False))

    test_results = results[results["split"] == "test_2026"].sort_values("MAE", ascending=False)
    plt.figure(figsize=(8, 4))
    bars = plt.barh(test_results["model"], test_results["MAE"])
    plt.bar_label(bars, fmt="%.3f", padding=3)
    plt.xlabel("Test MAE, kWh/m² (lower is better)")
    plt.title("Model comparison on 2026")
    plt.margins(x=0.1)
    plt.tight_layout()
    plt.savefig("results/comparison.png", dpi=200)


if __name__ == "__main__":
    main()