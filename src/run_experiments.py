"""Evaluate the published artifacts or retrain the three headline regressors."""

import argparse
from pathlib import Path

from catboost import CatBoostRegressor, Pool
from joblib import load
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
SPLITS = {"all": "", "hn": "HN", "sg": "SG"}
ARTIFACTS = {"all": "catboost_all", "hn": "xgboost_hn", "sg": "randomforest_sg"}
TARGET = "Giá(Tỷ)"
DIRECTION = "Hướng"
SEED = 42


def read_split(region):
    suffix = SPLITS[region]
    return (
        pd.read_csv(DATA / f"Train{suffix}_set_v1.csv"),
        pd.read_csv(DATA / f"Test{suffix}_set_v1.csv"),
    )


def prepare_features(setting, train, test, seed=SEED):
    x_train = train.drop(columns=[TARGET, "Quận/ Huyện"])
    x_test = test.drop(columns=[TARGET, "Quận/ Huyện"])
    if setting == 1:
        return x_train.drop(columns=DIRECTION), x_test.drop(columns=DIRECTION)

    if setting == 2:
        rng = np.random.default_rng(seed)
        distribution = x_test[DIRECTION].value_counts(normalize=True)
        directions = rng.choice(distribution.index, size=len(x_train), p=distribution.to_numpy())
        x_train[DIRECTION] = rng.choice(directions, size=len(x_train))
    elif setting == 3:
        rng = np.random.default_rng(seed)
        directions = rng.choice(x_test[DIRECTION].dropna(), size=len(x_train))
        x_train[DIRECTION] = x_train[DIRECTION].fillna(pd.Series(directions, index=x_train.index))
    elif setting == 4:
        direction = x_train[DIRECTION].mode().iloc[0]
        x_train[DIRECTION] = x_train[DIRECTION].fillna(direction)
        x_test[DIRECTION] = x_test[DIRECTION].fillna(direction)
    else:
        raise ValueError("Setting must be between 1 and 4.")

    # Match the released notebook, where '_' is a category rather than a CSV null.
    encoder = LabelEncoder().fit(pd.concat([x_train[DIRECTION], x_test[DIRECTION]]))
    x_train[DIRECTION] = encoder.transform(x_train[DIRECTION])
    x_test[DIRECTION] = encoder.transform(x_test[DIRECTION])
    return x_train, x_test


def make_regressor(region, seed):
    if region == "all":
        return CatBoostRegressor(depth=8, learning_rate=0.1, verbose=False,
                                 allow_writing_files=False, thread_count=4, random_seed=seed)
    if region == "hn":
        return XGBRegressor(max_depth=3, n_estimators=300, learning_rate=0.3,
                            n_jobs=4, random_state=seed)
    return RandomForestRegressor(n_estimators=200, n_jobs=4, random_state=seed)


def run_experiments(mode, regions, settings, seed=SEED, explain=False):
    results = []
    importance = []
    for region in regions:
        train, test = read_split(region)
        for setting in settings:
            print(f"{mode} {region} setting {setting}", flush=True)
            x_train, x_test = prepare_features(setting, train, test, seed)
            if mode == "saved":
                artifact = f"{ARTIFACTS[region]}_{setting}.pkl"
                model = load(MODELS / artifact)
            else:
                artifact = ""
                model = make_regressor(region, seed)

            if mode == "saved" and region == "all":
                scaler = load(MODELS / f"scaler{1 if setting == 1 else 2}.pkl")
                # The CSV calls the GRDP column GRDP(%); the scaler calls it GDPD(%).
                x_eval = scaler.transform(x_test.rename(columns={"GRDP(%)": "GDPD(%)"}))
            else:
                scaler = StandardScaler().fit(x_train)
                x_eval = scaler.transform(x_test)
            if mode == "train":
                model.fit(scaler.transform(x_train), train[TARGET])

            y_test, prediction = test[TARGET], model.predict(x_eval)
            results.append({
                "mode": mode, "region": region, "setting": setting,
                "model": type(model).__name__, "artifact": artifact,
                "train_rows": len(train), "test_rows": len(test), "seed": seed,
                "mae": mean_absolute_error(y_test, prediction),
                "rmse": np.sqrt(mean_squared_error(y_test, prediction)),
                "mape_pct": 100 * mean_absolute_percentage_error(y_test, prediction),
                "r2": r2_score(y_test, prediction),
            })
            if explain and region == "all" and setting == 2:
                shap_values = model.get_feature_importance(Pool(x_eval), type="ShapValues", thread_count=4)
                importance = pd.DataFrame({
                    "feature": x_test.columns,
                    "mean_abs_shap": np.abs(shap_values[:, :-1]).mean(axis=0),
                }).sort_values("mean_abs_shap", ascending=False)
    return pd.DataFrame(results), pd.DataFrame(importance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["saved", "train"], default="saved")
    parser.add_argument("--region", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--setting", nargs="+", type=int, choices=range(1, 5), default=list(range(1, 5)))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--shap", action="store_true", help="Compute CatBoost SHAP importance for setting 2.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    results, importance = run_experiments(args.mode, args.region, args.setting, args.seed, args.shap)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out_dir / f"metrics_{args.mode}.csv", index=False)
    if not importance.empty:
        importance.to_csv(args.out_dir / f"shap_{args.mode}.csv", index=False)
    print(results.drop(columns=["mode", "artifact", "seed"]).to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
