"""Test one comparable-listing price feature on the app's corrected-area CatBoost."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src.house_price_model import (
    ADDRESS, AREA, CATEGORIES, DISTRICT, MISSING, PROPERTY_TYPE, PROVINCE, TARGET, WARD,
    load_model, model_features, normalized_address, normalized_text, read_listings,
)
from src.train_app_model import LISTING_KEY, RAW_ID, SEED, load_raw_listings, model_split

FEATURE = "comparable_median_billion_vnd_per_m2"
MIN_AREA = 10.0
MIN_NEIGHBORS = 3
MAX_NEIGHBORS = 12
MAX_LOG_AREA_DISTANCE = np.log(2)
HIGH_PRICE = 65.0
TIERS = (
    ("street", (PROVINCE, PROPERTY_TYPE, DISTRICT, WARD, "street")),
    ("ward", (PROVINCE, PROPERTY_TYPE, DISTRICT, WARD)),
    ("district", (PROVINCE, PROPERTY_TYPE, DISTRICT)),
    ("province", (PROVINCE, PROPERTY_TYPE)),
)


def listing_components(records):
    clean = read_listings()
    clean[ADDRESS] = normalized_address(clean[ADDRESS]).fillna("").replace("", MISSING)
    clean = clean.drop_duplicates().reset_index(drop=True)
    keys = clean.loc[records.index, LISTING_KEY].round({AREA: 6, TARGET: 6})
    keys = keys.rename_axis("row_index").reset_index()
    raw = load_raw_listings().dropna(subset=LISTING_KEY + [RAW_ID])
    links = keys.merge(raw[LISTING_KEY + [RAW_ID]].drop_duplicates(), on=LISTING_KEY, how="inner")

    parent = {index: index for index in records.index}

    def root(index):
        while index != parent[index]:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    address_groups = records.groupby(ADDRESS, sort=False).groups.values()
    linked_groups = links.groupby(RAW_ID, sort=False)["row_index"].unique()
    for group in (*address_groups, *linked_groups):
        anchor = group[0]
        for index in group[1:]:
            parent[root(index)] = root(anchor)
    return pd.Series([root(index) for index in records.index], index=records.index)


def market_keys(records, components):
    result = records[[ADDRESS, AREA, PROVINCE, PROPERTY_TYPE, DISTRICT, WARD]].copy()
    for column in (DISTRICT, WARD):
        result[column] = normalized_text(result[column]).replace("", pd.NA)
    first = result[ADDRESS].str.split(",", n=1).str[0]
    result["street"] = (
        first.str.extract(r"(?:^|\s)((?:đường|phố|quốc lộ|tỉnh lộ|đại lộ)\s+\S.*)$", expand=False)
        .str.replace(r"^(?:đường|phố)\s+", "", regex=True)
    )
    result["component"] = components.loc[records.index]
    result["log_area"] = np.log(result[AREA].where(result[AREA].ge(MIN_AREA)))
    return result


def comparable_prices(fit, query, components):
    reference = market_keys(fit, components)
    reference["unit_price"] = fit[TARGET] / reference[AREA]
    reference = reference.loc[reference["log_area"].notna() & reference["unit_price"].gt(0)].reset_index(drop=True)
    lookups = {tier: reference.groupby(list(keys), sort=False).indices for tier, keys in TIERS}
    log_areas = reference["log_area"].to_numpy()
    unit_prices = reference["unit_price"].to_numpy()
    groups = reference["component"].to_numpy()
    fields = [PROVINCE, PROPERTY_TYPE, DISTRICT, WARD, "street", "component", "log_area"]
    query_keys = market_keys(query, components)
    audit = []
    for values in query_keys[fields].itertuples(index=False, name=None):
        record = dict(zip(fields, values))
        selected = (np.nan, "none", 0)
        if np.isfinite(record["log_area"]):
            for tier, keys in TIERS:
                key = tuple(record[column] for column in keys)
                if any(pd.isna(value) for value in key):
                    continue
                indices = lookups[tier].get(key)
                if indices is None:
                    continue
                distances = np.abs(log_areas[indices] - record["log_area"])
                valid = (groups[indices] != record["component"]) & (distances <= MAX_LOG_AREA_DISTANCE)
                candidates = indices[valid][np.argsort(distances[valid], kind="stable")]
                if len(candidates) < MIN_NEIGHBORS:
                    continue
                _, first_per_group = np.unique(groups[candidates], return_index=True)
                neighbors = candidates[np.sort(first_per_group)[:MAX_NEIGHBORS]]
                if len(neighbors) >= MIN_NEIGHBORS:
                    selected = (float(np.median(unit_prices[neighbors])), tier, len(neighbors))
                    break
        audit.append(selected)
    return pd.DataFrame(audit, columns=[FEATURE, "match_scope", "comparable_count"], index=query.index)


def fit_catboost(train, test, y):
    model = CatBoostRegressor(depth=6, learning_rate=0.1, iterations=1000, random_seed=SEED,
                              thread_count=4, verbose=False, allow_writing_files=False)
    model.fit(train, y, cat_features=CATEGORIES)
    return model.predict(test)


def run_split(train, test, components, *, packaged_baseline=False):
    x_train, x_test = (model_features(frame) for frame in (train, test))
    fit_comps = comparable_prices(train, train, components)
    test_comps = comparable_prices(train, test, components)
    print(f"{len(train)} train / {len(test)} eval; "
          f"comparable price available for {fit_comps[FEATURE].notna().sum()} train and "
          f"{test_comps[FEATURE].notna().sum()} eval rows.", flush=True)
    baseline = (load_model().predict(x_test) if packaged_baseline
                else fit_catboost(x_train, x_test, train[TARGET]))
    enhanced = fit_catboost(
        x_train.join(fit_comps[FEATURE]), x_test.join(test_comps[FEATURE]), train[TARGET],
    )
    return baseline, enhanced, test_comps


def scores(partition, actual, baseline, enhanced, audit):
    rows = []
    for segment, mask in (("all", np.ones(len(actual), dtype=bool)), ("price_gt_65", actual > HIGH_PRICE),
                          ("price_le_65", actual <= HIGH_PRICE)):
        if not mask.any():
            continue
        coverage = audit[FEATURE].notna().to_numpy()[mask].sum()
        for model, prediction in (("CatBoost", baseline), ("CatBoost + comparable prices", enhanced)):
            y, pred = actual[mask], prediction[mask]
            rows.append({
                "partition": partition, "model": model, "segment": segment, "rows": len(y),
                "mae": mean_absolute_error(y, pred), "rmse": mean_squared_error(y, pred) ** .5,
                "r2": r2_score(y, pred), "mean_error": (pred - y).mean(),
                "comparable_coverage_rows": int(coverage),
            })
    return rows


def main():
    train, test = model_split()
    assert (len(train), len(test)) == (7323, 1950)
    components = listing_components(pd.concat([train, test]))
    assert not set(components.loc[train.index]) & set(components.loc[test.index])
    base, enhanced, audit = run_split(train, test, components, packaged_baseline=True)
    test_scores = pd.DataFrame(scores("test", test[TARGET].to_numpy(), base, enhanced, audit))
    expected = test_scores.query("model == 'CatBoost' and segment == 'all'").iloc[0]
    np.testing.assert_allclose(expected[["mae", "rmse", "r2"]].astype(float),
                               [10.393967, 34.623318, 0.526524], atol=5e-7, rtol=0)
    test_scores.to_csv(HERE / "metrics_test.csv", index=False, float_format="%.8f")
    audit.assign(actual=test[TARGET], catboost=base, catboost_with_comparables=enhanced).to_csv(
        HERE / "test_predictions.csv", index_label="clean_row_index", float_format="%.8f",
    )
    print(test_scores.to_string(index=False, float_format="%.4f"), flush=True)
    print(audit.groupby("match_scope").size().to_dict(), flush=True)

    splits = list(GroupKFold(3).split(train, groups=components.loc[train.index]))
    pooled_base, pooled_enhanced = np.empty(len(train)), np.empty(len(train))
    audits, cv_scores = [], []
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(run_split, train.iloc[fit], train.iloc[eval_], components) for fit, eval_ in splits]
        for fold, ((_, eval_), job) in enumerate(zip(splits, jobs), 1):
            base, enhanced, audit = job.result()
            pooled_base[eval_], pooled_enhanced[eval_] = base, enhanced
            audits.append(audit)
            cv_scores.extend(scores(f"fold_{fold}", train.iloc[eval_][TARGET].to_numpy(), base, enhanced, audit))
    cv_scores.extend(scores("pooled_cv", train[TARGET].to_numpy(), pooled_base, pooled_enhanced,
                            pd.concat(audits).reindex(train.index)))
    cv = pd.DataFrame(cv_scores)
    cv.to_csv(HERE / "metrics_cv.csv", index=False, float_format="%.8f")
    print(cv[cv["partition"].eq("pooled_cv")].to_string(index=False, float_format="%.4f"))
    metadata = {
        "seed": SEED, "train_rows": len(train), "test_rows": len(test),
        "price_threshold_billion_vnd": HIGH_PRICE, "minimum_area_m2": MIN_AREA,
        "maximum_area_ratio": float(np.exp(MAX_LOG_AREA_DISTANCE)),
        "min_comparables": MIN_NEIGHBORS, "max_comparables": MAX_NEIGHBORS,
        "test_comparable_scopes": pd.read_csv(HERE / "test_predictions.csv")["match_scope"].value_counts().to_dict(),
    }
    (HERE / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
