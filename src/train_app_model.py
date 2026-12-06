"""Build the corrected-area CatBoost artifact used by Streamlit."""

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .area_parsing import parse_listing_area, parse_measurement
from .house_price_model import (
    ADDRESS, AREA, CATEGORIES, DATA, MISSING, MODEL_PATH, PROPERTY_TYPE, TARGET, WARD,
    listing_wards, model_features, normalized_address, read_listings,
)

RAW_ID = "Mã tin"
RAW_PRICE = "Giá"
RAW_AREA = "Diện tích"
WIDTH = "Chiều ngang"
LENGTH = "Chiều dài"
TYPES = {"Biệt thự, nhà liền kề": 0, "Nhà mặt tiền": 1, "Nhà trong hẻm": 2}
AREA_KEY = [ADDRESS, PROPERTY_TYPE, AREA]
LISTING_KEY = [*AREA_KEY, TARGET]
SEED = 42


def load_raw_listings():
    raw = pd.concat([
        pd.read_csv(DATA / filename, sep=";", usecols=[
            RAW_ID, RAW_PRICE, RAW_AREA, ADDRESS, PROPERTY_TYPE, WIDTH, LENGTH,
        ], dtype={RAW_ID: "string"})
        for filename in ("data_tonghop.csv", "dataBT_tonghop.csv")
    ], ignore_index=True)
    raw[ADDRESS] = normalized_address(raw[ADDRESS])
    raw[PROPERTY_TYPE] = raw[PROPERTY_TYPE].map(TYPES)
    raw[AREA] = parse_measurement(raw[RAW_AREA], r"m[2²]").round(6)
    price = raw[RAW_PRICE].str.strip().str.extract(r"^(\d+(?:[.,]\d+)?)\s*(tỷ|triệu)\s*(/\s*m[2²])?$")
    number = pd.to_numeric(price[0].str.replace(",", ".", regex=False), errors="coerce")
    raw[TARGET] = (number * np.where(price[1].eq("triệu"), 0.001, 1)
                   * np.where(price[2].notna(), raw[AREA], 1)).round(6)
    return raw


def model_split():
    rows = read_listings()
    rows[ADDRESS] = normalized_address(rows[ADDRESS]).fillna("").replace("", MISSING)
    rows = rows.drop_duplicates().reset_index(drop=True)
    raw = load_raw_listings()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_index, test_index = next(splitter.split(rows, groups=rows[ADDRESS]))
    keys = rows[LISTING_KEY].round({AREA: 6, TARGET: 6}).rename_axis("row_index").reset_index()
    matches = raw.dropna(subset=LISTING_KEY + [RAW_ID])[LISTING_KEY + [RAW_ID]].drop_duplicates()
    links = keys.merge(matches, on=LISTING_KEY, how="inner")
    test_ids = links.loc[links["row_index"].isin(test_index), RAW_ID]
    excluded = links.loc[links[RAW_ID].isin(test_ids), "row_index"]
    train = rows.iloc[train_index].loc[lambda frame: ~frame.index.isin(excluded)]
    test = rows.iloc[test_index]

    # Match area evidence using descriptive fields so the price cannot determine a correction.
    parsed = parse_listing_area(raw[RAW_AREA], raw[WIDTH], raw[LENGTH])
    candidates = raw[AREA_KEY].assign(corrected_area=parsed["area_m2"]).dropna(subset=AREA_KEY)
    grouped = candidates.groupby(AREA_KEY)["corrected_area"]
    corrections = grouped.min().where(grouped.nunique().eq(1)).rename("corrected_area")
    return tuple(
        frame.assign(**{
            AREA: frame[AREA_KEY].round({AREA: 6}).join(corrections, on=AREA_KEY)["corrected_area"].fillna(frame[AREA]),
            WARD: listing_wards(frame[ADDRESS]),
        })
        for frame in (train, test)
    )


def main():
    train, _ = model_split()
    model = CatBoostRegressor(
        depth=6, learning_rate=0.1, iterations=1000, random_seed=SEED,
        thread_count=4, verbose=False, allow_writing_files=False,
    )
    model.fit(model_features(train), train[TARGET], cat_features=CATEGORIES)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(MODEL_PATH))
    print(f"Saved CatBoost trained on {len(train):,} rows to {MODEL_PATH}")


if __name__ == "__main__":
    main()
