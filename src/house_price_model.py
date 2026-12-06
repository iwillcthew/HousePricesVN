"""Shared input preparation for the deployed CatBoost model."""

from pathlib import Path

from catboost import CatBoostRegressor
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODEL_PATH = ROOT / "models" / "catboost_corrected_area.cbm"
ADDRESS = "Địa chỉ"
TARGET = "Giá(Tỷ)"
DIRECTION = "Hướng"
ROAD = "Đường trước nhà(m)"
PROPERTY_TYPE = "Loại BDS"
LEGAL = "Pháp lý"
FLOORS = "Số lầu"
BEDROOMS = "Số phòng ngủ"
AREA = "Diện tích(m2)"
PROVINCE = "Tỉnh/ Thành phố"
DISTRICT = "Quận/ Huyện"
WARD = "Phường/ Xã"
DENSITY = "Mật độ dân số (người/km²)"
GRDP = "GRDP(%)"
MISSING = "__missing__"
CATEGORIES = [PROVINCE, PROPERTY_TYPE, LEGAL, DIRECTION, DISTRICT, WARD]
FEATURES = [DIRECTION, ROAD, PROPERTY_TYPE, LEGAL, FLOORS, BEDROOMS, AREA, PROVINCE, DENSITY, GRDP, DISTRICT, WARD]


def normalized_text(values):
    return (values.astype("string").str.normalize("NFC").str.casefold()
            .str.strip().str.replace(r"\s+", " ", regex=True))


def normalized_address(values):
    return normalized_text(values).str.replace(r"\s*,\s*", ",", regex=True)


def listing_wards(addresses):
    return (normalized_address(addresses).str.rsplit(",", n=3).str[-3]
            .str.extract(r"^(?:phường|xã|thị trấn)\s+(.+)$", expand=False))


def model_features(records):
    features = records[FEATURES].copy()
    for name in (PROVINCE, PROPERTY_TYPE, LEGAL, DIRECTION):
        features[name] = normalized_text(features[name]).replace({"_": MISSING, "": MISSING}).fillna(MISSING)
    district = normalized_text(features[DISTRICT]).replace("", MISSING).fillna(MISSING)
    ward = normalized_text(features[WARD]).replace("", MISSING).fillna(MISSING)
    features[DISTRICT] = features[PROVINCE] + "/" + district
    features[WARD] = features[DISTRICT] + "/" + ward
    return features


def read_listings():
    return pd.read_csv(DATA / "DataCleaned_v1.csv", sep=";").rename(columns={"GDPD(%)": GRDP})


def load_model():
    return CatBoostRegressor().load_model(str(MODEL_PATH))
