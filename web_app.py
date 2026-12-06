import pandas as pd
import streamlit as st

from src.house_price_model import (
    ADDRESS, AREA, BEDROOMS, DENSITY, DIRECTION, DISTRICT, FLOORS, GRDP, LEGAL,
    PROPERTY_TYPE, PROVINCE, ROAD, TARGET, WARD, listing_wards, load_model, model_features, read_listings,
)

PROVINCES = {
    "Hà Nội": 3, "TP Hồ Chí Minh": 7, "Đà Nẵng": 8, "Hải Phòng": 4, "Cần Thơ": 2,
    "Bà Rịa – Vũng Tàu": 0, "Bắc Ninh": 1, "Khánh Hòa": 5, "Lâm Đồng": 6, "Đồng Nai": 9,
}
PROPERTY_TYPES = {"Biệt thự, nhà liền kề": 0, "Nhà mặt tiền": 1, "Nhà trong hẻm": 2}
DIRECTIONS = ["Bắc", "Nam", "Tây", "Tây Bắc", "Tây Nam", "Đông", "Đông Bắc", "Đông Nam"]


@st.cache_resource
def prediction_model():
    return load_model()


@st.cache_data
def listing_reference():
    listings = read_listings()
    locations = listings.assign(**{WARD: listing_wards(listings[ADDRESS])})
    locations = locations[[PROVINCE, DISTRICT, WARD, DENSITY, GRDP]].drop_duplicates()
    regional_prices = listings.groupby([PROVINCE, PROPERTY_TYPE])[TARGET].mean()
    national_prices = listings.groupby(PROPERTY_TYPE)[TARGET].mean()
    return locations, regional_prices, national_prices


locations, regional_prices, national_prices = listing_reference()

st.title("Dự đoán giá nhà tại Việt Nam")

location_columns = st.columns(3)
city = location_columns[0].selectbox("Tỉnh / Thành phố", list(PROVINCES))
province = PROVINCES[city]
city_locations = locations.loc[locations[PROVINCE].eq(province)]
district = location_columns[1].selectbox("Quận / Huyện", sorted(city_locations[DISTRICT].unique()))
district_locations = city_locations.loc[city_locations[DISTRICT].eq(district)]
ward = location_columns[2].selectbox(
    "Phường / Xã", sorted(district_locations[WARD].dropna().unique()),
    index=None, placeholder="Chưa chọn",
    format_func=lambda name: name.title(),
)
location = district_locations.iloc[0]

with st.form("house"):
    property_columns = st.columns(3)
    property_type = PROPERTY_TYPES[property_columns[0].selectbox("Loại nhà", list(PROPERTY_TYPES))]
    direction = property_columns[1].selectbox("Hướng nhà", DIRECTIONS, index=None, placeholder="Chưa rõ")
    legal = int(property_columns[2].selectbox("Có giấy tờ hợp lệ", ["Không", "Có"]) == "Có")

    dimensions = st.columns(4)
    road = dimensions[0].number_input("Đường trước nhà (m)", min_value=0.0, step=0.5)
    floors = dimensions[1].number_input("Số lầu", min_value=1, step=1)
    bedrooms = dimensions[2].number_input("Số phòng ngủ", min_value=0, step=1)
    area = dimensions[3].number_input(
        "Diện tích (m²)", min_value=0.0, step=1.0, help="Ví dụ, nhập 1077 cho một nghìn không trăm bảy mươi bảy mét vuông.",
    )
    submitted = st.form_submit_button("Dự đoán giá")

if submitted:
    if area <= 0:
        st.warning("Nhập diện tích lớn hơn 0.")
    else:
        record = pd.DataFrame([{
            DIRECTION: direction, ROAD: road, PROPERTY_TYPE: property_type, LEGAL: legal,
            FLOORS: floors, BEDROOMS: bedrooms, AREA: area, PROVINCE: province,
            DENSITY: location[DENSITY], GRDP: location[GRDP], DISTRICT: district, WARD: ward,
        }])
        prediction = float(prediction_model().predict(model_features(record))[0])
        st.metric("Giá dự đoán", f"{prediction:,.2f} tỷ đồng")
        with st.expander("Giá rao trung bình của cùng loại nhà trong dữ liệu"):
            st.write(f"Toàn quốc · {national_prices.loc[property_type]:,.2f} tỷ đồng")
            for name in ("Hà Nội", "TP Hồ Chí Minh"):
                st.write(f"{name} · {regional_prices.loc[PROVINCES[name], property_type]:,.2f} tỷ đồng")
