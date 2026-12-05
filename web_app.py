import streamlit as st
import numpy as np
import Ulity as ult

st.title('HOUSE PRICE PREDICTION APPLICATION')
vung = st.sidebar.selectbox('Select region',['Việt Nam','Hà Nội','TP Hồ Chí Minh'])
setting = st.sidebar.radio('Select treatment option', [1, 2, 3, 4], format_func=lambda value: f'Alternative {value}')
if vung == 'Việt Nam':
    model = 'CatBoost Regression'
elif vung == 'Hà Nội' and setting != 2:
    model = 'XGBoost Regression'
else:
    model = 'Random Forest Regression'
st.sidebar.selectbox('Regression model', [model])
button = st.sidebar.button('Prediction')

col1, col2, col3 = st.columns(3)
with col1:
    loaibds = st.selectbox('Type of real estate',['Nhà liền kề, biệt thự','Nhà mặt tiền','Nhà trong hẻm'])#Loại bất động sản'
    loaibds_value = ['Nhà liền kề, biệt thự', 'Nhà mặt tiền', 'Nhà trong hẻm'].index(loaibds)
with col2:
    huong = st.selectbox('The direction of the house',['Bắc','Nam','Tây','Tây Bắc','Tây Nam','Đông','Đông Bắc','Đông Nam'])
    huong_value = ['Bắc','Nam','Tây','Tây Bắc','Tây Nam','Đông','Đông Bắc','Đông Nam'].index(huong)
with col3:
    phaply = st.selectbox('Juridical',['Không','Có'])
    phaply_value=['Không','Có'].index(phaply)

province_codes = {
    'Bà Rịa – Vũng Tàu': 0, 'Bắc Ninh': 1, 'Cần Thơ': 2, 'Hà Nội': 3,
    'Hải Phòng': 4, 'Khánh Hòa': 5, 'Lâm Đồng': 6, 'TP Hồ Chí Minh': 7,
    'Đà Nẵng': 8, 'Đồng Nai': 9,
}

diachi1, diachi2=st.columns(2)
diachi3,diachi4=st.columns(2)
with diachi1:
    cities = list(ult.city_districts) if vung == 'Việt Nam' else [vung]
    tinhthanhpho = st.selectbox('Province/City', cities)
    tinhthanhpho_value = province_codes[tinhthanhpho]

if tinhthanhpho in ult.city_districts:
    with diachi2:
        quanhuyen = st.selectbox('District', list(ult.city_districts[tinhthanhpho].keys()))

if quanhuyen in ult.city_districts[tinhthanhpho]:
    with diachi3:
        xaphuong = st.selectbox('Wards', ult.city_districts[tinhthanhpho][quanhuyen])
with diachi4:diachi = st.text_input('Street')

col4,col5 = st.columns(2)
with col4:
    matdodanso=ult.Find_Density(quanhuyen,tinhthanhpho)
    st.number_input('Population density (dataset value)', value=matdodanso, disabled=True)
with col5:
    gdp=ult.Find_GDPD(tinhthanhpho)
    st.number_input('GRDP (%)', value=gdp, disabled=True)
col6, col7, col8,col9 = st.columns(4)
with col6:
    dgtrcnha=st.number_input('Road in front of house(m)',step=1)
with col7:
    solau=st.number_input('Number of floors',step=1)
with col8:
    sophgngu=st.number_input('Number of bedroom',step=1)
with col9:
    dientich=st.number_input('Acreage/Area(m2)',step=1)

if button:
    if dientich <= 0 or solau <= 0:
        st.warning('Enter a positive area and number of floors.')
    elif matdodanso is None or gdp is None:
        st.warning('Population density or GRDP is unavailable for this location.')
    else:
        record = [dgtrcnha, loaibds_value, phaply_value, solau, sophgngu, dientich,
                  tinhthanhpho_value, matdodanso, gdp]
        if setting != 1:
            # Regional settings 3 and 4 include '_' between Tây Nam and Đông.
            if vung != 'Việt Nam' and setting in (3, 4) and huong_value >= 5:
                huong_value += 1
            record.insert(0, huong_value)
        predict = ult.Prediction(np.array([record]), vung, setting)
        ult.Show_answer(predict,loaibds_value)
