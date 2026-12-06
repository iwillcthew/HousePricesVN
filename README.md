# Dự đoán giá nhà tại Việt Nam

Ứng dụng Streamlit ước tính giá nhà theo đơn vị tỷ đồng. Mô hình CatBoost dùng loại nhà, hướng, giấy tờ, diện tích, số lầu, số phòng ngủ và vị trí trong dữ liệu đi kèm.

## Cài đặt và chạy

Dùng Python 3.11 và chạy các lệnh sau từ thư mục gốc của repo trong PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run web_app.py
```

Mở địa chỉ Streamlit hiển thị trong terminal. Chọn tỉnh/thành, quận/huyện và phường/xã nếu biết, rồi nhập thông tin căn nhà. Diện tích nhập theo mét vuông. Ví dụ, nhập `1077` cho một nghìn không trăm bảy mươi bảy mét vuông.

## Mô hình và dữ liệu

App nạp mô hình đã huấn luyện từ `models/catboost_corrected_area.cbm`. Mô hình đạt MAE 10,39 tỷ đồng, RMSE 34,62 tỷ đồng và R² 0,527 trên 1.950 dòng test tách theo nhóm địa chỉ.

Huấn luyện lại mô hình từ dữ liệu đi kèm bằng lệnh sau.

```powershell
.venv\Scripts\python.exe -m src.train_app_model
```

Bộ đọc diện tích dùng chiều ngang và chiều dài để kiểm tra các dấu chấm mơ hồ trong tin gốc. App chỉ cần diện tích đã biết theo mét vuông. Quy trình huấn luyện tách tập test theo địa chỉ và lọc các mã tin có thể trùng giữa train và test.

- `src/MegerData+Clean.ipynb` làm sạch dữ liệu thô và xuất `results/DataCleaned_regenerated.csv`.
- `src/main.py` thu thập thông tin từ các trang tin có thể truy cập công khai.
