# Dự đoán giá nhà tại Việt Nam

Dự án huấn luyện và đánh giá mô hình hồi quy dự đoán giá nhà theo đơn vị tỷ đồng. Repo có dữ liệu và tập train/test cho ba phạm vi gồm toàn quốc, Hà Nội và TP.HCM, cùng ứng dụng Streamlit để thử dự đoán.

## Cài đặt

Dùng Python 3.11. Chạy các lệnh sau từ thư mục gốc của repo trong PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Chạy thí nghiệm

Chạy lưới siêu tham số 5 fold trong notebook trên ba tập và bốn phương án xử lý hướng nhà. CSV lưu siêu tham số được chọn, điểm cross-validation và các chỉ số trên tập test. Theil–Sen dùng một lần huấn luyện với cấu hình của notebook.

```powershell
.venv\Scripts\python.exe src/run_grid_search.py --out results/metrics_grid_rerun.csv
```

Dùng `--region all hn sg` và `--setting 1 2 3 4` để chọn phạm vi và phương án. Ví dụ, thêm `--region hn --setting 2` để chạy riêng Hà Nội với phương án 2. Mặc định trình chạy dùng 12 tiến trình. Có thể giảm bằng `--workers 4` nếu máy có ít lõi CPU.

```powershell
.venv\Scripts\python.exe src/run_experiments.py --mode saved --shap
.venv\Scripts\python.exe src/run_experiments.py --mode train
```

Hai lệnh trên lần lượt đánh giá mô hình trong `models/` và huấn luyện lại CatBoost, XGBoost và Random Forest với siêu tham số cố định. Kết quả gồm MAE, RMSE, MAPE (%), R² và bảng SHAP của CatBoost toàn quốc.

### Kết quả grid search ở phương án 2

| Tập dữ liệu | Mô hình | R² | RMSE (tỷ đồng) |
| --- | --- | ---: | ---: |
| Toàn quốc | CatBoost | 0,514 | 17,538 |
| Hà Nội | XGBoost | 0,635 | 18,527 |
| TP.HCM | Random Forest | 0,678 | 20,741 |

Xem [toàn bộ kết quả grid search](results/metrics_grid.csv) và [bảng SHAP](results/shap_saved.csv).

Kết quả SVR toàn quốc dùng lại ma trận RBF giữa các giá trị `C` trong cùng fold để giảm thời gian tính. Điểm cross-validation và dự đoán của cấu hình được chọn đã được kiểm tra bằng kernel gốc của SVR.

## Notebook và dữ liệu

- `src/MegerData+Clean.ipynb` làm sạch dữ liệu từ các CSV đi kèm và xuất `results/DataCleaned_regenerated.csv`.
- `src/Models.ipynb` chạy một phạm vi và một phương án. Chọn kernel Python trong `.venv`, chỉnh `region`, `setting` và đặt `RUN_GRID_SEARCH = True` để chạy lưới.
- `data/` chứa dữ liệu đầu vào và các tập cố định dùng để đối chiếu. `models/` chứa mô hình và bộ chuẩn hóa cho chế độ dự đoán.

Phương án 2 lấy mẫu hướng nhà theo phân bố của tập test để duy trì khả năng đối chiếu kết quả. Trên các tập đi kèm, phương án 3 và 4 tạo dữ liệu đầu vào giống nhau vì giá trị thiếu được lưu dưới dạng ký tự `_`.

## Ứng dụng dự đoán

```powershell
.venv\Scripts\python.exe -m streamlit run web_app.py
```

Mở địa chỉ Streamlit hiển thị trong terminal, chọn phạm vi và điền thông tin căn nhà. Các thí nghiệm và ứng dụng dùng dữ liệu đi kèm. `src/main.py` là công cụ thu thập dữ liệu riêng cho các trang tin có thể truy cập công khai.
