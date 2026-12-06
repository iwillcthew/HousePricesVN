# CatBoost với giá các căn tương đồng

Thử nghiệm thêm trung vị giá rao trên m² từ 3–12 căn cùng loại, có diện tích chênh tối đa hai lần. Thứ tự tra cứu là cùng đường, phường/xã, quận/huyện, rồi tỉnh/thành. Các căn tham chiếu đến từ phần train của từng lượt. Các nhóm cùng địa chỉ hoặc mã tin đã đối chiếu được loại khỏi phép tra.

Chạy từ thư mục gốc với môi trường đã cài requirements của app.

```powershell
.venv\Scripts\python.exe benchmarks/comparable_prices/benchmark.py
```

Kết quả trên cùng tập test 1.950 tin.

| Chỉ số (tỷ đồng) | CatBoost | Thêm giá căn tương đồng |
| --- | ---: | ---: |
| MAE toàn tập | 10,39 | 10,37 |
| RMSE toàn tập | 34,62 | 34,53 |
| MAE nhóm trên 65 tỷ | 62,73 | 64,15 |
| RMSE nhóm trên 65 tỷ | 119,66 | 118,52 |

Ở nhóm trên 65 tỷ, RMSE gộp qua 3 fold tăng từ 101,87 lên 104,00 tỷ đồng. Chỉ 8 tin trong tập test có đủ căn tham chiếu cùng đường.

[Kết quả test](metrics_test.csv) · [Kết quả theo fold](metrics_cv.csv) · [Cấu hình và độ phủ](run.json)
