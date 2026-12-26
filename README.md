# Lab5 : Face mark detection

**Nguyễn Quang Đông · MSSV 24520310 · CS406 – Xử lý ảnh**

Bài thực hành dùng YOLO26s để định vị từng khuôn mặt và phân biệt hai lớp `with_mask` (đeo khẩu trang đúng cách) và `without_mask` (không đeo khẩu trang).

## Xem bài ngay

1. Đọc [báo cáo PDF 9 trang](output/pdf/Lab5_24520310_NguyenQuangDong.pdf).
2. Mở [mã và kết quả của cả ba notebook](output/Lab5_24520310_Notebooks.html) bằng trình duyệt. Bản HTML lưu sẵn bảng số liệu, biểu đồ, ảnh và video. Có thể xem ngoại tuyến.
3. Để xem từng ô trong Jupyter hoặc VS Code, mở các tệp `.ipynb` bên dưới. **Không cần bấm Run All.** Nếu trình xem chặn phát video nhúng, dùng bản HTML.

| Notebook | Nội dung | Vị trí nên xem |
| --- | --- | --- |
| [01 · Chuẩn bị dữ liệu](notebooks/01_data_preparation_v2.ipynb) | Kiểm tra ảnh, làm sạch nhãn Pascal VOC và xuất nhãn YOLO | Mục 7 chia tập, mục 11 kiểm tra lại khung bao |
| [02 · Huấn luyện và thử nghiệm](notebooks/02_training_and_experiments.ipynb) | So sánh ảnh gốc (Baseline) và ảnh tăng tương phản bằng CLAHE | Mục 5 theo dõi quá trình học, mục 7.7 phân tích ảnh lỗi, mục 8 so sánh |
| [03 · Đánh giá và dự đoán](notebooks/03_final_evaluation_and_inference.ipynb) | Đánh giá mô hình đã chọn trên tập kiểm thử và dự đoán trên tư liệu ngoài bộ dữ liệu | Mục 3.4 bảng điểm, mục 5.3 ảnh đối chiếu, mục 7.3 và 7.4 ảnh mới và video |

## Kết quả chính

Sau khi làm sạch, 756 ảnh có 3.168 khuôn mặt. Tập huấn luyện gồm 529 ảnh, tập xác thực 114 ảnh và tập kiểm thử 113 ảnh. Trên tập xác thực, Baseline đạt mAP50–95 là 63,74%, cao hơn CLAHE 0,52 điểm phần trăm. Mô hình được chọn trước khi đánh giá trên tập kiểm thử.

| Tập kiểm thử | TP | FP | FN | Precision | Recall | F1 | AP50 | AP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Đeo đúng | 359 | 33 | 47 | 91,58% | 88,42% | 89,97% | 93,20% | 64,99% |
| Không đeo | 71 | 13 | 8 | 84,52% | 89,87% | 87,12% | 91,48% | 59,79% |
| Tổng hợp | 430 | 46 | 55 | 90,34% | 88,66% | 89,49% | 92,34% | 62,39% |

Precision, Recall và F1 dùng ngưỡng tin cậy 0,25 và ghép đúng lớp ở IoU ≥ 0,50. Hai cột AP ở dòng tổng hợp là mAP trên hai lớp. Có 46 trong 55 khuôn mặt bị bỏ sót chiếm dưới 1% diện tích ảnh.

Có thể đối chiếu [bảng so sánh trên tập xác thực](output/metrics/comparison.csv), [kết quả kiểm thử](output/metrics/test_metrics.csv) và [kết quả từng lớp](output/metrics/per_class_metrics.csv) với các bảng trong báo cáo.

## Chạy thử và tái lập

- [Ứng dụng Streamlit](app/README.md) nhận ảnh, video hoặc webcam. Nhánh `submission` đã có [trọng số Baseline](models/trained/best.pt). Ứng dụng tự nạp mô hình, không cần tài khoản Kaggle.
- [Hướng dẫn Kaggle](KAGGLE.md) liệt kê các đầu vào, phiên bản mô hình và cấu hình cần thiết khi chạy lại. Dữ liệu gốc và toàn bộ thư mục đầu ra trên Kaggle không nằm trong gói nộp.
- [Danh mục gói nộp](SUBMISSION.md) ghi rõ nguồn kết quả, các tệp kèm theo và lệnh kiểm thử.

Để kiểm tra phần chuẩn bị dữ liệu bằng Python 3.11 trở lên, chạy từ thư mục gốc trong môi trường ảo.

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p test_data_preparation.py -v
```
