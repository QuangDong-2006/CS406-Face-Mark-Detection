# Danh mục bài nộp CS406

**Lab5 : Face mark detection**

Nguyễn Quang Đông · MSSV 24520310

Giải nén gói đầy đủ, sau đó mở [báo cáo PDF](output/pdf/Lab5_24520310_NguyenQuangDong.pdf) hoặc [bản HTML ngoại tuyến](output/Lab5_24520310_Notebooks.html). Các liên kết đến Kaggle dùng để tra cứu nguồn và có thể yêu cầu quyền truy cập.

## Notebook đã thực thi

| Tệp | Bản Kaggle ngày 21/12/2026 | Ô mã đã chạy | Ô có đầu ra | Số đầu ra |
| --- | --- | ---: | ---: | ---: |
| [NB01](notebooks/01_data_preparation_v2.ipynb) | [Chuẩn bị dữ liệu, v1](https://www.kaggle.com/code/qgdong/cs406-mask-preparation-v2) | 26 | 24 | 31 |
| [NB02](notebooks/02_training_and_experiments.ipynb) | [Huấn luyện, v2](https://www.kaggle.com/code/qgdong/cs406-mask-training) | 31 | 22 | 40 |
| [NB03](notebooks/03_final_evaluation_and_inference.ipynb) | [Đánh giá, v1](https://www.kaggle.com/code/qgdong/cs406-mask-evaluation) | 24 | 15 | 53 |
| **Tổng** | | **81** | **61** | **124** |

Mã Python trong từng ô trùng với phiên bản đã chạy. Các ô khai báo hoặc định nghĩa hàm có thể không có nội dung in ra. Một ô có thể trả về nhiều bảng, ảnh hoặc đoạn văn bản. Cả ba notebook đều không có đầu ra báo lỗi.

NB02 đính kèm 10 ảnh xác thực ở mục 7.7 để đọc phân tích lỗi. NB03 nhúng video MP4 dự đoán trên 1.719 khung hình tại mục 7.4. Trong bản HTML, có thể mở hai nhật ký huấn luyện dài bằng cách bấm vào tên từng nhật ký ở mục 4 của NB02.

## Tài liệu và mã nguồn

- `reports/` chứa [bản Word](reports/Lab5_24520310_NguyenQuangDong.docx), [bản Markdown](reports/final_report.md) và bảy hình được dùng trong báo cáo ở `figures/lab5/`.
- `output/metrics/` chứa các tệp CSV gốc về hai thí nghiệm, điểm tổng hợp, điểm từng lớp, thời gian xử lý và số phát hiện theo từng khung hình.
- `app/` chứa [ứng dụng minh họa](app/README.md). Nhánh `submission` và gói ZIP đầy đủ đều có [trọng số Baseline](models/trained/best.pt) để chạy thử.
- `src/data/` và `tests/` chứa mã hỗ trợ chuẩn bị dữ liệu và 20 kiểm thử. Các notebook tự chứa mã dùng trên Kaggle.
- `configs/` lưu quy tắc làm sạch, quyết định chia tập và cấu hình Kaggle. `scripts/run_kaggle.py` hỗ trợ kiểm tra notebook và gửi phiên bản mới khi cần. Xem [hướng dẫn tái lập](KAGGLE.md).

## Kiểm tra tại máy

Chạy trong môi trường đã cài thư viện theo [README](README.md).

```powershell
python -m unittest discover -s tests -p test_data_preparation.py -v
Get-FileHash -Algorithm SHA256 -LiteralPath models/trained/best.pt
```

SHA-256 của Baseline đã chốt ở NB02 v2 và dùng trong NB03 v1 là `6e38a45a53f1cd86e01b6e9584930b7bd15f3b1b50aee69dde1a4a9ee735e5fb`.
