# Gói nộp bài CS406

Branch này chỉ giữ các tệp cần cho việc đọc mã nguồn, tái lập quy trình và xem báo cáo.

## Thành phần

- `notebooks/` chứa ba notebook nộp bài.
- `src/data/` chứa helper chuẩn bị dữ liệu.
- `configs/` chứa quyết định cleaning, mapping, split và metadata Kaggle của ba notebook.
- `app/` chứa prototype Streamlit.
- `reports/final_report.md` và `reports/figures/` chứa báo cáo cùng hình minh họa.
- `scripts/run_kaggle.py` hỗ trợ kiểm tra và chạy notebook trên Kaggle.
- `tests/test_data_preparation.py` chứa kiểm thử helper.
- `requirements.txt`, `README.md` và `KAGGLE.md` mô tả cách cài đặt và tái lập.

## Artifact không đưa vào branch

Dataset, checkpoint `best.pt`, output Kaggle và log thực thi không được đưa vào branch vì kích thước lớn và chứa artifact sinh ra. Khi chạy Streamlit hoặc notebook, cần gắn output Kaggle tương ứng và đặt checkpoint baseline tại `models/trained/best.pt`, hoặc chọn tệp checkpoint trong giao diện.

## Kiểm tra trước khi nộp

```powershell
python -m unittest discover -s tests -p test_data_preparation.py -v
```

Kết quả kiểm thử hiện tại là 20 test PASS. Các notebook nguồn được giữ trạng thái chưa có output để có thể chạy từ kernel mới. Kết quả thực nghiệm được ghi trong báo cáo và các run Kaggle đã liên kết.
