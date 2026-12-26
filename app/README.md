# Demo nhận diện khẩu trang

Chạy từ thư mục gốc dự án với Python 3.11 trở lên và các thư viện trong `requirements.txt`.

```powershell
python -m streamlit run app/app.py --server.address 127.0.0.1
```

Mở [ứng dụng local](http://127.0.0.1:8501). Chọn `baseline/weights/best.pt` của [NB02 phiên bản 2](https://www.kaggle.com/code/qgdong/cs406-mask-training/output) trong thanh bên hoặc đặt tệp ở `models/trained/best.pt`. Ứng dụng kiểm tra SHA-256 trước khi nạp. Tệp của nhánh CLAHE và `last.pt` sẽ bị từ chối.

- **Ảnh.** Chọn JPG, PNG hoặc WebP để đối chiếu ảnh gốc với kết quả và tải ảnh PNG.
- **Video.** Chọn MP4, AVI, MOV hoặc MKV rồi bấm Phân tích video. Tải MP4 không âm thanh và CSV trước khi chuyển chế độ. Số đếm theo từng khung hình, một người có thể xuất hiện trong nhiều khung.
- **Webcam.** Chọn thiết bị 0 cho camera mặc định. Bật công tắc để xem trực tiếp và tắt khi kết thúc. Camera phải kết nối với máy chạy Streamlit.

Mô hình nhận ảnh BGR gốc với kích thước đầu vào 640, confidence 0,25 và IoU 0,70. Màu xanh lá chỉ lớp đeo khẩu trang, đỏ chỉ lớp không đeo. Một khung hình không có dự đoán vẫn có thể chứa người. NB03 dùng Ultralytics 8.4.40. Phiên bản thư viện và thiết bị khác có thể cho kết quả khác.
