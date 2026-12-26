# Demo nhận diện khẩu trang

Gói nộp đầy đủ có sẵn mô hình `models/trained/best.pt`. Để xem ảnh và video đã dự đoán mà không cần cài thư viện, mở [bản HTML, mục 7.3 và 7.4 của NB03](../output/Lab5_24520310_Notebooks.html#photos).

Để tự đưa ảnh hoặc video vào ứng dụng, chạy từ thư mục gốc dự án với Python 3.11 trở lên.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app/app.py --server.address 127.0.0.1
```

Mở [ứng dụng trên máy](http://127.0.0.1:8501). Ứng dụng tự đọc `models/trained/best.pt` và kiểm tra SHA-256 trước khi nạp. Nếu chỉ có mã nguồn từ Git, hãy chọn `baseline/weights/best.pt` của [NB02 phiên bản 2](https://www.kaggle.com/code/qgdong/cs406-mask-training/output) trong thanh bên. Tệp của nhánh CLAHE và `last.pt` sẽ bị từ chối.

- **Ảnh.** Chọn JPG, PNG hoặc WebP để đối chiếu ảnh gốc với kết quả và tải ảnh PNG.
- **Video.** Chọn MP4, AVI, MOV hoặc MKV rồi bấm Phân tích video. Tải MP4 không âm thanh và CSV trước khi chuyển chế độ. Số đếm theo từng khung hình, một người có thể xuất hiện trong nhiều khung.
- **Webcam.** Chọn thiết bị 0 cho camera mặc định. Bật công tắc để xem trực tiếp và tắt khi kết thúc. Camera phải kết nối với máy chạy Streamlit.

Mô hình nhận ảnh BGR gốc với kích thước đầu vào 640, confidence 0,25 và IoU 0,70. Màu xanh lá chỉ lớp đeo khẩu trang, đỏ chỉ lớp không đeo. Một khung hình không có dự đoán vẫn có thể chứa người. NB03 dùng Ultralytics 8.4.40. Phiên bản thư viện và thiết bị khác có thể cho kết quả khác.
