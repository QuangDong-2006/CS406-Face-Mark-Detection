# Demo nhận diện khẩu trang

Nhánh `submission` và gói ZIP đầy đủ có sẵn [mô hình Baseline](../models/trained/best.pt). Ứng dụng tự nạp mô hình khi khởi động. Có thể chạy demo trên CPU mà không cần đăng nhập Kaggle hay huấn luyện lại.

Nếu tải dự án bằng Git, chọn đúng nhánh chứa mô hình.

```powershell
git clone --branch submission --single-branch https://github.com/QuangDong-2006/CS406-Face-Mark-Detection.git
Set-Location -LiteralPath CS406-Face-Mark-Detection
```

Sau khi tải bằng Git hoặc giải nén gói đầy đủ, chạy các lệnh sau trong thư mục chứa `requirements.txt` với Python 3.11 trở lên.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app/app.py --server.address 127.0.0.1
```

Mở [ứng dụng trên máy](http://127.0.0.1:8501). Khi thanh bên báo **Đã nạp mô hình**, chọn một trong ba chế độ bên dưới. Nếu ứng dụng yêu cầu chọn tệp, hãy kiểm tra xem `models/trained/best.pt` có nằm đúng vị trí trong thư mục dự án hay không. Ứng dụng kiểm tra SHA-256 để xác nhận đúng trọng số Baseline từ NB02 v2.

- **Ảnh.** Chọn JPG, PNG hoặc WebP để đối chiếu ảnh gốc với kết quả và tải ảnh PNG.
- **Video.** Chọn MP4, AVI, MOV hoặc MKV rồi bấm Phân tích video. Tải MP4 không âm thanh và CSV trước khi chuyển chế độ. Số đếm theo từng khung hình, một người có thể xuất hiện trong nhiều khung.
- **Webcam.** Chọn thiết bị 0 cho camera mặc định. Bật công tắc để xem trực tiếp và tắt khi kết thúc. Camera phải kết nối với máy chạy Streamlit.

Để xem ảnh và video đã dự đoán mà không cần cài thư viện, mở [bản HTML, mục 7.3 và 7.4 của NB03](../output/Lab5_24520310_Notebooks.html#photos) trên máy.

Mô hình nhận ảnh BGR gốc với kích thước đầu vào 640, confidence 0,25 và IoU 0,70. Màu xanh lá chỉ lớp đeo khẩu trang, đỏ chỉ lớp không đeo. Một khung hình không có dự đoán vẫn có thể chứa người. NB03 dùng Ultralytics 8.4.40. Phiên bản thư viện và thiết bị khác có thể cho kết quả khác.
