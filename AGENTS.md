# Hướng dẫn Codex cho dự án

## Phạm vi và quyền thay đổi
- Chỉ thực hiện đúng nhiệm vụ người dùng yêu cầu; không tự động triển khai toàn bộ roadmap.
- Kiểm tra cấu trúc hiện có trước khi thêm file hoặc thư mục; không tạo thư mục gốc lồng không cần thiết.
- Không ghi đè file hiện có nếu chưa được người dùng cho phép.
- Không chỉnh sửa, xóa hoặc di chuyển dataset gốc trong `data/raw/`.
- Không tự ý chia hoặc chia lại Train/Validation/Test.
- Không giả định class ID khi chưa kiểm tra annotation và class mapping.
- Không tự ý thay đổi kiến trúc mô hình YOLO26s.

## Tính đúng đắn khoa học
- Không sử dụng Test Set để tuning, lựa chọn mô hình hoặc định hướng cải tiến.
- Không gây Data Leakage; kiểm tra dữ liệu trùng hoặc liên quan giữa các tập trong nhiệm vụ chuẩn bị dữ liệu được cho phép.
- Sử dụng `SEED = 42` cho các thao tác ngẫu nhiên khi phù hợp; ghi lại điều kiện thực nghiệm.
- Không bịa kết quả thực nghiệm, số lượng ảnh, nguồn dataset hay chỉ số đánh giá. Thông tin chưa xác định ghi `TBD`.
- Chỉ có hai lớp mục tiêu: `with_mask` và `without_mask`; nếu có nhãn khác, báo cáo và chờ quyết định được phê duyệt về cách xử lý.

## Quy ước mã nguồn và notebook
- Ưu tiên sử dụng `pathlib` để quản lý đường dẫn.
- Không hardcode đường dẫn tuyệt đối; dùng đường dẫn tương đối từ gốc dự án hoặc cấu hình.
- Notebook phải có Markdown giải thích trước từng nhóm Code Cell khi được phép bổ sung code.
- Code cần rõ ràng, có khả năng tái sử dụng; đặt logic dùng chung trong `src/`.
- Đọc `PROJECT_CONTEXT.md` và `README.md` để hiểu trạng thái dự án trước khi làm việc.

## Các hành động không được tự động thực hiện
- Không tự động chạy notebook.
- Không tự động train model.
- Không tự động cài đặt thư viện.
- Không tự động tải pretrained weights hoặc tải thêm dataset.
- Không tự động Git commit hoặc Git push.

## Giới hạn TASK 01
Chỉ khởi tạo cấu trúc, notebook có một Markdown cell và file quản lý dự án. Không xử lý dữ liệu, Data Cleaning, EDA, chia dataset, inference, hoặc tạo kết quả thực nghiệm. Dừng sau khi hoàn thành TASK 01; chỉ bắt đầu nhiệm vụ tiếp theo khi người dùng yêu cầu.
