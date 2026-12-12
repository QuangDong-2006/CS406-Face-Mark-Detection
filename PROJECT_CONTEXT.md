# Bối cảnh dự án

## Tên đề tài
**Face Mask Detection Using YOLO26**. Mô hình chính dự kiến: **YOLO26s**.

## Mục tiêu
Phát hiện khuôn mặt bằng bounding box, phân loại tình trạng khẩu trang, huấn luyện và đánh giá mô hình, phân tích lỗi, thử nghiệm ảnh mới, xây dựng prototype Streamlit và viết báo cáo khoa học.

## Phạm vi
Dự án Object Detection trên ảnh với hai lớp mục tiêu. Các bước xử lý dữ liệu, thực nghiệm, prototype và báo cáo sẽ được triển khai khi người dùng yêu cầu từng nhiệm vụ. TASK 01 chỉ khởi tạo cấu trúc và tài liệu; roadmap không phải lệnh thực thi.

## Input và Output
- Input dự kiến: dataset ảnh và annotation đã có sẵn; ảnh mới độc lập cho inference.
- Input đã quan sát ở cấp thư mục: `data/raw/images/` và `data/raw/annotations/` đã tồn tại. Chưa kiểm tra nội dung, chất lượng, cấu trúc nội bộ hoặc định dạng annotation.
- Output dự kiến: dữ liệu dẫn xuất, dataset YOLO được phê duyệt, cấu hình thực nghiệm, checkpoint, bảng metrics, hình phân tích, bounding box và nhãn dự đoán, prototype và báo cáo.
- Không có output thực nghiệm nào được tạo trong TASK 01. Các kết quả và chỉ số: **TBD**.

## Hai lớp đối tượng
| Tên lớp | Ý nghĩa | Class ID |
| --- | --- | --- |
| `with_mask` | Đeo khẩu trang đúng cách | TBD |
| `without_mask` | Không đeo khẩu trang | TBD |

Không suy ra class ID từ thứ tự bảng. Nhãn thực tế của dataset chưa được xác minh. Cách xử lý lớp bổ sung hoặc đeo khẩu trang không đúng cách nếu có: **TBD**, cần kiểm tra và quyết định được phê duyệt.

## Mô hình YOLO26s
YOLO26s là mô hình chính do người dùng đề xuất. Phiên bản thư viện, khả năng tương thích, định danh pretrained weights, GPU/CUDA/PyTorch, kích thước ảnh và hyperparameter: **TBD**. Chưa tải weights, chưa thay đổi kiến trúc, chưa huấn luyện.

## Quy trình thực nghiệm dự kiến
1. Kiểm tra dataset và annotation.
2. Xác định quy tắc làm sạch được phê duyệt, lưu dữ liệu dẫn xuất.
3. EDA trên dữ liệu được phép sử dụng.
4. Chuẩn bị dataset YOLO, xác minh class mapping và chính sách chia tập.
5. Huấn luyện baseline YOLO26s khi có yêu cầu.
6. Đánh giá theo protocol được xác định.
7. Phân tích lỗi trên validation.
8. Thực hiện các cải tiến được phê duyệt; chọn mô hình bằng validation.
9. Cố định mô hình và protocol, đánh giá test độc lập, inference ảnh mới.
10. Xây dựng prototype và hoàn thiện báo cáo.

Các notebook 01–09 tương ứng các giai đoạn trên. Hiện mỗi notebook chỉ có một Markdown cell mô tả; không có Code Cell và chưa được chạy.

## Nguyên tắc quản lý dữ liệu
- `data/raw/`: dữ liệu gốc bất biến; không chỉnh sửa, xóa, di chuyển hoặc ghi đè.
- `data/processed/`: dữ liệu sau kiểm tra và làm sạch, có truy vết nguồn gốc.
- `data/dataset/`: dataset YOLO hoàn chỉnh sau khi được phê duyệt.
- `data/external/`: ảnh mới phục vụ kiểm thử độc lập.
- Dataset đã có sẵn nhưng **chưa được kiểm tra chất lượng, cấu trúc dataset và định dạng annotation**. Việc quan sát tên thư mục không phải kiểm định dataset.
- Nguồn, giấy phép, số ảnh hợp lệ, phân bố lớp, schema annotation, class ID và Train/Validation/Test hiện có: **TBD**.
- Không tự ý chia hoặc chia lại dataset; không dùng test để tuning hay chọn mô hình.
- Phòng tránh Data Leakage, bao gồm ảnh trùng, ảnh liên quan hoặc dữ liệu cùng nguồn vượt qua ranh giới các tập. Chính sách nhóm và kiểm tra cụ thể: **TBD**.
- Dùng `SEED = 42` cho thao tác ngẫu nhiên khi phù hợp; ưu tiên `pathlib` và đường dẫn tương đối.

## Evaluation Metrics
Dự kiến: precision, recall, F1-score, mAP@0.5, mAP@0.5:0.95, kết quả theo từng lớp và confusion matrix. Protocol ghép detection với ground truth, ngưỡng confidence/IoU và đo thời gian inference nếu cần: **TBD**. Mọi chỉ số thực nghiệm: **TBD**.

## Prototype
Dự kiến dùng Streamlit, mã nguồn ở `app/`, để nhận ảnh mới và hiển thị bounding box, nhãn lớp và confidence. Luồng giao diện, checkpoint và ngưỡng inference: **TBD**. Chưa triển khai prototype.

## Yêu cầu báo cáo
Báo cáo khoa học dài **5–10 trang**, lưu trong `reports/`; hình minh họa trong `reports/figures/`, tài liệu tham khảo trong `reports/references/`. Chỉ đưa vào kết quả đã đo và tài liệu đã xác minh. Mẫu trình bày, ngôn ngữ báo cáo và chuẩn trích dẫn: **TBD**.

## Trạng thái hiện tại
TASK 01 đã khởi tạo cấu trúc dự án tại thư mục `Face Mask Detection/` có sẵn, không tạo thư mục gốc lồng bên trong. Dataset gốc được giữ nguyên. Chưa thực hiện kiểm tra chất lượng, cleaning, EDA, chia tập, cài thư viện, tải dữ liệu/weights, chạy notebook, train, evaluation hoặc inference. Không có Git commit/push.

## Các vấn đề chưa được xác định
- Nguồn, giấy phép, số lượng ảnh hợp lệ và chất lượng dataset: **TBD**.
- Định dạng và tính đúng đắn annotation, nhãn thực tế, class ID, xử lý lớp ngoài phạm vi: **TBD**.
- Split hiện có, tỷ lệ chia nếu được phép, quy tắc nhóm và chống rò rỉ dữ liệu: **TBD**.
- Môi trường GPU, CUDA, Python, PyTorch và các phiên bản thư viện: **TBD**.
- Khả năng tương thích YOLO26s, pretrained weights, hyperparameter và tài nguyên huấn luyện: **TBD**.
- Protocol đánh giá, ngưỡng inference, chỉ số và kết quả thực nghiệm: **TBD**.
- Chi tiết prototype và định dạng báo cáo: **TBD**.

Dừng sau TASK 01 và chờ nhiệm vụ tiếp theo từ người dùng.
