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

Theo yêu cầu mới, chín notebook đã được tổ chức lại thành ba file:
- `notebooks/01_data_preparation_v2.ipynb`: inspection, cleaning, EDA và chuẩn bị YOLO.
- `notebooks/02_training_and_experiments.ipynb`: baseline, đánh giá validation, phân tích lỗi và cải tiến/chọn mô hình.
- `notebooks/03_final_evaluation_and_inference.ipynb`: đánh giá test sau khi chốt mô hình và inference ảnh mới.

Theo yêu cầu mới nhất, notebook 01 đã được viết đầy đủ để upload riêng một file lên Kaggle:
kiểm kê, kiểm tra ảnh/XML Pascal VOC/nhãn/box, kiểm tra duplicate/leakage, lập kế hoạch cleaning,
EDA train và xuất dataset YOLO có kiểm tra đầu ra. Logic tái sử dụng nằm trong
`src/data/preparation.py` và được nhúng đồng bộ trong notebook; không cần upload repository.
Notebook 02 và 03 vẫn là đề cương Markdown. Không tự động thực thi notebook.

Quy trình sử dụng: chạy phần 1–4 để lấy audit, xem findings và điền quyết định phần 5,
sau đó chạy phần 5–9. Không còn chờ thêm code cho từng phần, nhưng các quyết định chưa xác minh
vẫn chặn cleaning/EDA/export. Lần đầu giữ cấu hình mặc định sẽ cho trạng thái `audit_only`.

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
Cấu trúc dự án đã được khởi tạo tại gốc repository hiện có; không tạo thư mục gốc lồng.
Lần cập nhật này hoàn thiện mã notebook 01 cho Kaggle theo yêu cầu, đồng bộ helper và tài liệu.
Không thực thi notebook hoặc xử lý dataset thật. Không cài thư viện, tải dữ liệu/weights,
train, đánh giá, inference, Git commit hoặc Git push trong lần cập nhật này.

Các kiểm thử helper chỉ sử dụng ảnh/XML giả trong thư mục tạm. Kiểm tra cú pháp/schema notebook
không thực thi Code Cell. Kết quả dataset và thực nghiệm thật vẫn **TBD**.
Dataset upload tham chiếu: `qgdong/maskfacedataset`; nguồn gốc, giấy phép và phiên bản chưa xác minh.

Người dùng chạy audit trên Kaggle trước, sau đó xác nhận class mapping hai lớp, quy ước tọa độ,
quy tắc lỗi/nhãn bổ sung và chính sách split tại phần 5. Không tự mặc định xử lý nhãn lạ,
không bỏ riêng box lạ, không tự chia lại tập. Chia mới chỉ có hiệu lực khi được phê duyệt,
có tỷ lệ rõ ràng và giữ nhóm liên quan cùng split (`SEED = 42`). EDA/preview chỉ dùng train;
test chỉ được kiểm tra toàn vẹn/leakage, không dùng để định hướng cải tiến.

Output vào run riêng trong working directory của Kaggle: audit, manifest/cleaning log,
dataset ảnh/labels, `data.yaml` và bản tổng kết. Nếu chưa đủ điều kiện, xuất báo cáo audit
và lý do chặn, không báo dataset đã sẵn sàng. Hash không chứng minh không có ảnh liên quan;
cần bổ sung group manifest nguồn/video/session khi có. XML không ghép được yêu cầu xem xét riêng.
Parser hiện hỗ trợ XML kiểu Pascal VOC; không tự diễn giải YOLO TXT/COCO JSON.

## Các vấn đề chưa được xác định
- Nguồn, giấy phép, số lượng ảnh hợp lệ và chất lượng dataset: **TBD**.
- Định dạng và tính đúng đắn annotation, nhãn thực tế, class ID, xử lý lớp ngoài phạm vi: **TBD**.
- Split hiện có, tỷ lệ chia nếu được phép, quy tắc nhóm và chống rò rỉ dữ liệu: **TBD**.
- Môi trường GPU, CUDA, Python, PyTorch và các phiên bản thư viện: **TBD**.
- Khả năng tương thích YOLO26s, pretrained weights, hyperparameter và tài nguyên huấn luyện: **TBD**.
- Protocol đánh giá, ngưỡng inference, chỉ số và kết quả thực nghiệm: **TBD**.
- Chi tiết prototype và định dạng báo cáo: **TBD**.

Điểm tiếp theo: người dùng upload và chạy notebook 01 trên Kaggle, xem audit, xác nhận cấu hình chuẩn bị dữ liệu rồi gửi kết quả thực tế. Chưa triển khai code notebook 02 hoặc 03.


## Kết quả chạy Kaggle ngày 2026-12-20
Notebook 01 phiên bản qgdong/cs406-mask-data-preparation/1 đã COMPLETE bằng CPU, private, Internet tắt.
Run local: runs/kaggle/01_data_preparation/20261220T080942346442Z/. Đã tải và kiểm tra output.
Trạng thái nghiệp vụ audit_only, chưa cleaning, chia tập, EDA train hoặc export YOLO.
Có 853 ảnh đọc được, 853 XML parse được, mỗi ảnh ghép đúng một XML, 4072 object.
Nhãn gốc gồm with_mask 3232, without_mask 717, mask_weared_incorrect 123 object trên 97 ảnh.
Có 12 box vượt chiều rộng ảnh trên 11 ảnh, đều xmax=401 với width=400. Chưa sửa hoặc loại.
Có 5 cặp ảnh trùng byte, đồng thời trùng pixel, và 17 cặp ứng viên dHash (bao gồm 5 cặp trùng byte).
Tất cả split_hint là unknown, chưa xác minh split chính thức. Không được suy ra chắc chắn chưa có split.
Chờ quyết định được phê duyệt về nhãn thứ ba và lỗi box, xác minh tọa độ, class mapping và chính sách split.
Giữ nguyên dữ liệu gốc. Kết quả audit không phải metrics mô hình.

Người dùng đã phê duyệt loại toàn bộ 97 ảnh chứa mask_weared_incorrect. Notebook đặt extra_label_policy=exclude_images và xuất danh sách quyết định. Các box lỗi vẫn chờ kiểm tra, chưa phê duyệt sửa hoặc loại.

Notebook 01 phiên bản 2 đã COMPLETE trên CPU. Run local runs/kaggle/01_data_preparation/20261220T082005025305Z/. Đã xuất danh sách 97 ảnh được duyệt loại và box_review có CSV XML/crops/contact sheet. Còn 756 ảnh trong kế hoạch trước quyết định box. XML size khớp kích thước pixel cho cả 11 ảnh lỗi. Tất cả 12 box chỉ vượt biên phải 1 pixel (401 so với width 400). Ảnh 603 chứa 2 box lỗi đã nằm trong 97 ảnh loại, nên còn 10 box trên 10 ảnh cần xử lý. Đã xem contact sheet, các box lỗi nằm sát mép phải. Đề xuất giới hạn xmax về 400 cho các box còn lại, không dịch toàn bộ tọa độ. Chưa áp dụng sửa box hoặc export YOLO, không sửa dữ liệu gốc.

Người dùng đã duyệt sửa riêng xmax 401 xuống 400 cho 10 box còn lại. Đã thực hiện local bằng helper src/data/reviewed_cleaning.py vào data/processed/reviewed_20261220T085526Z. Có 756 ảnh/XML, 97 ảnh loại, 10 box sửa với log trước/sau và hash nguồn/dẫn xuất. Đã kiểm tra hình học tất cả box còn lại và xác nhận hash ảnh/XML nguồn không đổi. Chưa chia tập hoặc export YOLO. Notebook đã nhúng cùng bước cleaning và audit lại để tái lập trên Kaggle, chưa chạy phiên bản mới trên Kaggle trong lần này.

Kaggle notebook 01 version 3 đã COMPLETE, CPU/private/Internet tắt. Run runs/kaggle/01_data_preparation/20261220T094552208223Z/. Đã tải 1544 output, kiểm tra 1512 ảnh/XML dẫn xuất khớp bản local, trong đó 10 XML đã sửa chỉ khác newline LF/CRLF giữa Linux/Windows. Audit sau cleaning có 756 ảnh, 756 XML, 3168 object, không còn findings lỗi/cảnh báo. Nhãn: {'with_mask': 2608, 'without_mask': 560}. Đã loại 97 ảnh và sửa 10 box đúng quyết định, log trước/sau đã tải. Trạng thái cleaned_voc_pending_split. Chưa chia tập hoặc export YOLO, chưa train.


## Hoàn tất notebook 01 theo ủy quyền mới nhất
Người dùng giao Codex tự hoàn thành kiểm tra leakage, quyết định split/mapping/tọa độ, EDA và export.
Đã nhóm byte/pixel/dHash cùng các cặp pHash đã xem kỹ thuật và một nhóm cảnh thủ công. Có 722 nhóm
trên 756 ảnh. Giữ 3 cặp trùng byte trong cùng tập vì annotation tọa độ khác nhau, không tự gộp box.
Không có metadata nguồn/session đầy đủ nên không khẳng định độc lập mọi người/nguồn.
Quyết định nằm trong configs/data_preparation_decisions.json, manifest đã khóa, chia đúng một lần
70/15/15 theo nhóm với SEED=42. Không tìm lại seed hoặc dùng test để chọn split/model.
Mapping with_mask=0, without_mask=1. Chọn VOC 1-based inclusive theo XML và xmin/ymin nhỏ nhất 1;
đây là quy ước xử lý có ghi nhận, công cụ annotation gốc và provenance/license vẫn TBD.
Train 529 ảnh, 2226 object (1827 with_mask, 399 without_mask).
Validation 114 ảnh, 457 object (375 with_mask, 82 without_mask).
Test 113 ảnh, 485 object (406 with_mask, 79 without_mask).
EDA chỉ dùng train, 63.61% box chiếm dưới 1% diện tích ảnh, tỷ lệ object with_mask/without_mask 4.58.
Không thay đổi kiến trúc YOLO26s, không train. Không dùng EDA/test để tuning.
Kaggle v4 lỗi do kiểm tra đường dẫn export quá chặt khi cleaned_voc và dataset là thư mục anh em.
Đã sửa exporter, thêm regression, 20 tests PASS. Retry 1 lần, Kaggle v5 COMPLETE và private trên CPU.
Run runs/kaggle/01_data_preparation/20261220T121938161864Z/. Trạng thái dataset_exported_and_validated.
Tải archive, xác minh SHA256 cả 3071 artifact. Kiểm tra độc lập 3168 YOLO record khớp object manifest,
đủ 756 ảnh/label và không có group/hash/pixel-hash vượt ranh giới split. Chuẩn hóa trong biên [0,1].
Bản local dùng tiếp nằm tại data/dataset/yolo26s_seed42_v1/data.yaml, copy đã đối chiếu hash đầy đủ.
Báo cáo kiểm tra cuối và giới hạn tại runs/kaggle/01_data_preparation/20261220T121938161864Z/final_verification.json.
Notebook 01 đã hoàn tất. Notebook 02 và 03 chưa triển khai code hoặc training.
