# Phát hiện khuôn mặt và khẩu trang bằng YOLO26s

## Tóm tắt

Đồ án xây dựng hệ thống phát hiện khuôn mặt và phân loại tình trạng khẩu trang thành hai lớp `with_mask` và `without_mask` bằng YOLO26s. Quy trình gồm kiểm tra dữ liệu, làm sạch theo quyết định đã duyệt, chia tập theo nhóm, chuyển đổi sang định dạng YOLO, huấn luyện, đánh giá, phân tích lỗi và xây dựng prototype Streamlit.

Sau khi làm sạch, dữ liệu dẫn xuất có 756 ảnh và 3.168 đối tượng. Split cố định gồm 529 ảnh train, 114 ảnh validation và 113 ảnh test. Thí nghiệm Baseline và CLAHE dùng cùng split và `SEED=42`. Baseline được chọn bằng mAP@0.5:0.95 trên validation, đạt 63,74%, cao hơn CLAHE là 63,22%.

Trên test, mô hình được chọn đạt Precision 90,34%, Recall 88,66%, F1 89,49%, mAP@0.5 92,34% và mAP@0.5:0.95 62,39%. Prototype hỗ trợ ảnh, video và webcam.

**Từ khóa:** phát hiện đối tượng, phát hiện khẩu trang, YOLO26s, CLAHE, Streamlit.

## 1. Giới thiệu

Phát hiện khẩu trang cần đồng thời định vị khuôn mặt bằng bounding box và phân loại trạng thái của từng khuôn mặt. Bài toán khó hơn phân loại ảnh vì một ảnh có thể chứa nhiều người, khuôn mặt có kích thước khác nhau, bị che khuất hoặc xuất hiện trong điều kiện ánh sáng không đồng đều.

Mục tiêu của đồ án là xây dựng một detector hai lớp có quy trình tái lập được. Tập test được giữ riêng, không dùng để chọn mô hình hoặc điều chỉnh tham số. Câu hỏi của thí nghiệm cải tiến là CLAHE có cải thiện kết quả so với ảnh gốc hay không.

Ba notebook tương ứng với ba giai đoạn. NB01 chuẩn bị dữ liệu. NB02 huấn luyện và chọn mô hình bằng validation. NB03 đánh giá mô hình đã cố định trên test, phân tích lỗi và chạy inference trên tư liệu bên ngoài.

## 2. Dữ liệu và quản lý dữ liệu

### 2.1. Dữ liệu gốc và annotation

Dữ liệu được gắn trên Kaggle với tên `qgdong/maskfacedataset`. Annotation được kiểm tra theo Pascal VOC XML và ghép với ảnh tương ứng. Quy ước tọa độ dùng khi chuyển đổi là VOC một-based, biên inclusive. Quy ước này được ghi rõ vì chênh lệch một pixel có thể làm thay đổi bounding box chuẩn hóa.

Nguồn gốc và license của bộ dữ liệu chưa được xác minh đầy đủ. Báo cáo giữ nguyên giới hạn này thay vì suy đoán từ tên thư mục hoặc Kaggle slug.

### 2.2. Các quyết định cleaning

Audit phát hiện nhãn `mask_weared_incorrect`. Vì bài toán cuối chỉ có hai lớp, toàn bộ 97 ảnh chứa nhãn này được loại khỏi dữ liệu dẫn xuất. Việc loại theo ảnh giúp không giữ lại một ảnh với tập annotation không đầy đủ.

Audit cũng phát hiện các box có `xmax=401` trong ảnh rộng 400 pixel. Sau khi xem crop và contact sheet, mười box còn lại được sửa riêng từ 401 xuống 400. Dữ liệu trong `data/raw/` không bị ghi đè.

### 2.3. Chia tập và kiểm tra leakage

Split cuối có 529 ảnh train, 114 ảnh validation và 113 ảnh test, theo tỷ lệ mục tiêu 70/15/15 với seed 42. Đã kiểm tra hash byte, hash pixel, ứng viên dHash, các quan hệ pHash đã review và thông tin group hiện có. Không có nhóm trùng chính xác hoặc nhóm liên quan đã review vượt qua ranh giới split.

Hash không thể chứng minh mọi subject, video hoặc session độc lập vì metadata nguồn chưa đầy đủ. Đây là giới hạn khi diễn giải kết quả test.

![Hình 1. Kích thước các split](figures/fig01_split_distribution.png)

*Hình 1. Số ảnh và số đối tượng trong split cố định.*

### 2.4. Mapping và phân bố lớp

Mapping cuối là `with_mask=0` và `without_mask=1`. Train có 1.827 đối tượng `with_mask` và 399 đối tượng `without_mask`. Validation có 375 và 82 đối tượng. Test có 406 và 79 đối tượng. Mất cân bằng lớp được giữ nguyên trong split và được xem xét khi phân tích Recall theo lớp.

![Hình 2. Phân bố lớp](figures/fig02_class_distribution.png)

*Hình 2. Số đối tượng theo lớp và theo split.*

## 3. Chuẩn bị dataset YOLO

Annotation Pascal VOC được chuyển sang định dạng YOLO. Với ảnh có chiều rộng `W`, chiều cao `H` và box `(xmin, ymin, xmax, ymax)`, các giá trị được chuẩn hóa theo:

`x_center = ((xmin + xmax) / 2) / W`

`y_center = ((ymin + ymax) / 2) / H`

`box_width = (xmax - xmin) / W`

`box_height = (ymax - ymin) / H`

Exporter kiểm tra cặp ảnh-label, class ID, số đối tượng, tọa độ trong `[0,1]`, độ phủ manifest, leakage và việc bảo toàn dữ liệu nguồn. Handoff cuối có trạng thái `dataset_exported_and_validated`.

Các helper chuẩn bị dữ liệu được kiểm tra bằng 20 unit test với ảnh và XML tổng hợp. Test bao phủ box sai, annotation thiếu, leakage giữa split, group conflict, vị trí output, chuẩn hóa và bảo toàn nguồn.

## 4. Thiết lập thực nghiệm

### 4.1. Môi trường và tham số cố định

Huấn luyện và đánh giá được thực hiện trên Kaggle. Run NB02 ghi nhận GPU Tesla T4, Python 3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0, Ultralytics 8.4.40 và OpenCV 4.14.0. Seed là 42, kích thước ảnh 640, batch size 16, tối đa 100 epoch và patience 20.

Inference dùng confidence 0,25 và IoU 0,70. Khi ghép prediction với ground truth, ngưỡng IoU là 0,50. Test không được dùng để train, tuning hoặc chọn mô hình.

### 4.2. Baseline và CLAHE

Baseline huấn luyện trên ảnh gốc. Nhánh CLAHE cân bằng tương phản cục bộ trên kênh độ sáng trong không gian Lab, dùng lưới 8 × 8 và clip limit 2,0. Nhãn và kích thước ảnh không thay đổi. Hai nhánh dùng cùng split, seed, model family, input size và protocol.

Baseline dừng ở epoch 82 do early stopping. mAP@0.5:0.95 cao nhất trong lịch sử là 63,93%, còn giá trị đánh giá lại là 63,74%. CLAHE đạt đỉnh ở epoch 99 và giá trị so sánh là 63,22%. Mỗi điều kiện chỉ chạy một lần nên chưa thể kết luận độ ổn định qua nhiều seed.

## 5. Kết quả validation và chọn mô hình

| Phương pháp | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|
| Baseline | 0,9385 | 0,9015 | 0,9196 | 0,9031 | 0,6374 |
| CLAHE | 0,9386 | 0,9037 | 0,9208 | 0,8852 | 0,6322 |

![Hình 3. So sánh validation](figures/fig03_validation_comparison.png)

*Hình 3. So sánh metrics validation của Baseline và CLAHE.*

CLAHE tăng Recall tại ngưỡng cố định từ 0,9015 lên 0,9037 và F1 từ 0,9196 lên 0,9208. Tuy nhiên mAP@0.5 giảm khoảng 1,79 điểm phần trăm, còn mAP@0.5:0.95 giảm khoảng 0,52 điểm phần trăm. Quy tắc chọn mô hình ưu tiên mAP@0.5:0.95 trên validation nên Baseline được chọn.

Checkpoint được chọn là `best.pt` của nhánh Baseline. SHA-256 là `6e38a45a53f1cd86e01b6e9584930b7bd15f3b1b50aee69dde1a4a9ee735e5fb`. Streamlit kiểm tra đúng digest này trước khi nạp model.

## 6. Đánh giá trên test

Mô hình Baseline cố định được đánh giá trên 113 ảnh test với 485 khuôn mặt được gán nhãn.

| Lớp | Precision | Recall | F1 | AP@0.5 | AP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|
| with_mask | 0,9158 | 0,8842 | 0,8997 | 0,9320 | 0,6499 |
| without_mask | 0,8452 | 0,8987 | 0,8712 | 0,9148 | 0,5979 |
| Tổng | 0,9034 | 0,8866 | 0,8949 | 0,9234 | 0,6239 |

![Hình 4. Kết quả test theo lớp](figures/fig04_test_by_class.png)

*Hình 4. Metrics test của Baseline theo từng lớp.*

mAP@0.5 trên test cao hơn validation, trong khi mAP@0.5:0.95 thấp hơn. Hai giá trị đến từ hai tập khác nhau nên không đủ để khẳng định overfitting. Lớp `without_mask` có Precision và F1 thấp hơn `with_mask`, nhưng Recall cao hơn một chút. Điều này phù hợp với việc lớp này có nhiều dự đoán dương tính sai hơn ở ngưỡng cố định.

## 7. Phân tích lỗi

Ở confidence 0,25 và IoU ghép 0,50, mô hình có 55 false negative và 46 false positive. Các nhóm lỗi ghi nhận gồm 29 dự đoán nền, 11 dự đoán trùng, 4 lỗi nhầm lớp và 2 lỗi lệch vị trí. Một ảnh có thể đóng góp vào nhiều nhóm vì có nhiều khuôn mặt.

![Hình 5. Tổng hợp lỗi](figures/fig05_error_summary.png)

*Hình 5. Số lượng các nhóm lỗi chính trên test.*

Phân tích cũng tách nhóm khuôn mặt nhỏ và ảnh tối. Khuôn mặt nhỏ được định nghĩa là box chiếm dưới 1% diện tích ảnh, theo quy ước đã dùng trong NB01. Kết quả cho thấy nhóm khuôn mặt nhỏ có độ đúng thấp hơn nhóm còn lại. Nhóm độ sáng được tạo tương đối trong test nên chỉ dùng để chẩn đoán trên tập này.

Lỗi thực tế đáng chú ý nhất là bỏ sót hoặc định vị chưa tốt khuôn mặt nhỏ trong cảnh đông người. Một ảnh có thể đồng thời có khuôn mặt bị bỏ sót, box nền, box trùng và nhầm lớp. Các cải tiến sau nên tập trung vào scale và crowding, đồng thời tiếp tục chọn cấu hình bằng validation.

## 8. Tốc độ và inference bên ngoài

NB03 ghi nhận thời gian trung bình 2,04 ms cho preprocessing, 18,90 ms cho inference và 0,37 ms cho postprocessing. Tổng thời gian là 21,64 ms/ảnh, tương đương khoảng 46,22 FPS trên GPU Kaggle.

![Hình 6. Thành phần thời gian inference](figures/fig06_speed.png)

*Hình 6. Thời gian trung bình của các thành phần inference.*

NB03 chạy model trên 5 ảnh bên ngoài và 1 video. Video có 1.719 frame và được xuất thành MP4 có annotation. Các tư liệu này chỉ minh họa khả năng sử dụng, không được dùng để tính accuracy.

Prototype Streamlit hỗ trợ ảnh, video và webcam. Ứng dụng dùng đúng checkpoint Baseline và kiểm tra SHA-256 trước inference.

## 9. Khả năng tái lập và bàn giao

Repository chứa ba notebook, helper chuẩn bị dữ liệu, cấu hình cleaning, quyết định split, Kaggle runner, test và mã Streamlit. Notebook nguồn giữ `outputs=[]` để có thể chạy từ kernel mới. Output thực tế nằm trong các run Kaggle tương ứng.

Các run chính:

- [NB01 - Chuẩn bị dữ liệu](https://www.kaggle.com/code/qgdong/cs406-mask-preparation-v2)
- [NB02 - Huấn luyện và thí nghiệm](https://www.kaggle.com/code/qgdong/cs406-mask-training)
- [NB03 - Đánh giá cuối và inference](https://www.kaggle.com/code/qgdong/cs406-mask-evaluation)

Dataset, checkpoint và log Kaggle không đưa vào Git vì kích thước lớn và quy tắc quản lý artifact. Khi clone repository mới, cần gắn output Kaggle hoặc khôi phục artifact cục bộ trước khi chạy ứng dụng.

## 10. Hạn chế và hướng phát triển

License và provenance của dataset chưa được xác minh đầy đủ. Hash và near-duplicate check giảm rủi ro leakage rõ ràng nhưng không chứng minh mọi subject, video và session độc lập. So sánh Baseline và CLAHE chỉ có một seed cho mỗi điều kiện nên chưa có khoảng tin cậy hoặc đánh giá độ ổn định nhiều seed.

Hướng tiếp theo gồm chạy nhiều seed, bổ sung source group metadata, hiệu chỉnh confidence trên validation và nghiên cứu riêng các trường hợp khuôn mặt nhỏ hoặc cảnh đông người. Mọi thí nghiệm mới cần giữ nguyên test và chọn cấu hình bằng validation.

## Tài liệu tham khảo

1. Ultralytics, [YOLO26 documentation](https://docs.ultralytics.com/models/yolo26/).
2. Ultralytics, [Train mode](https://docs.ultralytics.com/modes/train/).
3. Ultralytics, [Validation mode](https://docs.ultralytics.com/modes/val/).
4. OpenCV, [CLAHE documentation](https://docs.opencv.org/4.x/d6/db6/classcv_1_1CLAHE.html).
5. [Kaggle NB01](https://www.kaggle.com/code/qgdong/cs406-mask-preparation-v2).
6. [Kaggle NB02](https://www.kaggle.com/code/qgdong/cs406-mask-training).
7. [Kaggle NB03](https://www.kaggle.com/code/qgdong/cs406-mask-evaluation).
