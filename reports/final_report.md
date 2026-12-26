# Lab5 : Face mark detection

Họ và tên **Nguyễn Quang Đông**  MSSV **24520310**

## Tóm tắt

Em sử dụng YOLO26s để định vị từng khuôn mặt và phân loại tình trạng đeo khẩu trang. Trên 114 ảnh xác thực, mô hình học từ ảnh gốc đạt mAP50-95 là **63,74%**, cao hơn 0,52 điểm phần trăm so với phương án tăng tương phản bằng CLAHE. Trên 113 ảnh kiểm thử, mô hình được chọn phát hiện đúng **430 trong 485 khuôn mặt**, đạt F1 là 89,49%. Có 46 trong 55 khuôn mặt bị bỏ sót chiếm dưới 1% diện tích ảnh [1, 2, 3].

## 1. Giới thiệu bài toán

Trong một bức ảnh chụp đám đông, người ở gần máy ảnh có thể đeo khẩu trang, còn người phía sau lại không đeo. Một nhãn chung cho cả ảnh sẽ làm mất thông tin về từng người. Vì vậy, bài toán cần xác định cả vị trí khuôn mặt lẫn trạng thái đeo khẩu trang của người đó.

Với mỗi ảnh hoặc khung hình video, mô hình trả về một danh sách dự đoán. Mỗi dự đoán gồm tọa độ khung bao, điểm tin cậy và một trong hai nhãn **with_mask** (đeo khẩu trang đúng cách) hoặc **without_mask** (không đeo khẩu trang). Các trường hợp đeo sai cách nằm ngoài phạm vi bài thực hành.

![Đối chiếu nhãn thật và dự đoán của YOLO26s trên ảnh kiểm thử 109.](figures/lab5/fig01_test_109.png)

*Hình 1. Trên ảnh 109, mô hình nhận đúng khuôn mặt đeo khẩu trang với độ tin cậy 0,89. Các khẩu trang rời ở bên trái không tạo thêm dự đoán [3].*

### Câu hỏi thực nghiệm

Phép cân bằng lược đồ mức xám thích nghi có giới hạn tương phản (CLAHE) có giúp YOLO26s phát hiện khuôn mặt tốt hơn không? Hai lần huấn luyện dùng cùng cách chia tập, trọng số khởi tạo và siêu tham số. Em chọn phương án có mAP50-95 cao hơn trên tập xác thực, sau đó cố định trọng số và các ngưỡng trước khi đánh giá trên tập kiểm thử.

## 2. Mô tả bộ dữ liệu

### 2.1. Nguồn ảnh và phạm vi nhãn

Bộ dữ liệu [qgdong/maskfacedataset](https://www.kaggle.com/datasets/qgdong/maskfacedataset) trên Kaggle có 853 ảnh PNG và 853 tệp XML theo định dạng Pascal VOC. Mỗi tệp XML lưu kích thước ảnh, tên lớp và hai góc đối diện của từng khung bao. Tổng cộng có 4.072 khuôn mặt, gồm 3.232 trường hợp đeo khẩu trang đúng cách, 717 trường hợp không đeo và 123 trường hợp đeo sai cách [1].

Để tránh giữ lại các khuôn mặt không còn nhãn, em loại toàn bộ 97 ảnh có người đeo sai cách (`mask_weared_incorrect`). Quyết định này cũng loại 781 khuôn mặt thuộc hai lớp mục tiêu vì chúng xuất hiện trong cùng các ảnh.

Trong 12 khung có tọa độ vượt biên, 2 khung thuộc các ảnh đã loại. Với 10 khung còn lại, em đối chiếu từng đối tượng và sửa biên phải từ 401 về 400 trên ảnh rộng 400 pixel. Các chỉnh sửa chỉ áp dụng cho bản dữ liệu dùng để huấn luyện và đánh giá.

### 2.2. Chia tập và phân bố lớp

Em giữ nguyên danh sách chia tập theo 722 nhóm ảnh với seed 42. Tỉ lệ mục tiêu cho huấn luyện, xác thực và kiểm thử lần lượt là 70%, 15% và 15%. Bước kiểm tra ban đầu phát hiện 5 nhóm tệp ảnh trùng nội dung. Sau khi làm sạch, các ảnh có cùng mã băm SHA-256 hoặc cùng mã nhóm đều nằm trong một tập duy nhất [1].

*Bảng 1. Số ảnh và số khung bao sau khi làm sạch. Khung mặt nhỏ chiếm dưới 1% diện tích ảnh [1].*

| Tập dữ liệu | Số ảnh | Đeo đúng | Không đeo | Số khuôn mặt | Mặt nhỏ |
|---|---:|---:|---:|---:|---:|
| Huấn luyện | 529 | 1.827 | 399 | 2.226 | 1.416 |
| Xác thực | 114 | 375 | 82 | 457 | 281 |
| Kiểm thử | 113 | 406 | 79 | 485 | 289 |
| Tổng | 756 | 2.608 | 560 | 3.168 | 1.986 |

Trên tập huấn luyện, lớp đeo đúng chiếm 82,08% số khung. Mặt nhỏ chiếm 63,61% (1.416/2.226). Do đó, ngoài kết quả chung, em đánh giá riêng từng lớp và so sánh tỉ lệ phát hiện giữa hai nhóm kích thước.

### 2.3. Chuyển nhãn Pascal VOC sang YOLO

Tọa độ VOC bắt đầu từ 1 và tính cả hai biên. Khi đổi sang YOLO, em trừ 1 ở biên trái và biên trên, giữ nguyên biên phải và biên dưới. Từ bốn biên mới, em tính tâm bằng trung bình hai biên đối diện và kích thước bằng hiệu hai biên. Các giá trị theo chiều ngang chia cho chiều rộng ảnh, các giá trị theo chiều dọc chia cho chiều cao ảnh.

Trên ảnh huấn luyện số 0 (512 × 366 pixel), khung từ (79, 105) đến (109, 142) rộng 31 pixel và cao 38 pixel. Mã 0 chỉ lớp đeo đúng, mã 1 chỉ lớp không đeo. Sau khi làm tròn đến 5 chữ số thập phân, dòng nhãn của khung đầu tiên là `1 0.18262 0.33607 0.06055 0.10383` [1].


## 3. Kiến trúc mô hình YOLO26s

YOLO26s là mô hình phát hiện một giai đoạn. Trong một lượt xử lý ảnh, mạng dự đoán vị trí và lớp của nhiều khuôn mặt. Em áp dụng học chuyển giao bằng cách nạp trọng số đã huấn luyện trước từ `yolo26s.pt` và điều chỉnh đầu phát hiện cho hai lớp. Nhật ký huấn luyện ghi nhận 260 lớp mạng, 9.949.412 tham số và 22,5 GFLOPs với đầu vào 640 × 640 pixel [2, 4].

![Sơ đồ truyền đặc trưng giữa các mức P3, P4, P5 của YOLO26s.](figures/lab5/fig02_yolo26s.png)

*Hình 2. Luồng đặc trưng trong YOLO26s. Cột phải biểu diễn kích thước ba bản đồ đặc trưng đưa vào lớp Detect khi ảnh đầu vào có kích thước 640 × 640 pixel [2, 4].*

### 3.1. Trích xuất và kết hợp đặc trưng

**Trích xuất đặc trưng (backbone).** Các lớp tích chập và khối C3k2 tạo ra các bản đồ đặc trưng có độ phân giải giảm dần. Ở phần cuối, khối SPPF tổng hợp thông tin từ các vùng có kích thước khác nhau. Khối C2PSA dùng cơ chế chú ý để liên kết thông tin giữa các vị trí [4].

**Kết hợp đặc trưng (neck).** Mạng tăng độ phân giải của đặc trưng sâu rồi ghép với đặc trưng ở mức P4 và P3. Theo chiều ngược lại, các lớp tích chập có bước nhảy 2 giảm độ phân giải để kết hợp lại thông tin ở P4 và P5. Nhờ vậy, đầu phát hiện nhận được cả chi tiết cục bộ lẫn ngữ cảnh xung quanh.

### 3.2. Dự đoán vị trí và trạng thái khẩu trang

Lớp Detect nhận ba bản đồ có bước nhảy 8, 16 và 32 pixel. Mỗi mức có nhánh dự đoán tọa độ và nhánh tính điểm lớp. Trong lúc học, YOLO26s dùng cả cơ chế gán một nhãn cho nhiều ứng viên và cơ chế ghép một đối một. Khi suy luận ở chế độ đầu cuối, mô hình dùng nhánh một đối một mà không cần bước loại khung chồng lấn NMS riêng [4, 5].

### 3.3. Vì sao khuôn mặt nhỏ khó định vị?

Độ đo giao trên hợp (IoU) là diện tích giao của hai khung chia cho diện tích hợp của chúng. Nếu hai khung vuông cạnh 16 pixel chỉ lệch ngang 3 pixel, IoU còn 0,684. Với cạnh 64 pixel và cùng độ lệch, IoU đạt 0,910. Do đó, ở ngưỡng IoU 0,75, cùng một sai số vị trí có thể khiến khung nhỏ bị loại trong khi khung lớn vẫn đạt yêu cầu.

## 4. Quy trình huấn luyện

### 4.1. Thiết lập thí nghiệm

Cả hai lần huấn luyện đều chạy trên Kaggle với GPU Tesla T4, Python 3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0, Ultralytics 8.4.40 và OpenCV 4.14.0 [2].

*Bảng 2. Cấu hình chung cho hai lần huấn luyện YOLO26s [2].*

| Thành phần | Cấu hình |
|---|---|
| Đầu vào | Kích thước 640 pixel, 16 ảnh mỗi lô, 2 tiến trình đọc dữ liệu |
| Khởi tạo | `yolo26s.pt`, seed 42, bật chế độ xác định và độ chính xác hỗn hợp (AMP) |
| Tối ưu hóa | AdamW do thư viện chọn, tốc độ học ban đầu 0,001667, momentum 0,9 |
| Lịch huấn luyện | Tối đa 100 epoch, khởi động 3 epoch, dừng sớm nếu 20 epoch liền không cải thiện điểm trên tập xác thực |
| Lưu trọng số | `best.pt` cho điểm xác thực tốt nhất và `last.pt` cho epoch cuối |

### 4.2. Tăng cường dữ liệu

Em chỉ tăng cường dữ liệu huấn luyện. Ảnh và khung bao được lật ngang với xác suất 50%, xoay tối đa 7°, dịch tối đa 5% và co giãn từ 0,85 đến 1,15 lần. Tham số HSV lần lượt là 0,01, 0,20 và 0,20. Các phép lật dọc, Mosaic, MixUp, CutMix và Copy-Paste đều tắt [2].

### 4.3. So sánh ảnh gốc với ảnh tăng tương phản

Nhánh đối chứng (Baseline) dùng ảnh gốc. Nhánh CLAHE xử lý kênh độ sáng L trong không gian màu Lab cho cả ảnh huấn luyện và xác thực. Thuật toán cân bằng mức sáng trên lưới 8 × 8 vùng với tham số `clipLimit` bằng 2,0 và nội suy giữa các vùng. Kích thước ảnh và tọa độ nhãn giữ nguyên [2, 6].

![Ảnh huấn luyện 249 trước và sau CLAHE cùng biểu đồ phân bố độ sáng L.](figures/lab5/fig03_clahe.png)

*Hình 3. Trên ảnh huấn luyện 249, CLAHE làm rõ nếp áo tối màu dù độ lệch chuẩn của kênh L trên toàn ảnh giảm từ 83,04 xuống 78,81 trong lần đo của NB02 [2].*


## 5. Kết quả đánh giá

### 5.1. Tiêu chí đánh giá

Em lọc dự đoán ở ngưỡng tin cậy 0,25 rồi xét theo thứ tự điểm giảm dần. Mỗi dự đoán được ghép với khung thật chưa dùng, cùng lớp và có IoU cao nhất từ 0,50 trở lên. Một cặp hợp lệ là phát hiện đúng (TP). Dự đoán không ghép được là khung thừa (FP). Nhãn thật còn lại là trường hợp bỏ sót (FN).

**Precision** đo tỉ lệ đúng trong số dự đoán. **Recall** đo tỉ lệ mặt thật được phát hiện đúng. **F1** là trung bình điều hòa của hai chỉ số. Kết quả chung dùng số đếm gộp của cả hai lớp.

AP đo diện tích dưới đường cong Precision-Recall khi thay đổi ngưỡng tin cậy, với mức lọc ban đầu là 0,001. mAP50 lấy trung bình AP của hai lớp tại IoU 0,50. mAP50-95 lấy trung bình cho cả hai lớp trên 10 ngưỡng IoU từ 0,50 đến 0,95, bước 0,05. Tham số `iou=0.70` của lệnh dự đoán không dùng để ghép nhãn thật [2, 3, 7].

### 5.2. Quá trình học và lựa chọn mô hình

![Diễn biến mAP50-95 trên tập xác thực theo từng epoch của hai lần huấn luyện.](figures/lab5/fig04_learning_map.png)

*Hình 4. mAP50-95 đạt đỉnh ở epoch 62 với Baseline và ở epoch 99 với CLAHE [2].*

Baseline dừng sớm ở epoch 82 sau 17,72 phút. CLAHE học đủ 100 epoch trong 21,19 phút. Ở epoch cuối của mỗi nhánh, CLAHE có giá trị hàm mất mát định vị trên tập xác thực thấp hơn (1,037 so với 1,057), còn mất mát phân lớp cao hơn (0,673 so với 0,533).

*Bảng 3. Kết quả đánh giá lại từng bộ trọng số tốt nhất trên 114 ảnh xác thực [2].*

| Phương án | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| Ảnh gốc | 93,85% | 90,15% | 91,96% | 90,31% | 63,74% |
| CLAHE | 93,86% | 90,37% | 92,08% | 88,52% | 63,22% |

Ở ngưỡng cố định, CLAHE giảm số lần bỏ sót từ 45 xuống 44 và giữ nguyên 27 FP, nên F1 tăng 0,12 điểm phần trăm. Tuy nhiên, AP50-95 của lớp không đeo giảm từ 58,10% xuống 57,06%, trong khi lớp đeo đúng gần như giữ nguyên. Theo tiêu chí mAP50-95 đã chọn trước, **Baseline** dẫn 0,52 điểm phần trăm và được dùng để đánh giá cuối cùng.

### 5.3. Kết quả trên tập kiểm thử

Sau khi kiểm tra mã SHA-256 và thứ tự lớp, em dùng `baseline/weights/best.pt` để đánh giá 113 ảnh kiểm thử. Trong 476 dự đoán, có 430 khung đúng và 46 khung thừa. Mô hình bỏ sót 55 trong 485 khuôn mặt có nhãn [3].

*Bảng 4. Số đếm theo lớp ở ngưỡng tin cậy 0,25 và IoU ghép khung 0,50 [3].*

| Lớp | Nhãn thật | Dự đoán | TP | FP | FN |
|---|---:|---:|---:|---:|---:|
| Đeo đúng | 406 | 392 | 359 | 33 | 47 |
| Không đeo | 79 | 84 | 71 | 13 | 8 |
| Tổng | 485 | 476 | 430 | 46 | 55 |

$$
\mathrm{Precision}=\frac{430}{476}\approx 90{,}34\% \qquad \mathrm{Recall}=\frac{430}{485}\approx 88{,}66\% \qquad \mathrm{F1}=\frac{2\times430}{476+485}\approx 89{,}49\%
$$

*Bảng 5. Chất lượng phát hiện trên tập kiểm thử. Hai cột cuối ở hàng tổng là mAP [3].*

| Lớp | Precision | Recall | F1 | AP50 | AP50-95 |
|---|---:|---:|---:|---:|---:|
| Đeo đúng | 91,58% | 88,42% | 89,97% | 93,20% | 64,99% |
| Không đeo | 84,52% | 89,87% | 87,12% | 91,48% | 59,79% |
| Tổng | 90,34% | 88,66% | 89,49% | 92,34% | 62,39% |

Với lớp không đeo, mô hình nhận đúng 71 trong 79 khuôn mặt thật, nhưng có 13 trong 84 dự đoán sai. Vì vậy, lớp này có Recall cao hơn lớp đeo đúng 1,45 điểm phần trăm, còn Precision thấp hơn 7,06 điểm phần trăm. Tỉ lệ báo sai cần được xem xét nếu dùng kết quả để phát cảnh báo.

So với tập xác thực, mAP50 tăng 2,03 điểm phần trăm trong khi mAP50-95 giảm 1,35 điểm. Sự thay đổi theo hai hướng cho thấy cần xem xét cả độ khớp vị trí khi đánh giá. Hai tập có thành phần ảnh khác nhau nên chênh lệch này chưa đủ để kết luận mô hình quá khớp.

### 5.4. Phân tích lỗi theo kích thước và độ sáng

*Bảng 6. Recall theo diện tích khung mặt và độ sáng của ảnh kiểm thử [3].*

| Nhóm khuôn mặt | Nhãn thật | Đúng | Bỏ sót | Recall |
|---|---:|---:|---:|---:|
| Dưới 1% diện tích ảnh | 289 | 243 | 46 | 84,08% |
| Từ 1% diện tích ảnh trở lên | 196 | 187 | 9 | 95,41% |
| Trong 25% ảnh tối nhất | 193 | 170 | 23 | 88,08% |
| Trong các ảnh còn lại | 292 | 260 | 32 | 89,04% |

Mỗi khuôn mặt thuộc một nhóm kích thước và một nhóm độ sáng. Chênh lệch Recall giữa hai nhóm kích thước là **11,33 điểm phần trăm**, lớn hơn chênh lệch 0,96 điểm giữa hai nhóm độ sáng. Mức xám trung bình toàn ảnh có thể khác đáng kể so với ánh sáng tại vùng mặt, nên kết quả này chỉ mô tả sự khác biệt quan sát được.


## 6. Hình minh họa dự đoán

Em vẽ lại các khung bao từ tọa độ nhãn thật ở bên trái và kết quả dự đoán ở bên phải. Màu **xanh ngọc** đánh dấu các cặp đúng (TP), màu **đỏ** đánh dấu những khuôn mặt bị bỏ sót (FN) và màu **vàng** đánh dấu các khung thừa (FP). Các số trên hai khung vàng ở Hình 5 là điểm tin cậy của mô hình [1, 3].

### 6.1. Ảnh 36 có đủ số khung nhưng sai hai khuôn mặt

![Trên ảnh 36 có chín nhãn thật và chín dự đoán. Hai khuôn mặt nhỏ chưa được ghép đúng.](figures/lab5/fig05_test_36.png)

*Hình 5. Cảnh siêu thị có 9 người đeo khẩu trang. Mô hình ghép đúng 7 khuôn mặt. Hai lỗi nằm ở phía sau, bên phải ảnh [1, 3].*

Khung có điểm 0,67 đạt IoU 0,747 nhưng bị gán nhãn không đeo khẩu trang. Khung có điểm 0,27 chỉ đạt IoU 0,415 với nhãn gần nhất nên được xếp vào nhóm lệch vị trí. Mỗi trường hợp đều tạo ra một FP và một FN. Nếu chỉ đối chiếu số người, cả hai lỗi này sẽ bị bỏ qua.

### 6.2. Ảnh 89 có nhiều khuôn mặt nhỏ ở xa

![Tại nhà ga, YOLO26s ghép đúng 21 trong 29 khuôn mặt và trả về 12 khung thừa.](figures/lab5/fig06_test_89.png)

*Hình 6. Trong cảnh nhà ga, cả 8 khuôn mặt bị bỏ sót đều có khung nhỏ hơn 1% diện tích ảnh. Các khung lớn ở hàng trước được phát hiện đúng [1, 3].*

Mô hình dự đoán 33 khung và ghép đúng 21 trong 29 khuôn mặt. Trong 12 khung thừa, 9 khung có IoU dưới 0,10 với mọi nhãn, 2 khung trùng dự đoán và 1 khung lệch vị trí. Một khung ít giao với nhãn thật vẫn có thể chứa người ở xa. Cần xem lại ảnh gốc và nhãn trước khi khẳng định đó là vùng nền.

## 7. Nhận xét và hạn chế

### 7.1. Đặc điểm lỗi của mô hình

Có 35 trong 113 ảnh kiểm thử chứa ít nhất một lỗi. Trong 46 dự đoán thừa, 29 khung có IoU dưới 0,10 với mọi nhãn, 11 khung trùng với một đối tượng đã được ghép, 4 khung nhầm lớp và 2 khung lệch vị trí. Riêng ảnh 89 đóng góp 12 dự đoán thừa. Vì thế, một vài cảnh đông người có thể ảnh hưởng đáng kể đến kết quả gộp [3].

Trên tập xác thực, Baseline bỏ sót 40 trong 281 khuôn mặt nhỏ và 5 trong 176 khuôn mặt còn lại. CLAHE chỉ giúp tăng số mặt nhỏ phát hiện đúng từ 241 lên 242. Với 25% ảnh có độ tương phản thấp nhất, số khuôn mặt phát hiện đúng lại giảm từ 97 xuống 96 trên tổng số 111. Chưa có bằng chứng cho thấy nên áp dụng CLAHE cho mọi ảnh [2].

### 7.2. Thử nghiệm trên ảnh và video bên ngoài

![Ảnh ngoài tập dữ liệu có một khuôn mặt đeo khẩu trang trắng trong điều kiện thiếu sáng.](figures/lab5/fig07_external_mask.png)

*Hình 7. Ảnh của Engin Akyurt trên Pexels và kết quả dự đoán ở ngưỡng 0,25. Khung xanh lá biểu thị lớp đeo khẩu trang với điểm tin cậy 0,34 [3, 8].*

Em thử thêm 5 ảnh ngoài bộ dữ liệu. Mô hình nhận ra một khuôn mặt đeo khẩu trang trong ảnh chân dung và một khuôn mặt không đeo trong mỗi ảnh bóng đá. Mô hình không trả về khung nào trên ảnh trái cây lẫn ảnh xe buýt, dù ảnh xe buýt có người. Với video gồm 1.719 khung hình, mô hình trả về hai khung bao ở 1.541 khung hình. Các tư liệu này chưa có nhãn chuẩn nên chỉ dùng để minh họa [3].

### 7.3. Tốc độ và phạm vi áp dụng

Sau 3 lượt khởi động trên Tesla T4, em đo từng ảnh và đồng bộ CUDA. Trung bình, tiền xử lý mất 2,04 ms, suy luận mất 18,90 ms và hậu xử lý mất 0,37 ms. Thời gian trung bình từ lúc gọi mô hình đến khi nhận kết quả trên CPU là **21,64 ms/ảnh**, tương đương 46,22 ảnh/giây [3]. Phép đo chưa tính thời gian đọc tệp, vẽ khung và hiển thị trên ứng dụng Streamlit.

Em mới huấn luyện mỗi phương án một lần với seed 42. Nguồn thu thập ban đầu và giấy phép của bộ dữ liệu chưa được xác minh đầy đủ. Dù đã kiểm tra ảnh trùng, dữ liệu còn thiếu thông tin về người và phiên chụp. Kết quả hiện tại cũng chưa cho biết mô hình phản ứng thế nào khi người trong ảnh đeo khẩu trang sai cách.

## 8. Đề xuất cải thiện

### 8.1. Ưu tiên khuôn mặt nhỏ và cảnh đông người

Trên tập xác thực, 40 trong 45 lần bỏ sót của Baseline thuộc nhóm mặt nhỏ. Em đề xuất giữ nguyên trọng số và thử đầu vào 640, 800 và 960 pixel trên cùng 114 ảnh. Cần so sánh Recall của mặt nhỏ, số khung thừa mỗi ảnh, mAP50-95 và thời gian xử lý trung vị.

### 8.2. Giảm báo sai ở lớp không đeo khẩu trang

Cần rà soát nhãn trên ảnh huấn luyện có người ở xa hoặc bị che mặt. Khi bổ sung ảnh, nên ưu tiên lớp không đeo và ghi rõ nguồn, điều kiện sáng, phiên chụp. Để giảm báo sai, có thể chọn ngưỡng tin cậy cho Precision cao nhất mà vẫn đạt mức Recall yêu cầu trên tập xác thực.

### 8.3. Kiểm tra độ ổn định và khả năng khái quát

Nên huấn luyện lại hai phương án với cùng một danh sách seed, giữ nguyên cách chia tập và báo cáo trung bình cùng độ lệch chuẩn của từng chỉ số. Sau khi chọn cấu hình trên tập xác thực, cần đánh giá thêm bằng ảnh có nhãn từ camera và phiên chụp mới.

### 8.4. Mở rộng đánh giá trên video

Ứng dụng Streamlit hỗ trợ ảnh, video và webcam. Để kiểm tra độ ổn định theo thời gian, có thể gán nhãn cho các đoạn video có người quay đầu hoặc đi qua nhau, rồi đếm số lần mất khung và đổi nhãn sai trên cùng một người. Cần đo cả độ trễ hiển thị trên thiết bị chạy ứng dụng.

## Kết luận

**YOLO26s trên ảnh gốc** đạt F1 là 89,49%, mAP50 là 92,34% và mAP50-95 là 62,39% trên tập kiểm thử. Với 46 trong 55 lần bỏ sót thuộc nhóm mặt nhỏ, hướng ưu tiên là tăng khả năng phát hiện khuôn mặt ở xa và kiểm soát số dự đoán thừa trong cảnh đông người.

## Tài liệu tham khảo

Ba notebook [1, 2, 3] nằm trong thư mục `notebooks/` của bài nộp. Kết quả gốc trên Kaggle cần quyền truy cập.

1. Nguyễn Quang Đông. [NB01 v1. Khảo sát và chuẩn bị dữ liệu phát hiện khẩu trang](https://www.kaggle.com/code/qgdong/cs406-mask-preparation-v2). Kaggle, mục 4 đến 12.
2. Nguyễn Quang Đông. [NB02 v2. Huấn luyện và thử nghiệm YOLO26s](https://www.kaggle.com/code/qgdong/cs406-mask-training). Kaggle, mục 1 đến 9.
3. Nguyễn Quang Đông. [NB03 v1. Đánh giá cuối cùng và dự đoán trên ảnh, video mới](https://www.kaggle.com/code/qgdong/cs406-mask-evaluation). Kaggle, mục 3 đến 7.
4. Ultralytics. [Cấu hình kiến trúc YOLO26, phiên bản 8.4.40](https://github.com/ultralytics/ultralytics/blob/v8.4.40/ultralytics/cfg/models/26/yolo26.yaml) và [mô tả các khối mạng](https://github.com/ultralytics/ultralytics/blob/v8.4.40/ultralytics/nn/modules/block.py).
5. Ultralytics. [Đầu phát hiện Detect](https://github.com/ultralytics/ultralytics/blob/v8.4.40/ultralytics/nn/modules/head.py#L26-L148) và [hàm mất mát E2ELoss](https://github.com/ultralytics/ultralytics/blob/v8.4.40/ultralytics/utils/loss.py#L1037-L1060), phiên bản 8.4.40.
6. OpenCV. [Histogram Equalization](https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html), mục Contrast Limited Adaptive Histogram Equalization.
7. Ultralytics. [Model Validation](https://docs.ultralytics.com/modes/val/), các tham số đánh giá và chỉ số phát hiện.
8. Engin Akyurt. [Woman Wearing a Face Mask](https://www.pexels.com/photo/woman-wearing-a-face-mask-6246771/). Pexels, ảnh số 6246771.
