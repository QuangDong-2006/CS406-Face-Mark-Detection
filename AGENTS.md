# AGENTS.md — Quy chuẩn viết Jupyter Notebook

Áp dụng cho Codex khi tạo hoặc chỉnh sửa notebook (`.ipynb`) trong repository đồ án CS406 **Face Mask Detection Using YOLO26**. Tài liệu quy định phạm vi làm việc, cách viết code, trình bày và bàn giao notebook; không tự đặt hướng nghiên cứu, thuật toán, thứ tự thực nghiệm hay pipeline. Người dùng cung cấp yêu cầu trong từng tác vụ.

## 1. Phạm vi làm việc và bối cảnh dự án

- Đọc yêu cầu, cấu trúc repository, `README.md`, `PROJECT_CONTEXT.md` và các file liên quan trước khi code. Đọc thêm `KAGGLE.md` khi tác vụ liên quan đến thực thi Kaggle.
- Chỉ tạo hoặc sửa file cần thiết trong phạm vi được yêu cầu. Không tự triển khai roadmap, thêm phương pháp, đổi mô hình, kiến trúc YOLO26s, thuật toán, hyperparameter hoặc chuyển giai đoạn.
- Không tạo thư mục gốc lồng không cần thiết. Không ghi đè file, dữ liệu, nhãn, checkpoint hoặc kết quả hiện có ngoài phạm vi đã được cho phép.
- Không chỉnh sửa, xóa hoặc di chuyển dữ liệu gốc trong `data/raw/`. Các xử lý được phép chỉ tạo dữ liệu dẫn xuất và ghi lại quyết định.
- Kiểm tra file sẵn có khi thiếu thông tin; nếu vẫn thiếu thông tin ảnh hưởng tính đúng đắn, nêu rõ điều cần xác nhận. Không suy đoán đường dẫn, schema, class ID hoặc thông số quan trọng.
- Không tự Git commit, Git push, công khai notebook hoặc thay đổi quyền truy cập. Được gửi phiên bản notebook private lên Kaggle để thực thi tác vụ theo mục 8.
- NB01 cũ đã hoàn tất trên Kaggle v6. Giữ bản cũ để đối chiếu. Bản viết lại chỉ dùng kết quả cũ khi ghi rõ nguồn và phiên bản. Không coi đó là output của bản mới.
- Giữ ba notebook nộp bài. NB01 mới là `notebooks/01_data_preparation_v2.ipynb`, thay cho bản tham khảo `01_data_preparation.ipynb` trong bộ nộp. Giữ tên NB02 và NB03. Chuẩn bị notebook, mã nguồn, báo cáo và tệp cần để tái lập theo từng tác vụ. Không cần slide.

### Cách làm việc từng phần

- Làm một mục mỗi lượt, giải thích để người dùng có thể tự trình bày rồi chờ người dùng đồng ý trước khi sang mục tiếp theo. Hỏi rõ trước khi chọn phương pháp hoặc thay đổi quy tắc chưa thống nhất.
- NB01 mới chỉ kiểm tra trùng cơ bản bằng nội dung file. Giữ nguyên các nhóm và split đã chốt. Không suy ra rằng kiểm tra trùng cơ bản phát hiện được ảnh gần giống.
- Có nội dung xử lý ảnh truyền thống. Thống nhất kỹ thuật với người dùng trước khi triển khai. Giải thích nguyên lý và minh họa trước/sau trên cùng ảnh train. Không tự áp dụng phép minh họa vào dữ liệu huấn luyện.
- Tách việc vận hành Kaggle và đóng gói khỏi nội dung học thuật. Chỉ chạy phần đã thống nhất.

## 2. Môi trường chạy Kaggle

- Viết Python tương thích Kaggle Notebook, không phụ thuộc đường dẫn Windows hoặc Google Colab. Local và Git là nguồn mã chính.
- `/kaggle/input` là dữ liệu đầu vào chỉ đọc; dùng `/kaggle/working` cho output được yêu cầu. Khi chạy local được phép, dùng đường dẫn tương đối từ gốc dự án hoặc cấu hình.
- Ưu tiên `pathlib.Path`; tập trung đường dẫn và tham số vào cell Configuration. Không hard-code tên dataset hoặc đường dẫn chưa xác nhận.
- Kiểm tra cấu trúc dataset, file, định dạng annotation, class mapping và artifact trước khi sử dụng. Không giả định output từ notebook khác hoặc phiên Kaggle trước vẫn tồn tại.
- Dataset YOLO local hiện được tài liệu ghi nhận tại `data/dataset/yolo26s_seed42_v1/data.yaml`; kiểm tra file và cấu hình thực tế trước khi dùng. Trên Kaggle, xác định đường dẫn tương ứng từ Input đã gắn, không dùng nguyên đường dẫn local.
- Chỉ yêu cầu GPU và thư viện thực sự cần. Nếu cần GPU, có cell kiểm tra thiết bị trước tác vụ nặng.
- Nếu cần cài thêm thư viện, tạo cell riêng và giải thích mục đích, phiên bản nếu đã xác định và yêu cầu Internet. Được chạy cell này trên Kaggle khi dependency thực sự cần cho tác vụ đang được giao; không tự cài package vào môi trường local.
- Không ghi token, API key hoặc thông tin đăng nhập vào notebook, log, chat hay Git. Không đưa dataset, weights hoặc runs vào Git.

## 3. Seed và tính đúng đắn khoa học

- Dùng `SEED = 42` cho thao tác ngẫu nhiên do notebook kiểm soát; khai báo trước lấy mẫu, khởi tạo hoặc huấn luyện. Không tự đổi seed.

```python
import random
import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
```

- Nếu dùng PyTorch, gọi `torch.manual_seed(SEED)` và `torch.cuda.manual_seed_all(SEED)` khi có CUDA. Truyền seed vào API hỗ trợ và cấu hình tính xác định phù hợp; giải thích giới hạn tái lập giữa thiết bị và phiên bản.
- Ghi môi trường, phiên bản thư viện và tham số quan trọng đối với thực nghiệm.
- Split hiện tại đã cố định theo manifest và `configs/data_preparation_decisions.json`. Không chia lại, tìm lại seed hoặc đổi thành phần Train/Validation/Test nếu chưa được yêu cầu rõ ràng; không chia lại chỉ để áp dụng seed.
- Hai lớp mục tiêu là `with_mask` và `without_mask`. Mapping đã ghi nhận là `with_mask=0`, `without_mask=1`; luôn đối chiếu `data.yaml`, annotation và cấu hình thay vì suy ra từ thứ tự tên.
- Quyết định đã duyệt gồm loại toàn bộ ảnh chứa `mask_weared_incorrect` và sửa các box biên phải đã được review trên bản dẫn xuất. Không tự mở rộng quyết định đó sang dữ liệu mới; nhãn ngoài phạm vi hoặc lỗi mới phải được báo cáo và chờ quyết định xử lý.
- Không dùng Test Set để tuning, chọn mô hình, ngưỡng hoặc định hướng cải tiến. EDA dùng train; phân tích lỗi và lựa chọn thực nghiệm dùng validation theo yêu cầu. Chỉ đánh giá test khi được yêu cầu sau khi chốt mô hình và protocol.
- Không gây Data Leakage. Trong tác vụ chuẩn bị dữ liệu được phép, kiểm tra trùng/nhóm liên quan và giữ quyết định có dấu vết. Không khẳng định độc lập mọi người hoặc nguồn chỉ dựa trên hash; ghi nhận giới hạn metadata nguồn/session.
- Không bịa số lượng ảnh, nguồn dataset, metrics hay kết quả. Thông tin chưa xác định ghi `TBD`.

## 4. Cấu trúc và trình bày notebook

- Đặt tên và section rõ ràng, theo quy ước repository và đúng nhiệm vụ được giao.
- Dùng Markdown tiếng Việt có dấu; thuật ngữ chuyên ngành, tên biến và hàm có thể dùng tiếng Anh.
- Mở đầu bằng mục tiêu, phạm vi, input và output dự kiến.
- Tổ chức theo thứ tự phụ thuộc để có thể chạy từ trên xuống dưới với kernel mới; không phụ thuộc trạng thái ẩn của phiên cũ.
- Mỗi code cell đảm nhận một nhiệm vụ rõ ràng. Tách thao tác độc lập; không gộp toàn bộ pipeline hoặc hàng trăm dòng xử lý vào một cell.
- Có Markdown giải thích trước từng code cell; cell import/cấu hình có thể giải thích ngắn. Không tạo notebook chỉ gồm code.
- Dùng tiêu đề tiếng Việt. Mỗi bước chính có Markdown ngắn, code, output và nhận xét dựa trên số liệu thực tế. Viết ở mức sinh viên năm 3, ưu tiên cell khoảng 5–25 dòng khi hợp lý. Chỉ tạo hàm khi giúp tái sử dụng hoặc làm rõ xử lý.

## 5. Markdown trước code cell

Viết ngắn gọn, chỉ chọn các ý cần thiết dưới đây để giải thích bước quan trọng,

- **Mục đích:** thực hiện việc gì và giải quyết vấn đề nào.
- **Lý do:** vì sao dùng phép xử lý hoặc thuật toán trong tác vụ hiện tại.
- **Nguyên lý:** cách hoạt động, các bước tính toán, công thức và ý nghĩa ký hiệu khi cần.
- **Input:** dữ liệu, kiểu dữ liệu, kích thước hoặc định dạng cần thiết.
- **Tham số:** ý nghĩa, tác động; phân biệt giá trị người dùng yêu cầu với giá trị mặc định.
- **Output:** biến/file tạo ra và cách đọc, kiểm tra kết quả.

Không bắt buộc lặp đủ sáu nhãn cho cell đơn giản. Tránh lý thuyết chung chung hoặc lặp máy móc comment.

## 6. Quy chuẩn code Python

- Ưu tiên code đơn giản, trực tiếp, dễ đọc và giải thích khi báo cáo; tránh abstraction không cần thiết.
- Tên biến/hàm tiếng Anh có ý nghĩa, dùng `snake_case`; hằng số cấu hình dùng `UPPER_CASE`. Tuân thủ PEP 8 và định dạng nhất quán.
- Comment tiếng Việt ở phần quan trọng, đặc biệt công thức, biến đổi dữ liệu, tọa độ, vòng lặp và điều kiện lọc; giải thích ý nghĩa hoặc lý do.
- Hàm phức tạp hoặc tái sử dụng cần docstring mô tả mục đích, input, output, tham số và giả định/ngoại lệ quan trọng. Dùng type hints khi hữu ích.
- Tránh magic numbers; đặt tên, giải thích tham số quan trọng và không tự đổi giá trị đã được xác định.
- Tái sử dụng helper hiện có; logic dùng chung đặt trong `src/` khi thuộc phạm vi tác vụ. Không tự tái cấu trúc repository hoặc chia nhiều module ngoài yêu cầu.
- NB01 mới viết trực tiếp phần xử lý chính trong notebook để giảng viên đọc được từng bước. Không nhúng nguyên module, manifest hoặc danh sách ảnh dài. Đọc danh sách từ file cấu hình đi kèm và giải thích các cột. Quy tắc đồng bộ helper nhúng chỉ áp dụng cho bản cũ.
- Kiểm tra import, khai báo biến và dependency giữa cell. Kiểm tra input và báo lỗi rõ ràng; không dùng `except: pass`, không âm thầm loại mẫu lỗi.
- Với bounding box, ghi rõ hệ tọa độ, đơn vị, quy ước biên và phép chuẩn hóa trước khi chuyển đổi; không tự clip hoặc sửa annotation chưa được duyệt.
- Hạn chế log dài; dùng thông báo ngắn, bảng thống kê hoặc progress bar phù hợp.

## 7. Output, hình ảnh và nhận xét

- Mỗi bước quan trọng nên có output kiểm tra phù hợp: shape, số mẫu, thống kê, ảnh minh họa hoặc kết quả trung gian trong phạm vi tác vụ.
- Biểu đồ có tiêu đề, trục, đơn vị và chú giải khi cần. Khi so sánh ảnh, dùng cùng ảnh gốc, cách hiển thị nhất quán và ghi phép xử lý/thông số.
- Khi dùng OpenCV/Matplotlib, chuyển BGR sang RGB nếu cần; giải thích hệ màu, dải pixel và dtype khi ảnh hưởng kết quả.
- Thực nghiệm phải có dữ liệu, thước đo và điều kiện so sánh nhất quán theo yêu cầu; không chọn cấu hình bằng test.
- Không tạo output, số liệu, biểu đồ giả hoặc khẳng định hiệu quả khi chưa chạy. Notebook chưa chạy chỉ nêu cách đọc kết quả và điều cần kiểm chứng; để nhận xét thực tế chờ output.
- Không ghi đè kết quả cũ khi chưa được phép. Nếu sửa code khiến output cũ không còn khớp, báo rõ và xử lý theo yêu cầu; output mới dùng run riêng để truy vết cấu hình.

## 8. Quy tắc chạy và bàn giao

- Được chủ động chạy notebook hoặc các cell cần thiết trên Kaggle để hoàn thành và kiểm chứng tác vụ đang được giao, không cần yêu cầu chạy riêng hay xác nhận lại cho từng lần chạy. Nếu người dùng chỉ yêu cầu viết/sửa code và không chạy, tuân thủ giới hạn đó. Yêu cầu chỉnh tài liệu không tự kéo theo việc chạy notebook.
- Thực thi notebook trên Kaggle, không chạy notebook hoặc training/inference local. Local dùng để chỉnh mã, kiểm tra tĩnh và kiểm thử nhẹ helper khi phù hợp với tác vụ.
- Quyền chạy không mở rộng phạm vi công việc: chỉ training, inference hoặc đánh giá khi các hoạt động đó thuộc nhiệm vụ được giao; không tự chạy toàn bộ roadmap. Được Run All khi mọi cell đều thuộc phạm vi tác vụ và các quyết định dữ liệu đã được phê duyệt.
- Ưu tiên input và weights đã có. Chỉ tải weights hoặc cài dependency trên Kaggle khi cần trực tiếp cho tác vụ; không tự tải thêm dataset hoặc thay đổi nguồn dữ liệu ngoài phạm vi được phép.
- Cho phép kiểm tra tĩnh: JSON/nbformat, cú pháp Python có xét riêng magic, thứ tự khai báo biến, đường dẫn cấu hình và Markdown/code. Không gọi kiểm tra tĩnh là kiểm thử thực tế.
- Bản mã nguồn notebook mới trước khi chạy có `execution_count: null` và `outputs: []` ở mọi code cell. Output thực tế được lưu theo run Kaggle; không điền output giả. Với notebook đã có output, tuân thủ quy tắc bảo toàn kết quả ở mục 7.
- Khi chạy notebook, thực hiện quy trình trong `KAGGLE.md`: kiểm tra dependency/input/cấu hình/cú pháp, chạy `python scripts/run_kaggle.py --notebook <file> --dry-run` trước khi gửi. Script hiện chỉ hỗ trợ Python thuần; xử lý giới hạn magic/shell rõ ràng.
- Dùng `python scripts/run_kaggle.py --notebook <file>` để thực thi, CPU mặc định; chỉ bật `--gpu` hoặc `--internet` khi cần cho tác vụ. Ưu tiên input đã có; đồng bộ dữ liệu chỉ trong phạm vi được phép. Giữ notebook/dataset mới private.
- Kiểm tra phiên đang chạy để tránh gửi trùng; dùng `--resume` khi gián đoạn. Theo dõi mỗi 30–60 giây tới kết quả cuối trong phạm vi phiên, không dừng ngay sau push.
- Khi lỗi, đọc `execution.log`, `events.jsonl` và traceback, sửa nguyên nhân local, kiểm tra rồi dùng `--retry <ID lần lỗi gần nhất>`. Tối đa 3 lần lại cho cùng yêu cầu; không tạo lần chạy mới để lách giới hạn. Mất kết nối tiếp tục đúng phiên bản; hết quota báo rõ và dừng, không tự đổi GPU/phương pháp.
- Mặc định giữ output trên Kaggle, kể cả khi chạy lại hoặc tiếp tục phiên. Theo dõi trạng thái và log. Chỉ tải output khi người dùng yêu cầu rõ ràng bằng cờ `--download`. Khi đó kiểm tra artifact, cấu hình và kết quả thực tế. Báo rõ giới hạn nếu chưa kiểm tra được file.
- Trước bàn giao, rà từ đầu đến cuối: không cell thừa, biến chưa định nghĩa, đường dẫn giả định không giải thích hoặc Markdown lệch code.
- Báo ngắn gọn file tạo/sửa, nội dung chính, thứ tự chạy, cấu hình cần xác nhận và giới hạn chưa kiểm chứng. Không tuyên bố chạy thành công nếu chỉ kiểm tra tĩnh.

## 9. Checklist trước khi hoàn thành

- [ ] Chỉ thực hiện đúng nhiệm vụ và file trong phạm vi được giao.
- [ ] Notebook tương thích Kaggle; đường dẫn, input và cấu hình đã kiểm tra hoặc ghi rõ điều cần xác nhận.
- [ ] Dùng seed 42 cho thao tác ngẫu nhiên liên quan; bảo toàn split và mapping đã duyệt.
- [ ] Có Markdown tiếng Việt trước từng code cell, chia cell hợp lý, comment/docstring cần thiết.
- [ ] Có kiểm tra input, output trung gian và hướng dẫn đọc kết quả phù hợp.
- [ ] Không tự đổi dữ liệu, nhãn, mô hình, thuật toán, tham số hoặc hướng nghiên cứu.
- [ ] Không dùng test để tuning hoặc chọn mô hình; không bịa kết quả/nhận xét.
- [ ] Notebook được thực thi trên Kaggle trong đúng phạm vi tác vụ, hoặc ghi rõ lý do chưa chạy; phân biệt kiểm tra tĩnh với kết quả chạy thật.
- [ ] Không ghi đè artifact ngoài phạm vi cho phép, lộ bí mật, tự commit/push hoặc đổi quyền truy cập.
