# Chạy notebook CS406 trên Kaggle từ VS Code

Mở terminal PowerShell ở gốc repository. Dùng Python 3.11 trở lên với cùng interpreter đã cài CLI. Máy hiện tại đã thử với Python 3.14 và kaggle 2.2.5. Script gọi trực tiếp client của gói CLI nên không cần thêm kaggle.exe vào PATH.

## Xác thực

Trên máy mới, chạy `python -m pip install kaggle==2.2.5 nbformat`. Tại [Kaggle Settings](https://www.kaggle.com/settings), tạo API token và lưu riêng chuỗi token bằng trình soạn thảo trong `%USERPROFILE%\.kaggle\api_kaggle.txt`. Có thể đặt KAGGLE_TOKEN_FILE trỏ đến file ngoài repository. KAGGLE_API_TOKEN có sẵn trong môi trường được ưu tiên. Không nhập token vào chat, notebook, terminal history hay Git. Nếu lỗi 401, kiểm tra token và tài khoản. Với 403, kiểm tra quyền đọc input hoặc quyền dùng tài nguyên.

## Chạy và tiếp tục

Mặc định chỉ theo dõi trạng thái và log. Output giữ trên Kaggle. Chỉ khi có yêu cầu tải, thêm `--download` vào lệnh chạy hoặc dùng `--resume ID --download` cho phiên đã hoàn tất. Cờ `--archive` chỉ chọn cách tải, không tự bật tải. Các ví dụ NB01 dưới đây dành cho bản cũ.

```powershell
python scripts/run_kaggle.py --notebook scripts/smoke/cpu_smoke.ipynb
python scripts/run_kaggle.py --notebook notebooks/01_data_preparation_v2.ipynb --dry-run
python scripts/run_kaggle.py --notebook notebooks/01_data_preparation_v2.ipynb
python scripts/run_kaggle.py --notebook notebooks/01_data_preparation_v2.ipynb --status
python scripts/run_kaggle.py --notebook notebooks/01_data_preparation_v2.ipynb --resume
```

Mỗi lệnh chạy mới tạo phiên bản riêng trên Kaggle. Chỉ chạy dòng cần dùng. Với --dry-run, script kiểm tra schema, kernel Python, cú pháp và liệt kê import, không gửi notebook. Cần đối chiếu package với môi trường Kaggle, đặc biệt khi thêm thư viện mới. CLI kiểm tra quyền truy cập nguồn trước push. Notebook chỉ có Markdown sẽ bị chặn. Script hỗ trợ code Python thuần, chưa xử lý magic hoặc lệnh shell trong cell.

Bốn cấu hình nằm trong `configs/kaggle/<tên file bỏ .ipynb>/kernel-metadata.json`. File code được ghép với metadata vào thư mục push riêng. Để thêm notebook khác, sao chép cấu hình tương ứng và đổi id, title, code_file, nguồn input. Không dùng lại slug của dự án khác. CPU và tắt Internet là mặc định. --gpu yêu cầu GPU và --internet yêu cầu kết nối mạng, việc cấp tài nguyên phụ thuộc Kaggle. Ví dụ khi notebook 02 đã có code và được phép train

```powershell
python scripts/run_kaggle.py --notebook notebooks/02_training_and_experiments.ipynb --gpu
```

Notebook 01 dùng dataset đã có `qgdong/maskfacedataset` (công khai khi kiểm tra). Notebook 02 nhận output 01, notebook 03 nhận output 01 và 02. Trước khi train, kiểm tra phiên bản output được gắn, yêu cầu handoff có trạng thái dataset_exported_and_validated và có dataset/data.yaml. COMPLETE của Kaggle có thể chỉ là audit_only. Xem các quyết định ở phần 5 notebook 01. Không tự xử lý nhãn lạ hoặc chia tập.

## Lịch sử, lỗi và tải lại

Mỗi lần chạy lưu tại `runs/kaggle/<tên>/<ID thời gian UTC>/`. Thư mục push chứa mã đã bỏ output cũ cùng cấu hình. state.json ghi version, SHA-256, trạng thái và số lần retry. events.jsonl ghi các lần kiểm tra. execution.log lưu log khi Kaggle cung cấp. output chứa file tải về gồm cả model nếu có. summary.json ghi kiểm tra smoke, handoff hoặc dòng metrics cuối. Dòng cuối không nhất thiết là checkpoint tốt nhất.

Mặc định kiểm tra mỗi 40 giây, tùy chỉnh bằng --interval 30 đến 60. --status đọc trạng thái và log một lần. --resume theo dõi lần gần nhất hoặc --resume ID cho phiên bản cũ, kể cả khi cần tải lại sau mất mạng. Tắt máy không hủy phiên Kaggle. Script không chạy nền khi máy tắt. Nếu mất mạng ngay lúc push và chưa có state.json, kiểm tra lịch sử trên Kaggle trước khi gửi lại. Nếu push.lock còn lại sau khi tiến trình bị tắt đột ngột, kiểm tra PID trong file và trạng thái Kaggle trước khi xóa khóa cũ.

Khi lỗi, Codex đọc log, sửa code local và dùng --retry ID của lần lỗi gần nhất với các cờ tài nguyên cần thiết. Tối đa 3 lần chạy lại sau lần đầu. Script không tự viết lại mã khi chạy độc lập. Hết quota thì dừng, kiểm tra tài nguyên Kaggle rồi tiếp tục khi được cấp lại. Không tự chuyển sang GPU khác hoặc gửi trùng.

## Dataset riêng tư

Chỉ dùng khi cần đồng bộ nguồn mới đã được phép. Chọn đúng thư mục chứa dữ liệu, tránh đưa cả repository vào. Thay tên, giấy phép đã xác minh và slug trong ví dụ. Thử với --dry-run trước rồi bỏ cờ để gửi. Không dùng token trong thư mục dữ liệu.

```powershell
python scripts/kaggle_dataset.py create --folder data/processed --id qgdong/cs406-mask-private --title "CS406 Mask Private" --license "LICENSE_ID" --dry-run
python scripts/kaggle_dataset.py version --folder data/processed --id qgdong/cs406-mask-private --notes "Cập nhật annotation đã duyệt" --dry-run
```

Công cụ chỉ tạo private và chỉ cập nhật khi xác minh được dataset riêng tư của chủ tài khoản. Dùng thư mục tạm, nén thư mục con theo cơ chế zip của CLI, giữ phiên bản cũ và ghi danh sách hash vào runs/kaggle/datasets. Cần đủ dung lượng cho bản tạm. Chờ Kaggle xử lý xong, kiểm tra cây file rồi cập nhật dataset_sources của notebook nếu đổi nguồn. Chạy notebook không tự đẩy dữ liệu local lên. Các thư mục runs và file xác thực được Git bỏ qua.


## Notebook 01 hoàn tất và tải archive

Notebook 01 đã tạo dataset YOLO, manifest cố định và EDA train. Các quyết định Codex đã được
người dùng ủy quyền lựa chọn. Lần chạy thành công là Kaggle version 5, dataset local tại
data/dataset/yolo26s_seed42_v1/data.yaml. Không tự chia lại khi chạy các notebook tiếp theo.
Dùng --archive khi chạy notebook 01 để tải nb01_artifacts.zip, kiểm tra SHA256 từng artifact
và giải nén an toàn. --resume sẽ nhớ tùy chọn này từ state.json. Tính năng archive chỉ dùng
với notebook có cell đóng gói tương ứng. File gốc trên Kaggle vẫn được giữ để attach Input.
