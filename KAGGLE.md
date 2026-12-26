# Tái lập ba notebook trên Kaggle

Để đọc kết quả, mở [bản HTML ngoại tuyến](output/Lab5_24520310_Notebooks.html) hoặc các tệp trong [notebooks](notebooks/). Các bước sau dùng khi muốn chạy lại thí nghiệm. Nên chạy trên bản sao để giữ nguyên đầu ra đã lưu.

## Dữ liệu và thứ tự chạy

| Notebook | Đầu vào cần gắn trong Kaggle Input | Thiết lập |
| --- | --- | --- |
| [NB01 v1](notebooks/01_data_preparation_v2.ipynb) | [Bộ dữ liệu ảnh và XML](https://www.kaggle.com/datasets/qgdong/maskfacedataset) cùng đầu ra [bản chuẩn bị dữ liệu tham chiếu v6](https://www.kaggle.com/code/qgdong/cs406-mask-data-preparation) | CPU, tắt Internet |
| [NB02 v2](notebooks/02_training_and_experiments.ipynb) | Đầu ra [NB01 v1](https://www.kaggle.com/code/qgdong/cs406-mask-preparation-v2) | GPU, bật Internet |
| [NB03 v1](notebooks/03_final_evaluation_and_inference.ipynb) | Đầu ra [NB01 v1](https://www.kaggle.com/code/qgdong/cs406-mask-preparation-v2) và [NB02 v2](https://www.kaggle.com/code/qgdong/cs406-mask-training) | GPU, bật Internet |

Các đầu vào trên Kaggle có thể cần quyền truy cập của chủ sở hữu. Gói nộp có trọng số Baseline và kết quả đã lưu. Để chạy lại từ đầu vẫn cần các đầu vào ở bảng trên.

1. **NB01** đọc `images/` và `annotations/` trong `DATASET_DIR`. Kiểm tra đường dẫn ở mục 3.2 nếu gắn bộ dữ liệu bằng tài khoản khác. `REFERENCE_ID` là `20261220T215352Z_01f994b5`, dùng để tìm danh sách chia tập và các chỉnh sửa đã duyệt. Đầu ra mới chứa `handoff_nb01.json`, `manifest.csv`, `dataset/data.yaml` cùng ảnh và nhãn YOLO.
2. **NB02** dùng `NB01_RUN = "20261221T000415684690Z"`. Chỉ gắn một bản dữ liệu tương ứng. Hai nhánh dùng YOLO26s, seed 42, ảnh đầu vào 640 px, batch 16 và tối đa 100 epoch. Kết quả đã nộp nằm trong `nb02_20261221_085843/`, gồm `comparison.csv`, `handoff_nb02.json` và `baseline/weights/best.pt`.
3. **NB03** đặt `RUN_ID` trùng `NB01_RUN` và kiểm tra `CHECKSUM` với `sha256` trong `handoff_nb02.json`. Bản đã nộp đánh giá Baseline trên ảnh gốc. Kết quả nằm tại `results/20261221T115817099622Z/`. Phần minh họa tải tư liệu bên ngoài và dùng FFmpeg để ghi video.

Nếu chạy NB01 lại, thay mã lần chạy bằng tên thư mục mới ở cả NB02 và NB03. Nếu huấn luyện lại, chỉ cập nhật mã kiểm tra trọng số sau khi xác nhận mô hình được chọn trên tập xác thực. NB03 hiện kiểm tra rõ nhánh Baseline và phương án xử lý ảnh. Kết quả mới cần được đối chiếu riêng với phần nhận xét có sẵn.

Môi trường đã dùng cho NB02 và NB03 gồm Tesla T4, Python 3.13.16, PyTorch 2.11.0+cu130, Ultralytics 8.4.40 và OpenCV 4.14.0. Thời gian chạy phụ thuộc thiết bị và phiên bản thư viện.

## Kiểm tra mã tại máy

Các lệnh `--dry-run` dưới đây kiểm tra định dạng notebook, cú pháp Python và cấu hình. Chúng không gửi bài lên Kaggle, không chạy mô hình và không xóa kết quả trong tệp gốc.

```powershell
python -m pip install "nbformat>=5.10,<6"
python scripts/run_kaggle.py --notebook notebooks/01_data_preparation_v2.ipynb --dry-run
python scripts/run_kaggle.py --notebook notebooks/02_training_and_experiments.ipynb --gpu --internet --dry-run
python scripts/run_kaggle.py --notebook notebooks/03_final_evaluation_and_inference.ipynb --gpu --internet --dry-run
```

## Gửi phiên bản riêng tư bằng dòng lệnh

Cài `kaggle==2.2.5` nếu dùng `scripts/run_kaggle.py` để gửi mã. Cấu hình biến môi trường `KAGGLE_API_TOKEN` hoặc đặt tệp xác thực ở `~/.kaggle/api_kaggle.txt` bên ngoài thư mục bài. Tên tài khoản cần khớp với chủ sở hữu trong `configs/kaggle/<tên notebook>/kernel-metadata.json`. Khi dùng tài khoản riêng, cập nhật mã notebook và nguồn dữ liệu theo quyền truy cập thực tế.

Chỉ bỏ `--dry-run` khi muốn gửi phiên bản mới và sử dụng tài nguyên Kaggle. Giữ `--gpu --internet` cho NB02 và NB03 vì tham số dòng lệnh ghi đè hai giá trị này trong cấu hình. Script xóa kết quả khỏi bản sao gửi đi và lưu trạng thái tại `runs/kaggle/`. Sau khi đã gửi, dùng `--status` để kiểm tra hoặc `--resume` để tiếp tục theo dõi cùng lần chạy.
