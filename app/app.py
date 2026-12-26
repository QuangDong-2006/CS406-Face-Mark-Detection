"""Chạy từ gốc dự án bằng python -m streamlit run app/app.py."""
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from detection import Detector, SHA256, WEIGHTS, process_video

st.set_page_config(page_title="Nhận diện khẩu trang · CS406", page_icon="😷", layout="wide")
st.markdown("""<style>
.block-container{max-width:1160px;padding-top:3.5rem}
[data-testid="stMetric"]{border:1px solid #8799a844;border-radius:14px;padding:14px 18px}
[data-testid="stMetricValue"]{font-weight:650}
.course{letter-spacing:.14em;font-size:.8rem;color:#159988;font-weight:700}
</style><div class="course">CS406 &nbsp; / &nbsp; XỬ LÝ ẢNH</div>""", unsafe_allow_html=True)
st.title("Nhận diện khẩu trang")
st.caption("YOLO26s  ·  Ảnh gốc  ·  🟢 Có khẩu trang     🔴 Không đeo khẩu trang")


@st.cache_resource(show_spinner="Đang nạp YOLO26s…")
def load_model(digest, _content):
    if digest != SHA256:
        raise ValueError("Tệp không khớp với Baseline đã chọn tại NB02.")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "best.pt"
        path.write_bytes(_content)
        return Detector(path)


def stats(counts):
    for col, title, value in zip(st.columns(3), ["Khuôn mặt", "Có khẩu trang", "Không đeo"],
                                 [sum(counts), *counts]):
        col.metric(title, value)


def photo(model):
    upload = st.file_uploader("Chọn ảnh để nhận diện", type=["jpg", "jpeg", "png", "webp"])
    if not upload:
        return
    with Image.open(upload) as image:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    annotated, counts = model.predict(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    stats(counts)
    left, right = st.columns(2)
    left.image(rgb, caption="Ảnh gốc", width="stretch")
    right.image(annotated, channels="BGR", caption="Kết quả nhận diện", width="stretch")
    if not sum(counts):
        st.info("Không phát hiện khuôn mặt ở ngưỡng tin cậy 0,25.")
    st.download_button("Tải ảnh kết quả", cv2.imencode(".png", annotated)[1].tobytes(),
                       "nhan_dien.png", "image/png", on_click="ignore")


def video(model):
    upload = st.file_uploader("Chọn video", type=["mp4", "mov", "avi", "mkv"])
    st.caption("Video kết quả không có âm thanh. Số đếm tính riêng từng khung hình.")
    if not upload or not st.button("Phân tích video", type="primary"):
        return
    progress = st.empty()
    view = st.empty()

    def preview(image, counts, current, total):
        progress.caption(f"Khung {current} / {total or '?'} · Có khẩu trang {counts[0]} · Không đeo {counts[1]}")
        view.image(image, channels="BGR", width="stretch")

    with TemporaryDirectory() as folder:
        source = Path(folder) / ("input" + Path(upload.name).suffix)
        output = Path(folder) / "output.mp4"
        source.write_bytes(upload.getbuffer())
        rows = process_video(source, output, model.predict, preview)
        progress.success(f"Đã xử lý {len(rows)} khung hình.")
        table = pd.DataFrame(rows, columns=["frame", "seconds", "with_mask", "without_mask", "total"])
        st.line_chart(table, x="seconds", y=["with_mask", "without_mask"],
                      x_label="Thời gian (giây)", y_label="Số khuôn mặt", color=["#139770", "#dc3545"])
        a, b = st.columns(2)
        a.download_button("Tải video MP4", output.read_bytes(), "nhan_dien.mp4", "video/mp4", on_click="ignore")
        b.download_button("Tải bảng đếm CSV", table.to_csv(index=False), "so_luong.csv", "text/csv",
                          on_click="ignore")


def webcam(model):
    st.caption("Dùng camera trên máy chạy ứng dụng. Khung hình chỉ hiển thị trực tiếp.")
    camera_id = st.number_input("Thiết bị camera", 0, 10, 0)
    if not st.toggle("Bật webcam", key="camera_live"):
        return
    cap = cv2.VideoCapture(camera_id)
    try:
        if not cap.isOpened():
            st.error("Không mở được webcam. Kiểm tra quyền camera và số thiết bị.")
            return
        view = st.empty()
        count = st.empty()
        while True:
            ok, frame = cap.read()
            if not ok:
                st.warning("Không nhận được khung hình từ webcam.")
                break
            result, counts = model.predict(frame)
            view.image(result, channels="BGR", width="stretch")
            count.markdown(f"**{sum(counts)} khuôn mặt** · Có khẩu trang {counts[0]} · Không đeo {counts[1]}")
    finally:
        cap.release()


with st.sidebar:
    st.subheader("Mô hình")
    st.write("YOLO26s · Baseline")
    st.caption("Đầu vào 640 px · Confidence 0,25 · IoU 0,70")
    st.markdown("[Mở output NB02 trên Kaggle](https://www.kaggle.com/code/qgdong/cs406-mask-training/output)")
    if WEIGHTS.is_file():
        content = WEIGHTS.read_bytes()
    else:
        weights = st.file_uploader("Chọn baseline/weights/best.pt", type="pt")
        content = weights.getvalue() if weights else None
    st.divider()
    st.caption("Khuôn mặt nhỏ, bị che hoặc ở xa có thể bị bỏ sót. Số đếm là số hộp mô hình phát hiện.")

mode = st.radio("Nguồn hình ảnh", ["Ảnh", "Video", "Webcam"], horizontal=True)
if not content:
    st.info("Để bắt đầu, chọn tệp best.pt của Baseline trong thanh bên hoặc đặt tệp ở models/trained/best.pt.")
    st.stop()
try:
    model = load_model(hashlib.sha256(content).hexdigest(), content)
    st.sidebar.success("Đã nạp mô hình · " + ("GPU" if model.device == 0 else "CPU"))
    {"Ảnh": photo, "Video": video, "Webcam": webcam}[mode](model)
except Exception as exc:
    st.error(f"Không thể xử lý. {exc}")
