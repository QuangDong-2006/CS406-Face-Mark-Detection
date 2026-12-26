"""Suy luận bằng checkpoint đã chốt tại NB02, ảnh đầu vào theo BGR."""
from pathlib import Path
import hashlib
import threading

import cv2
import numpy as np


WEIGHTS = Path(__file__).resolve().parents[1] / "models/trained/best.pt"
SHA256 = "6e38a45a53f1cd86e01b6e9584930b7bd15f3b1b50aee69dde1a4a9ee735e5fb"
NAMES = {0: "with_mask", 1: "without_mask"}
COLORS = [(65, 183, 17), (37, 42, 222)]


class Detector:
    def __init__(self, path):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
                raise ValueError("Cần đúng baseline/weights/best.pt của NB02 phiên bản 2.")
        import torch
        from ultralytics import YOLO

        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.model = YOLO(str(path))
        if self.model.names != NAMES:
            raise ValueError("Thứ tự lớp khác NB02.")
        self.lock = threading.Lock()

    def predict(self, frame):
        with self.lock:
            result = self.model.predict(frame, imgsz=640, conf=0.25, iou=0.7,
                                        device=self.device, verbose=False, save=False)[0]
            boxes = result.boxes.data.cpu().numpy()
        return draw(frame, boxes)


def draw(frame, boxes):
    """Vẽ hộp xyxy và đếm theo lớp, không sửa ảnh gốc."""
    canvas = frame.copy()
    counts = [0, 0]
    h, w = frame.shape[:2]
    scale = max(0.38, min(0.9, w / 1500))
    for x1, y1, x2, y2, score, cls in boxes:
        idx = int(cls)
        counts[idx] += 1
        color = COLORS[idx]
        x, y, right, bottom = np.rint([x1, y1, x2, y2]).astype(int)
        cv2.rectangle(canvas, (x, y), (right-1, bottom-1), color, max(2, round(scale*4)))
        label = f"{NAMES[idx]} {score:.0%}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), base = cv2.getTextSize(label, font, scale, 1)
        left = max(0, min(x, w-tw-8))
        top = y-th-base-7 if y >= th+base+7 else y
        cv2.rectangle(canvas, (left, top), (left+tw+8, top+th+base+7), color, -1)
        cv2.putText(canvas, label, (left+4, top+th+3), font, scale, (255,255,255), 1, cv2.LINE_AA)
    return canvas, counts


def process_video(src, dest, detect, preview):
    """Ghi MP4 không âm thanh, trả về số hộp trên từng khung theo thời gian."""
    cap = cv2.VideoCapture(str(src))
    writer = None
    rows = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError("Không đọc được video hoặc FPS. Hãy thử MP4 khác.")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if writer is None:
                size = (frame.shape[1], frame.shape[0])
                writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                if not writer.isOpened():
                    raise RuntimeError("Không thể ghi video MP4.")
            image, counts = detect(frame)
            writer.write(image)
            rows.append([len(rows), round(len(rows)/fps, 4), *counts, sum(counts)])
            if len(rows) == 1 or len(rows) % 5 == 0:
                preview(image, counts, len(rows), total)
        if not rows or (total > 0 and len(rows) < total - 1):
            raise ValueError(f"Video bị gián đoạn sau {len(rows)}/{total} khung.")
        return rows
    finally:
        cap.release()
        if writer is not None:
            writer.release()
