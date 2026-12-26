"""Offline Person Upper-Garment Segmentation inference wrapper (Male Strict-Pose YOLO26s-seg)."""
from pathlib import Path
import hashlib
import threading
import cv2

ROOT = Path(__file__).resolve().parent
MALE_WEIGHTS = ROOT / 'upper_runs/train_upper_male_strictaug/weights/best.pt'
LEGACY_WEIGHTS = ROOT / 'upper_runs/train_upper/weights/best.pt'


def resolve_upper_weights():
    """Prefer the retrained male strict-pose checkpoint; keep legacy baseline as fallback."""
    for candidate in (
        MALE_WEIGHTS,
        ROOT / 'upper_runs/train_upper_male/weights/best.pt',
        LEGACY_WEIGHTS,
    ):
        if candidate.is_file():
            return candidate
    return MALE_WEIGHTS


WEIGHTS = resolve_upper_weights()


class Upper:
    """Thread-safe lazy loader for single-class `upper` YOLO26s-seg person garment segmentation."""

    def __init__(self, weights_path=None):
        self.size, self.conf = 512, 0.35
        self.weights_path = Path(weights_path) if weights_path else None
        self.net = None
        self.device = 'cpu'
        self.label = 'CPU'
        self.sha = None
        self.lock = threading.RLock()

    def load(self):
        with self.lock:
            if self.net is not None:
                return
            wpath = self.weights_path or resolve_upper_weights()
            if not wpath.is_file():
                raise ValueError(f'Thiếu checkpoint segmentation: {wpath}')
            import torch
            from ultralytics import YOLO
            self.device = 0 if torch.cuda.is_available() else 'cpu'
            self.label = torch.cuda.get_device_name(0) if self.device == 0 else 'CPU'
            self.weights_path = wpath
            self.sha = hashlib.sha256(wpath.read_bytes()).hexdigest()
            net = YOLO(str(wpath))
            if net.task != 'segment' or net.names != {0: 'upper'}:
                raise ValueError('Cần checkpoint segmentation một lớp upper.')
            self.net = net

    def predict(self, bgr):
        """Return `(bool_mask[H,W], confidence)` for a single upright frontal person image (BGR)."""
        with self.lock:
            self.load()
            r = self.net.predict(
                source=bgr,
                imgsz=self.size,
                conf=self.conf,
                device=self.device,
                retina_masks=True,
                verbose=False,
            )[0]
            n = 0 if r.masks is None else len(r.masks.data)
            if n != 1:
                raise ValueError(f'Phát hiện {n} vùng áo. Chọn ảnh một người chính diện hoặc dùng chế độ thủ công.')
            m = r.masks.data[0].cpu().numpy() > 0.5
            if m.shape != bgr.shape[:2]:
                m = cv2.resize(m.astype('uint8'), bgr.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
            return m, float(r.boxes.conf[0])


upper = Upper()
