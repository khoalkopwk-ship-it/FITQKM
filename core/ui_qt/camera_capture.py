"""FaceID-style Conditional Person Camera Capture Dialog (PySide6 + OpenCV + YOLO26n-pose).

Matches user-approved specification:
- Minimalist standing-human silhouette cutout with frosted dark scrim outside the guide (FaceID style).
- Binary high-clarity visual feedback:
  * Invalid / out of silhouette -> RED outline + "KHÔNG HỢP LỆ" + actionable guidance + shutter locked.
  * Valid (completely inside silhouette AND passes FITQKM pose rules) -> GREEN FaceID-style sweeping
    perimeter progress ring around the silhouette.
- Auto-capture toggle switch:
  * Auto-capture ON  -> automatically captures when the green ring completes (~1.8s hold), no manual click needed.
  * Auto-capture OFF -> purely manual capture (green ring still sweeps when valid; user clicks button or presses Space).
- Default 3:4 portrait crop ON (toggleable) for optimal CatVTON/Try-On framing.
- Default 17-keypoint skeleton overlay OFF (toggleable) for a clean FaceID viewport.
"""
from datetime import datetime
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
from PySide6.QtCore import Qt, QPointF, QRectF, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.human_analysis.body import pose_model
from core.human_analysis.capture_guide import (
    CaptureEvaluation,
    SilhouetteGeometry,
    build_silhouette_geometry,
    crop_clean_capture,
    evaluate_live_capture_pose,
)
from core.ui_qt.editors import SKELETON_EDGES
from core.ui_qt.stage import ToggleSwitch
from core.ui_qt.theme import COLORS, np_to_qpixmap, svg_icon, ui_font

ROOT = Path(__file__).resolve().parents[2]
CAPTURES_DIR = ROOT / "captures"


def _smooth_closed_path(points: np.ndarray, map_fn) -> QPainterPath:
    """Build a smooth closed vector path from contour vertices using midpoint quadratic curves."""
    n = len(points)
    path = QPainterPath()
    if n < 3:
        return path
    cpts = [map_fn(float(points[i, 0]), float(points[i, 1])) for i in range(n)]
    start = QPointF(0.5 * (cpts[-1].x() + cpts[0].x()), 0.5 * (cpts[-1].y() + cpts[0].y()))
    path.moveTo(start)
    for i in range(n):
        p_cur = cpts[i]
        p_nxt = cpts[(i + 1) % n]
        mid = QPointF(0.5 * (p_cur.x() + p_nxt.x()), 0.5 * (p_cur.y() + p_nxt.y()))
        path.quadTo(p_cur, mid)
    path.closeSubpath()
    return path


class _CameraPoseWorker(QThread):
    """Background webcam reader + YOLO26n-pose + live FaceID silhouette evaluator."""

    frameReady = Signal(object, object, object, object)  # rgb_u8, pose_info, eval_res, geom
    cameraError = Signal(str)
    cameraOpened = Signal(int, int)

    def __init__(self, camera_index: int = 0, mirror: bool = True, strict_studio: bool = False, parent=None):
        super().__init__(parent)
        self.camera_index = int(camera_index)
        self.mirror = bool(mirror)
        self.strict_studio = bool(strict_studio)
        self._running = True
        self._paused = False

    def set_mirror(self, on: bool):
        self.mirror = bool(on)

    def set_strict_studio(self, on: bool):
        self.strict_studio = bool(on)

    def set_paused(self, paused: bool):
        self._paused = bool(paused)

    def stop(self):
        self._running = False
        self.wait(2500)

    def _open_capture(self):
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def run(self):
        try:
            pose_model.load()
        except Exception as e:
            self.cameraError.emit(f"Không nạp được mô hình YOLO26n-pose: {e}")
            return

        cap = self._open_capture()
        if cap is None:
            self.cameraError.emit(
                f"Không mở được Camera #{self.camera_index}. Hãy kiểm tra kết nối webcam, quyền truy cập camera "
                "hoặc chọn thiết bị camera khác."
            )
            return

        opened_emitted = False
        geom: SilhouetteGeometry | None = None
        last_shape = None
        fail_reads = 0

        try:
            while self._running:
                if self._paused:
                    self.msleep(40)
                    continue
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    fail_reads += 1
                    if fail_reads >= 25:
                        self.cameraError.emit("Mất tín hiệu từ webcam. Hãy kiểm tra kết nối và bấm Kết nối lại.")
                        break
                    self.msleep(20)
                    continue
                fail_reads = 0

                if self.mirror:
                    bgr = cv2.flip(bgr, 1)

                h, w = bgr.shape[:2]
                if not opened_emitted:
                    self.cameraOpened.emit(w, h)
                    opened_emitted = True
                if last_shape != (h, w):
                    geom = build_silhouette_geometry((h, w))
                    last_shape = (h, w)

                pose_info = pose_model.predict(bgr, conf=0.25)
                eval_res = evaluate_live_capture_pose(
                    pose_info, (h, w), geom=geom, strict_studio=self.strict_studio
                )
                rgb = np.ascontiguousarray(bgr[:, :, ::-1])
                self.frameReady.emit(rgb, pose_info, eval_res, geom)
                self.msleep(8)
        except Exception as e:
            self.cameraError.emit(f"Lỗi luồng camera: {e}")
        finally:
            cap.release()


class _FaceIdGuideCanvas(QWidget):
    """High-DPI QPainter viewport rendering live camera + FaceID human silhouette cutout + green sweep."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(640, 440)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._pix: QPixmap | None = None
        self._frame_w = 0
        self._frame_h = 0
        self._pose: dict | None = None
        self._eval: CaptureEvaluation | None = None
        self._geom: SilhouetteGeometry | None = None
        self._hold_progress = 0.0
        self._auto_capture = True
        self._show_skeleton = False  # Clean FaceID viewport by default
        self._show_crop_guides = True
        self._review_pix: QPixmap | None = None
        self._error_msg = ""
        self._flash_alpha = 0.0

    def set_live_frame(self, rgb: np.ndarray, pose_info: dict, eval_res: CaptureEvaluation,
                       geom: SilhouetteGeometry, hold_progress: float, auto_capture: bool):
        self._review_pix = None
        self._error_msg = ""
        self._frame_h, self._frame_w = rgb.shape[:2]
        self._pix = np_to_qpixmap(rgb)
        self._pose = pose_info
        self._eval = eval_res
        self._geom = geom
        self._hold_progress = float(np.clip(hold_progress, 0.0, 1.0))
        self._auto_capture = bool(auto_capture)
        self.update()

    def set_review_image(self, rgb: np.ndarray):
        self._review_pix = np_to_qpixmap(rgb)
        self._error_msg = ""
        self.update()

    def set_error(self, msg: str):
        self._error_msg = msg
        self._pix = None
        self._review_pix = None
        self.update()

    def set_show_skeleton(self, on: bool):
        self._show_skeleton = bool(on)
        self.update()

    def set_show_crop_guides(self, on: bool):
        self._show_crop_guides = bool(on)
        self.update()

    def trigger_flash(self):
        self._flash_alpha = 0.85
        self.update()

    def step_flash(self) -> bool:
        if self._flash_alpha <= 0.02:
            self._flash_alpha = 0.0
            return False
        self._flash_alpha = max(0.0, self._flash_alpha - 0.14)
        self.update()
        return self._flash_alpha > 0.0

    def _fit_rect(self, iw: int, ih: int) -> QRectF:
        full = QRectF(self.rect())
        if iw <= 0 or ih <= 0:
            return full
        sc = min((full.width() - 16) / iw, (full.height() - 16) / ih)
        dw, dh = iw * sc, ih * sc
        return QRectF(full.center().x() - dw * 0.5, full.center().y() - dh * 0.5, dw, dh)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        full = QRectF(self.rect())
        p.fillRect(full, QColor(COLORS["bg-canvas"]))

        if self._error_msg:
            p.setPen(QColor("#FCA5A5"))
            p.setFont(ui_font(13, bold=True))
            p.drawText(full.adjusted(40, 20, -40, -20), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._error_msg)
            p.end()
            return

        if self._review_pix is not None:
            r = self._fit_rect(self._review_pix.width(), self._review_pix.height())
            p.drawPixmap(r, self._review_pix, QRectF(self._review_pix.rect()))
            p.setPen(QPen(QColor(COLORS["status-ok"]), 2.0))
            p.drawRoundedRect(r, 6, 6)
            self._draw_pill(p, "ẢNH ĐÃ CHỤP — ĐẠT CHUẨN TƯ THẾ", full.center().x(), r.top() + 18, "#14532D", COLORS["status-ok"], center=True)
            if self._flash_alpha > 0.01:
                p.fillRect(r, QColor(255, 255, 255, int(255 * self._flash_alpha)))
            p.end()
            return

        if self._pix is None or self._geom is None:
            p.setPen(QColor(COLORS["text-secondary"]))
            p.setFont(ui_font(13))
            p.drawText(full, Qt.AlignmentFlag.AlignCenter, "Đang khởi động webcam và mô hình nhận diện tư thế...")
            p.end()
            return

        img_r = self._fit_rect(self._frame_w, self._frame_h)
        p.drawPixmap(img_r, self._pix, QRectF(self._pix.rect()))

        sx = img_r.width() / max(1, self._frame_w)
        sy = img_r.height() / max(1, self._frame_h)

        def to_canvas(ix: float, iy: float) -> QPointF:
            return QPointF(img_r.left() + ix * sx, img_r.top() + iy * sy)

        geom = self._geom
        ev = self._eval
        is_valid = bool(ev is not None and ev.is_valid)

        # 1. FaceID-style translucent dark scrim OUTSIDE the standing-human silhouette cutout
        sil_path = _smooth_closed_path(geom.contour_px, to_canvas)
        scrim = QPainterPath()
        scrim.setFillRule(Qt.FillRule.OddEvenFill)
        scrim.addRect(img_r)
        scrim.addPath(sil_path)
        p.save()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(10, 12, 16, 170))
        p.drawPath(scrim)
        p.restore()

        # 2. Subtle 3:4 portrait capture corner brackets
        if self._show_crop_guides:
            cx0, cy0, cx1, cy1 = geom.crop_box
            tl, br = to_canvas(cx0, cy0), to_canvas(cx1, cy1)
            crop_r = QRectF(tl, br)
            br_len = min(22.0, crop_r.width() * 0.08)
            p.setPen(QPen(QColor(241, 245, 249, 115), 1.5))
            for (x_c, y_c, dx, dy) in [
                (crop_r.left() + 4, crop_r.top() + 4, br_len, br_len),
                (crop_r.right() - 4, crop_r.top() + 4, -br_len, br_len),
                (crop_r.left() + 4, crop_r.bottom() - 4, br_len, -br_len),
                (crop_r.right() - 4, crop_r.bottom() - 4, -br_len, -br_len),
            ]:
                p.drawLine(QPointF(x_c, y_c), QPointF(x_c + dx, y_c))
                p.drawLine(QPointF(x_c, y_c), QPointF(x_c, y_c + dy))

        # 3. Optional 17-keypoint skeleton overlay (hidden by default for clean FaceID look)
        if self._show_skeleton and self._pose and self._pose.get("keypoints"):
            kps = self._pose["keypoints"]
            offending = ev.offending_parts if ev is not None else set()
            for a, b, _ in SKELETON_EDGES:
                if a.endswith(("knee", "ankle")) or b.endswith(("knee", "ankle")):
                    continue
                pa, pb = kps.get(a), kps.get(b)
                if not pa or not pb or pa.get("conf", 0) < 0.30 or pb.get("conf", 0) < 0.30:
                    continue
                is_arm = ("elbow" in a or "elbow" in b or "wrist" in a or "wrist" in b)
                is_sh = ("shoulder" in a and "shoulder" in b)
                is_bad = (is_arm and "arms" in offending) or (is_sh and "shoulders" in offending)
                col = QColor(COLORS["status-error"] if is_bad else (COLORS["status-ok"] if is_valid else "#38BDF8"))
                col.setAlpha(215 if is_bad else 140)
                p.setPen(QPen(col, 2.4 if is_bad else 1.8))
                p.drawLine(to_canvas(pa["x"], pa["y"]), to_canvas(pb["x"], pb["y"]))

            for name in ("nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
                         "left_wrist", "right_wrist", "left_hip", "right_hip"):
                pt = kps.get(name)
                if pt and pt.get("conf", 0) >= 0.30:
                    c_pt = to_canvas(pt["x"], pt["y"])
                    dot_col = QColor(COLORS["status-ok"] if is_valid else COLORS["accent-highlight"])
                    p.setBrush(dot_col)
                    p.setPen(QPen(QColor("#0B0D10"), 1.2))
                    p.drawEllipse(c_pt, 3.8, 3.8)

        # 4. Silhouette Base Outline: RED when invalid, soft GREEN when valid
        if is_valid:
            base_col = QColor(COLORS["status-ok"])
            base_col.setAlpha(120)
            base_pen = QPen(base_col, 2.4)
        else:
            base_col = QColor(COLORS["status-error"])
            base_col.setAlpha(225)
            base_pen = QPen(base_col, 2.8)
            base_pen.setStyle(Qt.PenStyle.DashLine)
            base_pen.setDashPattern([6.0, 4.0])
        p.setPen(base_pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(sil_path)

        # 5. FaceID Progressive Green Sweep Stroke (runs in BOTH auto and manual mode whenever valid!)
        if is_valid and self._hold_progress > 0.01:
            total_len = sil_path.length()
            if total_len > 10.0:
                prog_pen = QPen(QColor(COLORS["status-ok"]), 4.6)
                prog_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                pw = prog_pen.widthF()
                if self._hold_progress >= 0.995:
                    p.setPen(prog_pen)
                    p.drawPath(sil_path)
                else:
                    drawn = max(0.5, (total_len * self._hold_progress) / pw)
                    rest = max(1.0, (total_len * (1.0 - self._hold_progress) + 20.0) / pw)
                    prog_pen.setDashPattern([drawn, rest])
                    p.setPen(prog_pen)
                    p.drawPath(sil_path)

        # 6. Top Floating Status Pill + Bottom Distance-Readable Guidance Strip
        if ev is not None:
            if is_valid:
                pct = int(round(self._hold_progress * 100))
                if self._auto_capture:
                    top_txt = f"HỢP LỆ — GIỮ YÊN ĐỂ TỰ CHỤP ({pct}%)"
                else:
                    top_txt = "HỢP LỆ — BẤM CHỤP HOẶC PHÍM SPACE" if pct >= 100 else f"HỢP LỆ — ĐANG KHÓA TƯ THẾ ({pct}%)"
                self._draw_pill(p, top_txt, img_r.center().x(), img_r.top() + 16, "#14532D", COLORS["status-ok"], center=True)
            else:
                self._draw_pill(p, ev.headline.upper(), img_r.center().x(), img_r.top() + 16, "#7F1D1D", COLORS["status-error"], center=True)

            self._draw_guidance_bar(p, ev.guidance, img_r, is_valid)

        if self._flash_alpha > 0.01:
            p.fillRect(img_r, QColor(255, 255, 255, int(255 * self._flash_alpha)))
        p.end()

    def _draw_pill(self, p: QPainter, text: str, x: float, y: float, bg_hex: str, border_hex: str, center: bool = False):
        p.save()
        p.setFont(ui_font(12, bold=True))
        fm = p.fontMetrics()
        tw = fm.horizontalAdvance(text) + 26
        th = 28
        rx = (x - tw * 0.5) if center else x
        rect = QRectF(rx, y, tw, th)
        bg = QColor(bg_hex)
        bg.setAlpha(230)
        p.setBrush(bg)
        p.setPen(QPen(QColor(border_hex), 1.6))
        p.drawRoundedRect(rect, 14, 14)
        p.setPen(QColor("#F8FAFC"))
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
        p.restore()

    def _draw_guidance_bar(self, p: QPainter, text: str, img_r: QRectF, is_valid: bool):
        p.save()
        p.setFont(ui_font(14, bold=True))
        bw = min(img_r.width() - 32, 680.0)
        bh = 44.0
        rect = QRectF(img_r.center().x() - bw * 0.5, img_r.bottom() - bh - 14, bw, bh)
        p.setBrush(QColor(14, 16, 19, 224))
        border_c = COLORS["status-ok"] if is_valid else COLORS["status-error"]
        p.setPen(QPen(QColor(border_c), 1.8))
        p.drawRoundedRect(rect, 8, 8)
        p.setPen(QColor("#F8FAFC"))
        p.drawText(rect.adjusted(14, 2, -14, -2), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, text)
        p.restore()


class QtCameraCaptureDialog(QDialog):
    """FaceID-style Guided Person Capture Dialog with Pose Lock & Auto/Manual Switch."""

    HOLD_SECONDS = 1.8
    GRACE_SECONDS = 0.25

    def __init__(self, parent=None, on_captured=None):
        super().__init__(parent)
        self.setWindowTitle("FITQKM · Chụp Ảnh Người Mẫu Có Điều Kiện (Khung Phác Họa Tư Thế)")
        self.resize(1040, 780)
        self.setMinimumSize(780, 600)
        self.setModal(True)
        self.on_captured = on_captured

        self._worker: _CameraPoseWorker | None = None
        self._latest_rgb: np.ndarray | None = None
        self._latest_eval: CaptureEvaluation | None = None
        self._latest_geom: SilhouetteGeometry | None = None
        self._captured_rgb: np.ndarray | None = None
        self._saved_path: Path | None = None

        self._valid_since: float | None = None
        self._invalid_since: float | None = None
        self._hold_progress = 0.0
        self._in_review = False

        self._flash_timer = QTimer(self)
        self._flash_timer.setInterval(30)
        self._flash_timer.timeout.connect(self._tick_flash)

        self._build_ui()
        self._start_camera()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Top control bar
        tb = QFrame()
        tb.setObjectName("StageHeader")
        tlay = QHBoxLayout(tb)
        tlay.setContentsMargins(12, 8, 12, 8)
        tlay.setSpacing(10)

        tlay.addWidget(self._lbl("Camera:"))
        self.cam_cb = QComboBox()
        for i in range(4):
            self.cam_cb.addItem(f"Camera {i}", i)
        self.cam_cb.currentIndexChanged.connect(lambda _: self._restart_camera())
        tlay.addWidget(self.cam_cb)

        self.auto_sw = ToggleSwitch(checked=True)
        self.auto_sw.setToolTip("Bật: tự động chụp khi giữ đúng tư thế 1.8s. Tắt: chụp thủ công bằng nút/Space khi hợp lệ.")
        self.auto_sw.toggled.connect(self._on_auto_toggled)
        tlay.addWidget(self._lbl("Tự động chụp"))
        tlay.addWidget(self.auto_sw)

        self.crop_sw = ToggleSwitch(checked=True)
        self.crop_sw.setToolTip("Cắt gọn ảnh dọc 3:4 quanh khung phác họa (tối ưu cho Try-On / CatVTON)")
        self.crop_sw.toggled.connect(lambda on: self.canvas.set_show_crop_guides(on))
        tlay.addWidget(self._lbl("Cắt 3:4"))
        tlay.addWidget(self.crop_sw)

        self.mirror_sw = ToggleSwitch(checked=True)
        self.mirror_sw.toggled.connect(self._on_mirror_toggled)
        tlay.addWidget(self._lbl("Lật gương"))
        tlay.addWidget(self.mirror_sw)

        self.skel_sw = ToggleSwitch(checked=False)
        self.skel_sw.setToolTip("Hiện/ẩn khung xương 17 khớp COCO (mặc định ẩn để giữ giao diện sạch kiểu FaceID)")
        self.skel_sw.toggled.connect(lambda on: self.canvas.set_show_skeleton(on))
        tlay.addWidget(self._lbl("Khung xương"))
        tlay.addWidget(self.skel_sw)

        self.strict_sw = ToggleSwitch(checked=False)
        self.strict_sw.setToolTip("Siết ngưỡng chuẩn Studio (nghiêng vai ≤5.5°, nghiêng thân ≤5.0°, khuỷu tay ≥158°)")
        self.strict_sw.toggled.connect(self._on_strict_toggled)
        tlay.addWidget(self._lbl("Chuẩn Studio"))
        tlay.addWidget(self.strict_sw)

        tlay.addStretch()
        self.btn_retry = QPushButton("Kết nối lại")
        self.btn_retry.setIcon(svg_icon("refresh", COLORS["text-secondary"], 13))
        self.btn_retry.clicked.connect(self._restart_camera)
        tlay.addWidget(self.btn_retry)
        root.addWidget(tb)

        # Center FaceID viewport
        self.canvas = _FaceIdGuideCanvas(self)
        root.addWidget(self.canvas, 1)

        # Bottom checklist + shutter lock bar
        bot = QFrame()
        bot.setObjectName("TelemetryBar")
        blay = QHBoxLayout(bot)
        blay.setContentsMargins(12, 8, 12, 8)
        blay.setSpacing(8)

        self.check_pills: dict[str, QLabel] = {}
        for key, title in [
            ("framing", "Lọt khung"),
            ("frontal", "Chính diện"),
            ("upright", "Đứng thẳng"),
            ("arms", "Hai tay chuẩn"),
        ]:
            pill = QLabel(f"✕ {title}")
            pill.setObjectName("PillBadge")
            pill.setProperty("title_base", title)
            blay.addWidget(pill)
            self.check_pills[key] = pill

        blay.addStretch()

        self.auto_hint_lbl = QLabel("Tự động chụp: đứng đúng tư thế ~1.8s")
        self.auto_hint_lbl.setObjectName("MonoMetric")
        blay.addWidget(self.auto_hint_lbl)

        self.btn_retake = QPushButton("Chụp lại")
        self.btn_retake.setIcon(svg_icon("refresh", COLORS["text-primary"], 13))
        self.btn_retake.clicked.connect(self._retake)
        self.btn_retake.setVisible(False)
        blay.addWidget(self.btn_retake)

        self.btn_use = QPushButton("Dùng ảnh này cho Thử đồ")
        self.btn_use.setObjectName("PrimaryCTA")
        self.btn_use.setIcon(svg_icon("check", COLORS["text-primary"], 14))
        self.btn_use.clicked.connect(self._accept_capture)
        self.btn_use.setVisible(False)
        blay.addWidget(self.btn_use)

        self.btn_capture = QPushButton("Chụp ảnh (Đang khóa)")
        self.btn_capture.setObjectName("PrimaryCTA")
        self.btn_capture.setIcon(svg_icon("camera", COLORS["text-primary"], 14))
        self.btn_capture.setEnabled(False)
        self.btn_capture.setToolTip("Nút chụp chỉ mở khóa khi người mẫu lọt hoàn toàn vào khung và đạt đủ điều kiện tư thế.")
        self.btn_capture.clicked.connect(self._capture_now)
        blay.addWidget(self.btn_capture)

        btn_close = QPushButton("Đóng")
        btn_close.clicked.connect(self.reject)
        blay.addWidget(btn_close)
        root.addWidget(bot)

        self._sync_action_buttons(valid=False)

    def _lbl(self, text: str) -> QLabel:
        l = QLabel(text)
        l.setObjectName("FieldLabel")
        return l

    def _start_camera(self):
        self._stop_camera()
        self._reset_hold()
        idx = int(self.cam_cb.currentData() or 0)
        self._worker = _CameraPoseWorker(
            camera_index=idx,
            mirror=self.mirror_sw.isChecked(),
            strict_studio=self.strict_sw.isChecked(),
            parent=self,
        )
        self._worker.frameReady.connect(self._on_frame)
        self._worker.cameraError.connect(self._on_camera_error)
        self._worker.start()

    def _stop_camera(self):
        if self._worker is not None:
            self._worker.stop()
            self._worker.deleteLater()
            self._worker = None

    def _restart_camera(self):
        self._in_review = False
        self._captured_rgb = None
        self._sync_action_buttons(valid=False)
        self._start_camera()

    def _on_auto_toggled(self, on: bool):
        self._reset_hold()
        valid = bool(self._latest_eval is not None and self._latest_eval.is_valid)
        self._sync_action_buttons(valid=valid)

    def _on_mirror_toggled(self, on: bool):
        if self._worker is not None:
            self._worker.set_mirror(on)
        self._reset_hold()

    def _on_strict_toggled(self, on: bool):
        if self._worker is not None:
            self._worker.set_strict_studio(on)
        self._reset_hold()

    def _reset_hold(self):
        self._valid_since = None
        self._invalid_since = None
        self._hold_progress = 0.0

    def _on_camera_error(self, msg: str):
        self._reset_hold()
        self.canvas.set_error(msg)
        self._sync_action_buttons(valid=False)

    def _update_check_pills(self, checks: dict):
        for key, pill in self.check_pills.items():
            ok = bool(checks.get(key, False))
            title = pill.property("title_base")
            pill.setText(f"{'✓' if ok else '✕'} {title}")
            pill.setObjectName("StatusOk" if ok else "PillBadge")
            pill.style().unpolish(pill)
            pill.style().polish(pill)

    def _sync_action_buttons(self, valid: bool):
        auto_on = self.auto_sw.isChecked()
        self.btn_retake.setVisible(self._in_review)
        self.btn_use.setVisible(self._in_review)
        # Auto mode: hands-free automatic capture (no manual button needed); Manual mode: button unlocked only when valid
        self.auto_hint_lbl.setVisible((not self._in_review) and auto_on)
        self.btn_capture.setVisible((not self._in_review) and (not auto_on))
        if not self._in_review and not auto_on:
            self.btn_capture.setEnabled(valid)
            self.btn_capture.setText("Chụp ảnh ngay" if valid else "Chụp ảnh (Đang khóa)")

    def _on_frame(self, rgb: np.ndarray, pose_info: dict, eval_res: CaptureEvaluation, geom: SilhouetteGeometry):
        if self._in_review:
            return
        self._latest_rgb = rgb
        self._latest_eval = eval_res
        self._latest_geom = geom
        self._update_check_pills(eval_res.checks)

        now = perf_counter()
        if eval_res.is_valid:
            self._invalid_since = None
            if self._valid_since is None:
                self._valid_since = now
            # Smooth FaceID green perimeter sweep in BOTH auto & manual mode
            self._hold_progress = min(1.0, (now - self._valid_since) / self.HOLD_SECONDS)
        else:
            if self._valid_since is not None:
                if self._invalid_since is None:
                    self._invalid_since = now
                elif (now - self._invalid_since) > self.GRACE_SECONDS:
                    self._reset_hold()
            else:
                self._hold_progress = 0.0

        auto_on = self.auto_sw.isChecked()
        self._sync_action_buttons(valid=eval_res.is_valid)
        self.canvas.set_live_frame(rgb, pose_info, eval_res, geom, self._hold_progress, auto_capture=auto_on)

        if eval_res.is_valid and auto_on and self._hold_progress >= 1.0:
            self._capture_now()

    def _capture_now(self):
        if self._in_review or self._latest_rgb is None or self._latest_eval is None or not self._latest_eval.is_valid:
            return
        clean = crop_clean_capture(self._latest_rgb, self._latest_geom, crop_portrait=self.crop_sw.isChecked())
        self._captured_rgb = clean
        self._in_review = True
        if self._worker is not None:
            self._worker.set_paused(True)
        try:
            QApplication.beep()
        except Exception:
            pass
        self.canvas.set_review_image(clean)
        self.canvas.trigger_flash()
        self._flash_timer.start()
        self._sync_action_buttons(valid=True)

    def _tick_flash(self):
        if not self.canvas.step_flash():
            self._flash_timer.stop()

    def _retake(self):
        self._in_review = False
        self._captured_rgb = None
        self._reset_hold()
        self._sync_action_buttons(valid=False)
        if self._worker is not None:
            self._worker.set_paused(False)

    def _accept_capture(self):
        if self._captured_rgb is None:
            return
        CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
        out_path = CAPTURES_DIR / f"person_{datetime.now():%Y%m%d_%H%M%S}.jpg"
        bgr = cv2.cvtColor(self._captured_rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not ok:
            self.canvas.set_error("Không lưu được ảnh chụp ra đĩa.")
            return
        buf.tofile(str(out_path))
        self._saved_path = out_path
        if self.on_captured:
            self.on_captured(str(out_path))
        self.accept()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return):
            if self._in_review:
                self._accept_capture()
            elif (not self.auto_sw.isChecked()) and self._latest_eval is not None and self._latest_eval.is_valid:
                self._capture_now()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event):
        self._stop_camera()
        super().closeEvent(event)

    def done(self, result):
        self._stop_camera()
        super().done(result)

