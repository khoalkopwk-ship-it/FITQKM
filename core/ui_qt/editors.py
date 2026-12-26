"""PySide6 Interactive Manual Editors (60fps QPainter) & Full-Screen Lightbox:
- QtMaskEditorDialog: Brush Add/Erase + Polygon Add/Erase + Zoom/Pan + Undo + Dataset Feedback Export
- QtPoseEditorDialog: 17-Keypoint COCO Skeleton Drag & Arrow-Key Nudge + Live Validation + YOLO-Pose Export
- QtLightboxDialog: Full-window zoomable inspector
"""
import copy
import cv2
import numpy as np
from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import QColor, QKeySequence, QPainter, QPen, QPixmap, QPolygonF, QShortcut
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from core.human_analysis.body import COCO_NAMES, validate_person_input
from core.ui_qt.stage import SegmentedControl, StageCanvas, ToggleSwitch
from core.ui_qt.theme import COLORS, np_to_qpixmap, svg_icon, ui_font

COCO_VI_NAMES = {
    "nose": "Mũi",
    "left_eye": "Mắt trái",
    "right_eye": "Mắt phải",
    "left_ear": "Tai trái",
    "right_ear": "Tai phải",
    "left_shoulder": "Vai trái (phải ảnh)",
    "right_shoulder": "Vai phải (trái ảnh)",
    "left_elbow": "Khuỷu trái",
    "right_elbow": "Khuỷu phải",
    "left_wrist": "Cổ tay trái",
    "right_wrist": "Cổ tay phải",
    "left_hip": "Hông trái",
    "right_hip": "Hông phải",
    "left_knee": "Gối trái",
    "right_knee": "Gối phải",
    "left_ankle": "Cổ chân trái",
    "right_ankle": "Cổ chân phải",
}

SKELETON_EDGES = [
    ("nose", "left_eye", "#F59E0B"),
    ("nose", "right_eye", "#F59E0B"),
    ("left_eye", "left_ear", "#F59E0B"),
    ("right_eye", "right_ear", "#F59E0B"),
    ("left_shoulder", "right_shoulder", "#38BDF8"),
    ("left_shoulder", "left_hip", "#38BDF8"),
    ("right_shoulder", "right_hip", "#38BDF8"),
    ("left_hip", "right_hip", "#38BDF8"),
    ("left_shoulder", "left_elbow", "#22C55E"),
    ("left_elbow", "left_wrist", "#22C55E"),
    ("right_shoulder", "right_elbow", "#FB7185"),
    ("right_elbow", "right_wrist", "#FB7185"),
    ("left_hip", "left_knee", "#94A3B8"),
    ("left_knee", "left_ankle", "#94A3B8"),
    ("right_hip", "right_knee", "#94A3B8"),
    ("right_knee", "right_ankle", "#94A3B8"),
]


class QtLightboxDialog(QDialog):
    """Full-window zoomable inspector dialog."""

    def __init__(self, parent, title: str, arr: np.ndarray):
        super().__init__(parent)
        self.setWindowTitle(f"FITQKM · Phóng lớn — {title}")
        self.resize(1120, 820)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        bar = QFrame()
        bar.setObjectName("StageHeader")
        blay = QHBoxLayout(bar)
        blay.setContentsMargins(12, 8, 12, 8)
        blay.setSpacing(8)
        lbl = QLabel(title)
        lbl.setObjectName("SectionTitle")
        blay.addWidget(lbl)
        blay.addStretch()
        self.canvas = StageCanvas(self, allow_empty_prompt=False)
        self.canvas.set_single(arr, caption="", reset_zoom=True)
        for text, fn in [
            ("−", lambda: self.canvas.step_zoom(0.8)),
            ("Fit", lambda: self.canvas.reset_view()),
            ("+", lambda: self.canvas.step_zoom(1.25)),
            ("Đóng", self.accept),
        ]:
            b = QPushButton(text)
            b.clicked.connect(fn)
            blay.addWidget(b)
        lay.addWidget(bar)
        lay.addWidget(self.canvas, 1)


class _MaskCanvas(QWidget):
    """60fps Brush + Polygon mask painting canvas."""

    def __init__(self, rgb: np.ndarray, initial_mask: np.ndarray, overlay_rgb=(34, 197, 94), on_change=None, parent=None):
        super().__init__(parent)
        self.rgb = np.ascontiguousarray(rgb[:, :, :3])
        self.h, self.w = self.rgb.shape[:2]
        self.orig_mask = np.asarray(initial_mask, dtype=bool).copy()
        self.mask = self.orig_mask.copy()
        self.overlay_rgb = np.array(overlay_rgb, dtype=np.float32)
        self.on_change = on_change
        self.undo_stack: list[np.ndarray] = []
        self.poly_pts: list[tuple[float, float]] = []

        self.tool = "brush_add"
        self.brush_radius = max(10, min(32, int(min(self.h, self.w) * 0.03)))
        self.show_overlay = True
        self.zoom = 1.0
        self.norm_cx = 0.5
        self.norm_cy = 0.5
        self._painting = False
        self._panning = False
        self._last_img_pt = None
        self._pan_last = QPointF()
        self._cursor_pos = QPointF(-100, -100)
        self._composite_pix: QPixmap | None = None

        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self._rebuild_pixmap()

    def _rebuild_pixmap(self):
        vis = self.rgb.astype(np.float32)
        if self.show_overlay:
            vis[self.mask] = vis[self.mask] * 0.58 + self.overlay_rgb * 0.42
            edge = cv2.morphologyEx(self.mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
            vis[edge] = np.array([56.0, 189.0, 248.0], dtype=np.float32)
        self._composite_pix = np_to_qpixmap(np.rint(np.clip(vis, 0, 255)).astype(np.uint8))
        if self.on_change:
            self.on_change()
        self.update()

    def _img_rect(self) -> QRectF:
        full = QRectF(self.rect())
        base = min((full.width() - 24) / self.w, (full.height() - 24) / self.h)
        sc = max(1e-4, base * self.zoom)
        dw, dh = self.w * sc, self.h * sc
        cx = full.center().x() + (0.5 - self.norm_cx) * dw
        cy = full.center().y() + (0.5 - self.norm_cy) * dh
        return QRectF(cx - dw * 0.5, cy - dh * 0.5, dw, dh)

    def _to_img(self, pt: QPointF) -> tuple[float, float]:
        r = self._img_rect()
        return ((pt.x() - r.left()) * self.w / max(1e-4, r.width()), (pt.y() - r.top()) * self.h / max(1e-4, r.height()))

    def _to_canvas(self, ix: float, iy: float) -> QPointF:
        r = self._img_rect()
        return QPointF(r.left() + ix * r.width() / self.w, r.top() + iy * r.height() / self.h)

    def push_undo(self):
        self.undo_stack.append(self.mask.copy())
        if len(self.undo_stack) > 30:
            self.undo_stack.pop(0)

    def undo(self):
        if self.poly_pts:
            self.poly_pts.pop()
            self.update()
            return
        if self.undo_stack:
            self.mask = self.undo_stack.pop()
            self._rebuild_pixmap()

    def reset_initial(self):
        self.push_undo()
        self.mask = self.orig_mask.copy()
        self.poly_pts.clear()
        self._rebuild_pixmap()

    def clear_all(self):
        self.push_undo()
        self.mask[:] = False
        self.poly_pts.clear()
        self._rebuild_pixmap()

    def apply_polygon(self):
        if len(self.poly_pts) < 3:
            return
        self.push_undo()
        val = 1 if self.tool == "poly_add" else 0
        pts = np.array([[int(round(x)), int(round(y))] for x, y in self.poly_pts], dtype=np.int32)
        m_u8 = self.mask.astype(np.uint8)
        cv2.fillPoly(m_u8, [pts], val)
        self.mask = m_u8 > 0
        self.poly_pts.clear()
        self._rebuild_pixmap()

    def _paint_stroke(self, p0, p1):
        val = 1 if self.tool == "brush_add" else 0
        r = max(1, int(self.brush_radius))
        m_u8 = self.mask.astype(np.uint8)
        cv2.line(m_u8, (int(round(p0[0])), int(round(p0[1]))), (int(round(p1[0])), int(round(p1[1]))), val, thickness=2 * r)
        cv2.circle(m_u8, (int(round(p1[0])), int(round(p1[1]))), r, val, -1)
        self.mask = m_u8 > 0
        self._rebuild_pixmap()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(COLORS["bg-canvas"]))
        r = self._img_rect()
        if self._composite_pix is not None:
            p.drawPixmap(r, self._composite_pix, QRectF(self._composite_pix.rect()))
        if self.poly_pts:
            cpts = [self._to_canvas(x, y) for x, y in self.poly_pts]
            p.setPen(QPen(QColor(COLORS["accent-highlight"]), 2.0))
            if len(cpts) > 1:
                p.drawPolyline(QPolygonF(cpts))
            p.setBrush(QColor(COLORS["accent-highlight"]))
            for cp in cpts:
                p.drawEllipse(cp, 4.0, 4.0)
        if self.tool in ("brush_add", "brush_erase") and self.rect().contains(self._cursor_pos.toPoint()):
            br_px = self.brush_radius * r.width() / self.w
            col = QColor(COLORS["status-ok"] if self.tool == "brush_add" else COLORS["status-error"])
            p.setPen(QPen(col, 1.5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(self._cursor_pos, br_px, br_px)
        p.end()

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta == 0:
            return
        self.zoom = float(np.clip(self.zoom * (1.22 if delta > 0 else 1.0 / 1.22), 0.5, 8.0))
        if self.on_change:
            self.on_change()
        self.update()

    def mousePressEvent(self, event):
        pos = event.position()
        if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._panning = True
            self._pan_last = pos
            return
        if event.button() == Qt.MouseButton.LeftButton:
            ix, iy = self._to_img(pos)
            if not (0 <= ix < self.w and 0 <= iy < self.h):
                return
            if self.tool in ("poly_add", "poly_erase"):
                self.poly_pts.append((ix, iy))
                self.update()
            else:
                self.push_undo()
                self._painting = True
                self._last_img_pt = (ix, iy)
                self._paint_stroke((ix, iy), (ix, iy))

    def mouseMoveEvent(self, event):
        pos = event.position()
        self._cursor_pos = pos
        if self._panning:
            dx, dy = pos.x() - self._pan_last.x(), pos.y() - self._pan_last.y()
            self._pan_last = pos
            r = self._img_rect()
            self.norm_cx = float(np.clip(self.norm_cx - dx / max(1.0, r.width()), 0.0, 1.0))
            self.norm_cy = float(np.clip(self.norm_cy - dy / max(1.0, r.height()), 0.0, 1.0))
            self.update()
            return
        if self._painting and self._last_img_pt is not None:
            ix, iy = self._to_img(pos)
            self._paint_stroke(self._last_img_pt, (ix, iy))
            self._last_img_pt = (ix, iy)
        else:
            self.update()

    def mouseReleaseEvent(self, event):
        self._painting = False
        self._panning = False
        self._last_img_pt = None


class QtMaskEditorDialog(QDialog):
    """Dark Graphite Precision Mask Editor Dialog."""

    def __init__(self, parent, title: str, image_rgb: np.ndarray, initial_mask: np.ndarray,
                 on_apply, on_save_dataset=None, overlay_rgb=(34, 197, 94)):
        super().__init__(parent)
        self.setWindowTitle(f"FITQKM · {title}")
        self.resize(1120, 820)
        self.setModal(True)
        self.on_apply = on_apply
        self.on_save_dataset = on_save_dataset

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Toolbar
        tb = QFrame()
        tb.setObjectName("StageHeader")
        tlay = QHBoxLayout(tb)
        tlay.setContentsMargins(12, 8, 12, 8)
        tlay.setSpacing(8)

        self.tool_seg = SegmentedControl([
            ("brush_add", "+ Cọ thêm"),
            ("brush_erase", "− Cọ xóa"),
            ("poly_add", "Đa giác thêm"),
            ("poly_erase", "Đa giác xóa"),
        ], initial="brush_add")
        self.tool_seg.setFixedWidth(360)
        tlay.addWidget(self.tool_seg)

        lbl_b = QLabel("Cỡ cọ:")
        lbl_b.setObjectName("FieldLabel")
        tlay.addWidget(lbl_b)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(4, 80)
        self.slider.setFixedWidth(110)
        tlay.addWidget(self.slider)
        self.brush_val_lbl = QLabel("18px")
        self.brush_val_lbl.setObjectName("MonoMetric")
        self.brush_val_lbl.setFixedWidth(36)
        tlay.addWidget(self.brush_val_lbl)

        ov_lbl = QLabel("Lớp phủ")
        ov_lbl.setObjectName("FieldLabel")
        tlay.addWidget(ov_lbl)
        self.ov_sw = ToggleSwitch(checked=True)
        tlay.addWidget(self.ov_sw)

        tlay.addStretch()
        btn_poly = QPushButton("Đóng đa giác")
        btn_undo = QPushButton("Hoàn tác")
        btn_undo.setIcon(svg_icon("undo", size=13))
        btn_reset = QPushButton("Đặt lại")
        btn_clear = QPushButton("Xóa trắng")
        for b in (btn_poly, btn_undo, btn_reset, btn_clear):
            tlay.addWidget(b)
        root.addWidget(tb)

        self.canvas = _MaskCanvas(image_rgb, initial_mask, overlay_rgb=overlay_rgb, on_change=self._update_meta)
        self.slider.setValue(self.canvas.brush_radius)
        self.brush_val_lbl.setText(f"{self.canvas.brush_radius}px")
        root.addWidget(self.canvas, 1)

        # Bottom action bar
        bot = QFrame()
        bot.setObjectName("TelemetryBar")
        blay = QHBoxLayout(bot)
        blay.setContentsMargins(12, 8, 12, 8)
        blay.setSpacing(8)
        self.meta_lbl = QLabel("")
        self.meta_lbl.setObjectName("MonoMetric")
        blay.addWidget(self.meta_lbl)
        self.note_edit = QLineEdit()
        self.note_edit.setPlaceholderText("Ghi chú nhãn (tùy chọn)...")
        self.note_edit.setFixedWidth(220)
        blay.addWidget(self.note_edit)
        blay.addStretch()

        if on_save_dataset is not None:
            btn_save_ds = QPushButton("Lưu vào Dataset Train + Áp dụng")
            btn_save_ds.setIcon(svg_icon("save", COLORS["accent-highlight"], 14))
            btn_save_ds.clicked.connect(self._do_save_and_apply)
            blay.addWidget(btn_save_ds)

        btn_apply = QPushButton("Áp dụng vào Thử đồ")
        btn_apply.setObjectName("PrimaryCTA")
        btn_apply.setIcon(svg_icon("check", COLORS["text-primary"], 14))
        btn_apply.clicked.connect(self._do_apply)
        blay.addWidget(btn_apply)

        btn_close = QPushButton("Đóng")
        btn_close.clicked.connect(self.reject)
        blay.addWidget(btn_close)
        root.addWidget(bot)

        # Wire signals & shortcuts
        self.tool_seg.valueChanged.connect(self._set_tool)
        self.slider.valueChanged.connect(self._set_brush)
        self.ov_sw.toggled.connect(self._set_overlay)
        btn_poly.clicked.connect(self.canvas.apply_polygon)
        btn_undo.clicked.connect(self.canvas.undo)
        btn_reset.clicked.connect(self.canvas.reset_initial)
        btn_clear.clicked.connect(self.canvas.clear_all)
        QShortcut(QKeySequence("Ctrl+Z"), self, self.canvas.undo)
        QShortcut(QKeySequence("Return"), self, self.canvas.apply_polygon)
        btn_apply.setFocus()
        self._update_meta()

    def _set_tool(self, t: str):
        self.canvas.tool = t
        self.canvas.poly_pts.clear()
        self.canvas.update()

    def _set_brush(self, v: int):
        self.canvas.brush_radius = v
        self.brush_val_lbl.setText(f"{v}px")
        self.canvas.update()

    def _set_overlay(self, on: bool):
        self.canvas.show_overlay = on
        self.canvas._rebuild_pixmap()

    def _update_meta(self):
        if not hasattr(self, "canvas") or not hasattr(self, "meta_lbl"):
            return
        cov = 100.0 * float(self.canvas.mask.mean())
        self.meta_lbl.setText(
            f"Zoom {int(round(self.canvas.zoom * 100))}%  ·  Độ phủ: {cov:.1f}% ({int(self.canvas.mask.sum()):,} px)  ·  Chuột phải kéo để di chuyển"
        )

    def _do_apply(self):
        self.on_apply(self.canvas.mask.copy())
        self.accept()

    def _do_save_and_apply(self):
        if self.on_save_dataset is None:
            return
        try:
            info = self.on_save_dataset(self.canvas.mask.copy(), self.note_edit.text().strip())
        except Exception as e:
            QMessageBox.critical(self, "Không lưu được vào Dataset", str(e))
            return
        self.on_apply(self.canvas.mask.copy())
        QMessageBox.information(
            self,
            "Đã lưu vào Dataset huấn luyện",
            f"Đã ghi ảnh gốc + mask chuẩn SHA-256 vào:\n{info.get('saved_dir', '')}\n\n"
            f"Mask đã được áp dụng cho phiên thử đồ hiện tại.",
        )
        self.accept()


class _PoseCanvas(QWidget):
    """60fps 17-keypoint COCO skeleton editor with drag + arrow-key 1px precision nudge."""

    def __init__(self, rgb: np.ndarray, initial_pose: dict, on_change=None, parent=None):
        super().__init__(parent)
        self.rgb = np.ascontiguousarray(rgb[:, :, :3])
        self.h, self.w = self.rgb.shape[:2]
        self.pix = np_to_qpixmap(self.rgb)
        self.orig_pose = copy.deepcopy(initial_pose)
        self.pose = copy.deepcopy(initial_pose)
        if not self.pose.get("keypoints"):
            self.pose["keypoints"] = {n: {"x": self.w * 0.5, "y": self.h * 0.5, "conf": 0.0} for n in COCO_NAMES}
        self.pose["people"] = 1
        self.undo_stack: list[dict] = []
        self.on_change = on_change

        self.show_labels = True
        self.zoom = 1.0
        self.norm_cx = 0.5
        self.norm_cy = 0.5
        self.selected_kp: str | None = None
        self._dragging_kp = False
        self._panning = False
        self._pan_last = QPointF()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)

    def _img_rect(self) -> QRectF:
        full = QRectF(self.rect())
        base = min((full.width() - 24) / self.w, (full.height() - 24) / self.h)
        sc = max(1e-4, base * self.zoom)
        dw, dh = self.w * sc, self.h * sc
        cx = full.center().x() + (0.5 - self.norm_cx) * dw
        cy = full.center().y() + (0.5 - self.norm_cy) * dh
        return QRectF(cx - dw * 0.5, cy - dh * 0.5, dw, dh)

    def _to_img(self, pt: QPointF) -> tuple[float, float]:
        r = self._img_rect()
        return ((pt.x() - r.left()) * self.w / max(1e-4, r.width()), (pt.y() - r.top()) * self.h / max(1e-4, r.height()))

    def _to_canvas(self, ix: float, iy: float) -> QPointF:
        r = self._img_rect()
        return QPointF(r.left() + ix * r.width() / self.w, r.top() + iy * r.height() / self.h)

    def push_undo(self):
        self.undo_stack.append(copy.deepcopy(self.pose))
        if len(self.undo_stack) > 30:
            self.undo_stack.pop(0)

    def undo(self):
        if self.undo_stack:
            self.pose = self.undo_stack.pop()
            if self.on_change:
                self.on_change()
            self.update()

    def reset_initial(self):
        self.push_undo()
        self.pose = copy.deepcopy(self.orig_pose)
        if self.on_change:
            self.on_change()
        self.update()

    def _nearest_kp(self, pos: QPointF, max_dist: float = 16.0) -> str | None:
        best_k, best_d = None, max_dist
        for name in COCO_NAMES:
            pt = self.pose["keypoints"].get(name)
            if not pt:
                continue
            cp = self._to_canvas(pt["x"], pt["y"])
            d = float(np.hypot(cp.x() - pos.x(), cp.y() - pos.y()))
            if d < best_d:
                best_d, best_k = d, name
        return best_k

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(COLORS["bg-canvas"]))
        r = self._img_rect()
        p.drawPixmap(r, self.pix, QRectF(self.pix.rect()))

        kps = self.pose.get("keypoints", {})
        for a, b, col in SKELETON_EDGES:
            pa, pb = kps.get(a), kps.get(b)
            if pa and pb and pa.get("conf", 0) >= 0.25 and pb.get("conf", 0) >= 0.25:
                p.setPen(QPen(QColor(col), 2.5))
                p.drawLine(self._to_canvas(pa["x"], pa["y"]), self._to_canvas(pb["x"], pb["y"]))

        p.setFont(ui_font(10, bold=True))
        for name in COCO_NAMES:
            pt = kps.get(name)
            if not pt:
                continue
            cp = self._to_canvas(pt["x"], pt["y"])
            vis = pt.get("conf", 0) >= 0.25
            is_sel = (name == self.selected_kp)
            fill = QColor(COLORS["accent-highlight"] if is_sel else (COLORS["status-ok"] if vis else COLORS["text-muted"]))
            rad = 7.0 if is_sel else 5.0
            p.setBrush(fill)
            p.setPen(QPen(QColor("#0B0D10"), 2.0))
            p.drawEllipse(cp, rad, rad)
            if self.show_labels and vis:
                short = COCO_VI_NAMES.get(name, name).split(" (")[0]
                p.setPen(QColor("#0B0D10"))
                p.drawText(QPointF(cp.x() + 10, cp.y() - 5), short)
                p.setPen(QColor(COLORS["text-primary"]))
                p.drawText(QPointF(cp.x() + 9, cp.y() - 6), short)
        p.end()

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta:
            self.zoom = float(np.clip(self.zoom * (1.22 if delta > 0 else 1.0 / 1.22), 0.5, 6.0))
            self.update()

    def mousePressEvent(self, event):
        pos = event.position()
        if event.button() == Qt.MouseButton.LeftButton:
            k = self._nearest_kp(pos)
            if k is not None:
                self.push_undo()
                self.selected_kp = k
                self._dragging_kp = True
                if self.on_change:
                    self.on_change()
                self.update()
                return
        if event.button() == Qt.MouseButton.RightButton:
            k = self._nearest_kp(pos, max_dist=13.0)
            if k is not None:
                self.push_undo()
                cur = float(self.pose["keypoints"][k].get("conf", 0.0))
                self.pose["keypoints"][k]["conf"] = 0.0 if cur >= 0.25 else 0.99
                if self.on_change:
                    self.on_change()
                self.update()
                return
            self._panning = True
            self._pan_last = pos

    def mouseMoveEvent(self, event):
        pos = event.position()
        if self._dragging_kp and self.selected_kp is not None:
            ix, iy = self._to_img(pos)
            self.pose["keypoints"][self.selected_kp] = {
                "x": float(np.clip(ix, 1.0, self.w - 2.0)),
                "y": float(np.clip(iy, 1.0, self.h - 2.0)),
                "conf": 0.99,
            }
            if self.on_change:
                self.on_change()
            self.update()
            return
        if self._panning:
            dx, dy = pos.x() - self._pan_last.x(), pos.y() - self._pan_last.y()
            self._pan_last = pos
            r = self._img_rect()
            self.norm_cx = float(np.clip(self.norm_cx - dx / max(1.0, r.width()), 0.0, 1.0))
            self.norm_cy = float(np.clip(self.norm_cy - dy / max(1.0, r.height()), 0.0, 1.0))
            self.update()

    def mouseReleaseEvent(self, event):
        self._dragging_kp = False
        self._panning = False

    def keyPressEvent(self, event):
        """Keyboard 1px precision nudge for selected joint (`rule/gesture-has-control-alternative`)."""
        if self.selected_kp is not None:
            step = 5.0 if (event.modifiers() & Qt.KeyboardModifier.ShiftModifier) else 1.0
            dx, dy = 0.0, 0.0
            if event.key() == Qt.Key.Key_Left:
                dx = -step
            elif event.key() == Qt.Key.Key_Right:
                dx = step
            elif event.key() == Qt.Key.Key_Up:
                dy = -step
            elif event.key() == Qt.Key.Key_Down:
                dy = step
            if dx != 0.0 or dy != 0.0:
                pt = self.pose["keypoints"][self.selected_kp]
                pt["x"] = float(np.clip(pt["x"] + dx, 1.0, self.w - 2.0))
                pt["y"] = float(np.clip(pt["y"] + dy, 1.0, self.h - 2.0))
                pt["conf"] = 0.99
                if self.on_change:
                    self.on_change()
                self.update()
                return
        super().keyPressEvent(event)


class QtPoseEditorDialog(QDialog):
    """Dark Graphite 17-Keypoint COCO Skeleton Editor Dialog."""

    def __init__(self, parent, image_rgb: np.ndarray, initial_pose: dict, on_apply, on_save_dataset=None):
        super().__init__(parent)
        self.setWindowTitle("FITQKM · Chỉnh sửa Khung xương (17 khớp COCO)")
        self.resize(1120, 820)
        self.setModal(True)
        self.on_apply = on_apply
        self.on_save_dataset = on_save_dataset

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        tb = QFrame()
        tb.setObjectName("StageHeader")
        tlay = QHBoxLayout(tb)
        tlay.setContentsMargins(12, 8, 12, 8)
        tlay.setSpacing(8)
        self.val_lbl = QLabel("")
        tlay.addWidget(self.val_lbl, 1)

        lbl_l = QLabel("Tên khớp")
        lbl_l.setObjectName("FieldLabel")
        tlay.addWidget(lbl_l)
        sw_l = ToggleSwitch(checked=True)
        tlay.addWidget(sw_l)
        btn_undo = QPushButton("Hoàn tác")
        btn_undo.setIcon(svg_icon("undo", size=13))
        btn_reset = QPushButton("Đặt lại YOLO gốc")
        tlay.addWidget(btn_undo)
        tlay.addWidget(btn_reset)
        root.addWidget(tb)

        self.canvas = _PoseCanvas(image_rgb, initial_pose, on_change=self._refresh_meta)
        root.addWidget(self.canvas, 1)

        bot = QFrame()
        bot.setObjectName("TelemetryBar")
        blay = QHBoxLayout(bot)
        blay.setContentsMargins(12, 8, 12, 8)
        blay.setSpacing(8)
        self.sel_lbl = QLabel("Kéo chấm tròn để sửa khớp · Phím mũi tên tinh chỉnh 1px · Chuột phải lên khớp để ẩn/hiện")
        self.sel_lbl.setObjectName("MonoMetric")
        blay.addWidget(self.sel_lbl, 1)

        if on_save_dataset is not None:
            btn_save = QPushButton("Lưu YOLO-Pose vào Dataset + Áp dụng")
            btn_save.setIcon(svg_icon("save", COLORS["accent-highlight"], 14))
            btn_save.clicked.connect(self._do_save_and_apply)
            blay.addWidget(btn_save)

        btn_apply = QPushButton("Áp dụng Khung xương")
        btn_apply.setObjectName("PrimaryCTA")
        btn_apply.setIcon(svg_icon("check", COLORS["text-primary"], 14))
        btn_apply.clicked.connect(self._do_apply)
        blay.addWidget(btn_apply)

        btn_close = QPushButton("Đóng")
        btn_close.clicked.connect(self.reject)
        blay.addWidget(btn_close)
        root.addWidget(bot)

        sw_l.toggled.connect(lambda v: (setattr(self.canvas, "show_labels", v), self.canvas.update()))
        btn_undo.clicked.connect(self.canvas.undo)
        btn_reset.clicked.connect(self.canvas.reset_initial)
        QShortcut(QKeySequence("Ctrl+Z"), self, self.canvas.undo)
        btn_apply.setFocus()
        self._refresh_meta()

    def _refresh_meta(self):
        if not hasattr(self, "canvas") or not hasattr(self, "val_lbl"):
            return
        v = validate_person_input(self.canvas.pose, (self.canvas.h, self.canvas.w, 3))
        if v.is_valid and v.severity == "ok":
            self.val_lbl.setObjectName("StatusOk")
            self.val_lbl.setText("Tư thế đạt chuẩn đứng thẳng chính diện")
        elif v.is_valid:
            self.val_lbl.setObjectName("StatusWarn")
            self.val_lbl.setText("Cảnh báo: " + "; ".join(v.issues[:2]))
        else:
            self.val_lbl.setObjectName("StatusErr")
            self.val_lbl.setText("Chưa đạt: " + "; ".join(v.issues[:2]))
        self.val_lbl.style().unpolish(self.val_lbl)
        self.val_lbl.style().polish(self.val_lbl)

        k = self.canvas.selected_kp
        if k:
            pt = self.canvas.pose["keypoints"][k]
            self.sel_lbl.setText(f"Đang chọn: {COCO_VI_NAMES.get(k, k)} ({pt['x']:.1f}, {pt['y']:.1f}) · Dùng phím mũi tên chỉnh 1px")

    def _do_apply(self):
        self.on_apply(copy.deepcopy(self.canvas.pose))
        self.accept()

    def _do_save_and_apply(self):
        if self.on_save_dataset is None:
            return
        try:
            info = self.on_save_dataset(copy.deepcopy(self.canvas.pose))
        except Exception as e:
            QMessageBox.critical(self, "Không lưu được nhãn Pose", str(e))
            return
        self.on_apply(copy.deepcopy(self.canvas.pose))
        QMessageBox.information(
            self,
            "Đã lưu vào Dataset Pose",
            f"Đã ghi ảnh + nhãn YOLO-Pose (.txt & .json) vào:\n{info.get('saved_dir', '')}\n\n"
            f"Khung xương mới đã được áp dụng cho phiên thử đồ hiện tại.",
        )
        self.accept()
