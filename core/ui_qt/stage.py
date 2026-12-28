"""Precision Studio Widgets: SegmentedControl, ToggleSwitch, Drag&Drop MediaCard, and 60fps StageCanvas.

Supports:
- Color-neutral #0E1013 stage canvas with smooth cursor-anchored MouseWheel zoom (0.5x..8x) & drag pan
- Interactive Before/After Split Curtain divider (1px Ice Cyan) + hold Space to flash original
- Synchronized A / B dual-viewport comparison (same normalized focus & zoom across A and B)
- Empty Drop Zone state, 2-up Ready preview, non-blocking 5-stage AI Progress HUD, Pose Warning & Error banners
"""
from pathlib import Path
import numpy as np
from PySide6.QtCore import QEasingCurve, Qt, QPointF, QRectF, QSize, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QAbstractButton,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.ui_qt.theme import COLORS, np_to_qpixmap, svg_icon, ui_font

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class SegmentedControl(QFrame):
    """Horizontal segmented control for 2-3 mutually exclusive options (`rule/control-matches-cardinality`)."""

    valueChanged = Signal(str)

    def __init__(self, options: list[tuple[str, str]], initial: str | None = None, parent=None):
        super().__init__(parent)
        self.setObjectName("SegmentedTrack")
        self._options = options
        self._buttons: dict[str, QPushButton] = {}
        self._value = initial or options[0][0]

        lay = QHBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(2)
        for key, label in options:
            btn = QPushButton(label, self)
            btn.setObjectName("SegItem")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            btn.setFixedHeight(26)
            btn.clicked.connect(lambda checked=False, k=key: self.set_value(k, emit=True))
            lay.addWidget(btn)
            self._buttons[key] = btn
        self._sync_styles()

    def value(self) -> str:
        return self._value

    def set_value(self, key: str, emit: bool = False):
        if key not in self._buttons:
            return
        changed = (key != self._value)
        self._value = key
        self._sync_styles()
        if emit and changed:
            self.valueChanged.emit(key)

    def set_enabled_all(self, enabled: bool):
        for btn in self._buttons.values():
            btn.setEnabled(enabled)

    def _sync_styles(self):
        for k, btn in self._buttons.items():
            btn.setProperty("active", "true" if k == self._value else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)


class ElidedLabel(QLabel):
    """Single-line label that elides gracefully with an ellipsis and exposes full text on hover."""

    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self._full_text = text
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(40)

    def setText(self, text: str):
        self._full_text = text or ""
        self._refresh_elide()

    def full_text(self) -> str:
        return self._full_text

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh_elide()

    def _refresh_elide(self):
        avail = max(24, self.width() - 4)
        elided = self.fontMetrics().elidedText(self._full_text, Qt.TextElideMode.ElideRight, avail)
        super().setText(elided)
        self.setToolTip(self._full_text if elided != self._full_text else "")


class ToggleSwitch(QAbstractButton):
    """Crisp 34x18px studio binary switch with interruptible 160ms OutCubic thumb & color transition."""

    def __init__(self, checked: bool = False, parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setFixedSize(34, 18)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._progress = 1.0 if checked else 0.0
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(160)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim_val)
        self.toggled.connect(self._start_anim)

    def _on_anim_val(self, val):
        self._progress = float(val)
        self.update()

    def _start_anim(self, checked: bool):
        self._anim.stop()
        self._anim.setStartValue(self._progress)
        self._anim.setEndValue(1.0 if checked else 0.0)
        self._anim.start()

    def sizeHint(self) -> QSize:
        return QSize(34, 18)

    @staticmethod
    def _lerp_color(c0: QColor, c1: QColor, t: float) -> QColor:
        return QColor(
            int(round(c0.red() + (c1.red() - c0.red()) * t)),
            int(round(c0.green() + (c1.green() - c0.green()) * t)),
            int(round(c0.blue() + (c1.blue() - c0.blue()) * t)),
        )

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        t = self._progress
        if not self.isEnabled():
            track_col = QColor(COLORS["bg-panel"])
            border_col = QColor(COLORS["border-hairline"])
        else:
            track_col = self._lerp_color(QColor(COLORS["bg-elevated"]), QColor(COLORS["accent-primary"]), t)
            border_col = self._lerp_color(QColor(COLORS["border-strong"]), QColor(COLORS["accent-highlight"]), t)
        p.setBrush(track_col)
        p.setPen(QPen(border_col, 1.0))
        p.drawRoundedRect(QRectF(0.5, 0.5, 33.0, 17.0), 8.5, 8.5)
        thumb_x = 2.5 + 15.5 * t
        thumb_col = QColor(COLORS["text-primary"] if self.isEnabled() else COLORS["text-muted"])
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(thumb_col)
        p.drawEllipse(QRectF(thumb_x, 2.5, 13.0, 13.0))
        p.end()


class DropMediaCard(QFrame):
    """Drag-and-drop + click-to-browse 3:4 input card for Person or Product with manual-edit triggers."""

    fileDropped = Signal(str)
    browseClicked = Signal()

    def __init__(self, role_title: str, icon_name: str, hint_text: str, parent=None):
        super().__init__(parent)
        self.setObjectName("DropCard")
        self.setAcceptDrops(True)
        self._pixmap: QPixmap | None = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)

        hdr = QHBoxLayout()
        hdr.setSpacing(4)
        ico = QLabel()
        ico.setPixmap(svg_icon(icon_name, COLORS["accent-highlight"], 14).pixmap(14, 14))
        hdr.addWidget(ico)
        lbl_t = QLabel(role_title)
        lbl_t.setObjectName("SectionTitle")
        hdr.addWidget(lbl_t)
        hdr.addStretch()
        btn_pick = QPushButton("Chọn")
        btn_pick.setObjectName("GhostBtn")
        btn_pick.setStyleSheet("padding: 3px 6px;")
        btn_pick.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_pick.clicked.connect(self.browseClicked.emit)
        hdr.addWidget(btn_pick)
        self.pick_btn = btn_pick
        self.hdr_layout = hdr
        lay.addLayout(hdr)

        # Clickable thumbnail surface
        self.thumb = QLabel(hint_text)
        self.thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.thumb.setWordWrap(True)
        self.thumb.setFixedHeight(144)
        self.thumb.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.thumb.setCursor(Qt.CursorShape.PointingHandCursor)
        self.thumb.setStyleSheet(
            f"background-color: {COLORS['bg-canvas']}; border: 1px dashed {COLORS['border-strong']}; "
            f"border-radius: 6px; color: {COLORS['text-muted']}; font-size: 11px; padding: 6px;"
        )
        self.thumb.mousePressEvent = lambda e: self.browseClicked.emit() if e.button() == Qt.MouseButton.LeftButton else None
        lay.addWidget(self.thumb)

        self.meta_lbl = ElidedLabel("Chưa chọn ảnh")
        self.meta_lbl.setObjectName("HintLabel")
        lay.addWidget(self.meta_lbl)

        self.actions_row = QHBoxLayout()
        self.actions_row.setSpacing(4)
        lay.addLayout(self.actions_row)

    def add_header_action(self, text: str, icon_name: str, tooltip: str, callback) -> QPushButton:
        b = QPushButton(text)
        b.setObjectName("GhostBtn")
        b.setStyleSheet("padding: 3px 6px;")
        b.setIcon(svg_icon(icon_name, COLORS["accent-highlight"], 13))
        b.setIconSize(QSize(13, 13))
        b.setToolTip(tooltip)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.clicked.connect(callback)
        idx = max(0, self.hdr_layout.count() - 1)
        self.hdr_layout.insertWidget(idx, b)
        return b

    def add_action_chip(self, text: str, icon_name: str, callback) -> QPushButton:
        b = QPushButton(text)
        b.setObjectName("MiniChip")
        b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        b.setIcon(svg_icon(icon_name, COLORS["text-secondary"], 12))
        b.setIconSize(QSize(12, 12))
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.clicked.connect(callback)
        self.actions_row.addWidget(b)
        return b

    def set_image(self, arr: np.ndarray | None, filename: str = ""):
        if arr is None:
            self._pixmap = None
            self.thumb.setPixmap(QPixmap())
            self.thumb.setText("Kéo thả ảnh vào đây\nhoặc bấm để chọn")
            self.meta_lbl.setText("Chưa chọn ảnh")
            return
        h, w = arr.shape[:2]
        self._pixmap = np_to_qpixmap(arr)
        self.meta_lbl.setText(f"{filename} · {w}×{h}")
        self.meta_lbl.setToolTip(f"{filename} ({w} × {h} px)")
        self.thumb.setStyleSheet(
            f"background-color: {COLORS['bg-canvas']}; border: 1px solid {COLORS['border-hairline']}; border-radius: 6px; padding: 2px;"
        )
        self.thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._update_thumb()

    def _update_thumb(self):
        if self._pixmap is None:
            return
        tw = max(80, self.thumb.width() - 6)
        th = max(80, self.thumb.height() - 6)
        scaled = self._pixmap.scaled(tw, th, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.thumb.setPixmap(scaled)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_thumb()

    def _extract_img_path(self, event) -> str | None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile():
                    p = Path(url.toLocalFile())
                    if p.suffix.lower() in IMG_EXTS:
                        return str(p)
        return None

    def dragEnterEvent(self, event):
        if self._extract_img_path(event):
            self.setProperty("dragActive", "true")
            self.style().unpolish(self)
            self.style().polish(self)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event):
        self.setProperty("dragActive", "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def dropEvent(self, event):
        self.setProperty("dragActive", "false")
        self.style().unpolish(self)
        self.style().polish(self)
        p = self._extract_img_path(event)
        if p:
            event.acceptProposedAction()
            self.fileDropped.emit(p)


class StageCanvas(QWidget):
    """High-DPI 60fps QPainter canvas supporting Empty, Preview, Single, Before/After Curtain, and Sync A/B."""

    zoomChanged = Signal(float)
    emptyPickPerson = Signal()
    emptyPickProduct = Signal()
    viewSynced = Signal(float, float, float)

    def __init__(self, parent=None, allow_empty_prompt: bool = True):
        super().__init__(parent)
        self.setMinimumSize(320, 260)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.allow_empty_prompt = allow_empty_prompt

        self.mode = "empty"  # 'empty' | 'preview' | 'single' | 'curtain' | 'ab'
        self.pix_primary: QPixmap | None = None
        self.pix_before: QPixmap | None = None
        self.pix_a: QPixmap | None = None
        self.pix_b: QPixmap | None = None
        self.label_left = "Trước"
        self.label_right = "Sau"
        self.single_caption = ""

        self.zoom = 1.0
        self.norm_cx = 0.5
        self.norm_cy = 0.5
        self.curtain_ratio = 0.50
        self._flash_before = False

        self._dragging_pan = False
        self._dragging_curtain = False
        self._drag_last = QPointF()
        self._empty_rect_person = QRectF()
        self._empty_rect_product = QRectF()

        # Interruptible 180ms OutCubic animations for preset buttons (direct drag/wheel stays 0ms locked!)
        self._view_anim = QVariantAnimation(self)
        self._view_anim.setDuration(180)
        self._view_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._view_anim.valueChanged.connect(self._on_view_anim)
        self._va_from = (1.0, 0.5, 0.5)
        self._va_to = (1.0, 0.5, 0.5)

        self._curtain_anim = QVariantAnimation(self)
        self._curtain_anim.setDuration(180)
        self._curtain_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._curtain_anim.valueChanged.connect(self._on_curtain_anim)

    def _on_view_anim(self, t):
        tf = float(t)
        z = self._va_from[0] + (self._va_to[0] - self._va_from[0]) * tf
        cx = self._va_from[1] + (self._va_to[1] - self._va_from[1]) * tf
        cy = self._va_from[2] + (self._va_to[2] - self._va_from[2]) * tf
        self.set_view(z, cx, cy, emit_sync=True)

    def _on_curtain_anim(self, val):
        self.curtain_ratio = float(val)
        self.update()

    def animate_view(self, zoom: float, norm_cx: float, norm_cy: float):
        self._view_anim.stop()
        self._va_from = (self.zoom, self.norm_cx, self.norm_cy)
        self._va_to = (float(np.clip(zoom, 0.5, 8.0)), float(np.clip(norm_cx, 0.0, 1.0)), float(np.clip(norm_cy, 0.0, 1.0)))
        self._view_anim.setStartValue(0.0)
        self._view_anim.setEndValue(1.0)
        self._view_anim.start()

    def animate_curtain(self, ratio: float):
        self._curtain_anim.stop()
        self._curtain_anim.setStartValue(self.curtain_ratio)
        self._curtain_anim.setEndValue(float(np.clip(ratio, 0.0, 1.0)))
        self._curtain_anim.start()

    def set_single(self, arr: np.ndarray | None, caption: str = "", reset_zoom: bool = False):
        self.pix_primary = None if arr is None else np_to_qpixmap(arr)
        self.single_caption = caption
        self.mode = "single" if self.pix_primary is not None else "empty"
        if reset_zoom:
            self.reset_view(emit_sync=False)
        self.update()

    def set_preview(self, person_arr: np.ndarray | None, product_arr: np.ndarray | None):
        self.pix_before = None if person_arr is None else np_to_qpixmap(person_arr)
        self.pix_primary = None if product_arr is None else np_to_qpixmap(product_arr)
        if self.pix_before is None and self.pix_primary is None:
            self.mode = "empty"
        else:
            self.mode = "preview"
        self.update()

    def set_curtain(self, before_arr: np.ndarray, after_arr: np.ndarray, reset_zoom: bool = False):
        self.pix_before = np_to_qpixmap(before_arr)
        self.pix_primary = np_to_qpixmap(after_arr)
        self.label_left, self.label_right = "Trước (Gốc)", "Sau (Thử đồ)"
        self.mode = "curtain"
        if reset_zoom:
            self.reset_view(emit_sync=False)
        self.update()

    def set_ab(self, arr_a: np.ndarray | None, arr_b: np.ndarray | None, reset_zoom: bool = False):
        self.pix_a = None if arr_a is None else np_to_qpixmap(arr_a)
        self.pix_b = None if arr_b is None else np_to_qpixmap(arr_b)
        self.mode = "ab"
        if reset_zoom:
            self.reset_view(emit_sync=False)
        self.update()

    def set_curtain_ratio(self, ratio: float):
        self.curtain_ratio = float(np.clip(ratio, 0.0, 1.0))
        self.update()

    def set_view(self, zoom: float, norm_cx: float, norm_cy: float, emit_sync: bool = True):
        self.zoom = float(np.clip(zoom, 0.5, 8.0))
        self.norm_cx = float(np.clip(norm_cx, 0.0, 1.0))
        self.norm_cy = float(np.clip(norm_cy, 0.0, 1.0))
        self.zoomChanged.emit(self.zoom)
        if emit_sync:
            self.viewSynced.emit(self.zoom, self.norm_cx, self.norm_cy)
        self.update()

    def step_zoom(self, factor: float):
        self.animate_view(self.zoom * factor, self.norm_cx, self.norm_cy)

    def reset_view(self, emit_sync: bool = True):
        if emit_sync:
            self.animate_view(1.0, 0.5, 0.5)
        else:
            self._view_anim.stop()
            self.set_view(1.0, 0.5, 0.5, emit_sync=False)

    def _compute_image_rect(self, pix: QPixmap, viewport: QRectF) -> QRectF:
        iw, ih = max(1, pix.width()), max(1, pix.height())
        base = min((viewport.width() - 24) / iw, (viewport.height() - 24) / ih)
        scale = max(1e-4, base * self.zoom)
        dw, dh = iw * scale, ih * scale
        cx = viewport.center().x() + (0.5 - self.norm_cx) * dw
        cy = viewport.center().y() + (0.5 - self.norm_cy) * dh
        return QRectF(cx - dw * 0.5, cy - dh * 0.5, dw, dh)

    def _draw_badge(self, p: QPainter, text: str, x: float, y: float, align_right: bool = False):
        p.save()
        p.setFont(ui_font(11, bold=True))
        fm = p.fontMetrics()
        tw = fm.horizontalAdvance(text) + 14
        th = 22
        rx = (x - tw) if align_right else x
        rect = QRectF(rx, y, tw, th)
        p.setBrush(QColor(14, 16, 19, 205))
        p.setPen(QPen(QColor(COLORS["border-hairline"]), 1.0))
        p.drawRoundedRect(rect, 4, 4)
        p.setPen(QColor(COLORS["text-primary"]))
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
        p.restore()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.zoom < 3.5)
        full = QRectF(self.rect())
        p.fillRect(full, QColor(COLORS["bg-canvas"]))

        if self.mode == "empty":
            self._paint_empty(p, full)
            p.end()
            return

        if self.mode == "preview":
            self._paint_preview(p, full)
            p.end()
            return

        if self.mode == "single" and self.pix_primary is not None:
            r = self._compute_image_rect(self.pix_primary, full)
            p.drawPixmap(r, self.pix_primary, QRectF(self.pix_primary.rect()))
            if self.single_caption:
                self._draw_badge(p, self.single_caption, 14, 14)
            p.end()
            return

        if self.mode == "curtain" and self.pix_primary is not None and self.pix_before is not None:
            r = self._compute_image_rect(self.pix_primary, full)
            if self._flash_before:
                p.drawPixmap(r, self.pix_before, QRectF(self.pix_before.rect()))
                self._draw_badge(p, "Đang xem ảnh gốc (Nhả Space để quay lại)", 14, 14)
            else:
                split_x = r.left() + r.width() * self.curtain_ratio
                # Right side: After (Try-On result)
                p.save()
                p.setClipRect(QRectF(split_x, full.top(), full.right() - split_x, full.height()))
                p.drawPixmap(r, self.pix_primary, QRectF(self.pix_primary.rect()))
                p.restore()
                # Left side: Before (Original)
                p.save()
                p.setClipRect(QRectF(full.left(), full.top(), split_x - full.left(), full.height()))
                p.drawPixmap(r, self.pix_before, QRectF(self.pix_before.rect()))
                p.restore()
                # 1px Ice Cyan precision hairline divider + tactile handle
                p.setPen(QPen(QColor(COLORS["accent-highlight"]), 1.5))
                p.drawLine(QPointF(split_x, max(full.top() + 8, r.top())), QPointF(split_x, min(full.bottom() - 8, r.bottom())))
                hy = full.center().y()
                handle = QRectF(split_x - 13, hy - 13, 26, 26)
                p.setBrush(QColor(COLORS["bg-chrome"]))
                p.setPen(QPen(QColor(COLORS["accent-highlight"]), 1.5))
                p.drawEllipse(handle)
                p.setPen(QPen(QColor(COLORS["text-primary"]), 1.5))
                # Left/right chevrons inside handle
                p.drawPolyline(QPolygonF([QPointF(split_x - 3, hy - 4), QPointF(split_x - 7, hy), QPointF(split_x - 3, hy + 4)]))
                p.drawPolyline(QPolygonF([QPointF(split_x + 3, hy - 4), QPointF(split_x + 7, hy), QPointF(split_x + 3, hy + 4)]))
                self._draw_badge(p, self.label_left, 14, 14)
                self._draw_badge(p, self.label_right, full.right() - 14, 14, align_right=True)
            p.end()
            return

        if self.mode == "ab":
            mid = full.width() * 0.5
            left_vp = QRectF(0, 0, mid - 1, full.height())
            right_vp = QRectF(mid + 1, 0, full.width() - mid - 1, full.height())
            for vp, pix, lbl in [
                (left_vp, self.pix_a, "Bản A (Đã ghim Baseline)"),
                (right_vp, self.pix_b, "Bản B (Lần chạy mới nhất)"),
            ]:
                p.save()
                p.setClipRect(vp)
                if pix is not None:
                    r = self._compute_image_rect(pix, vp)
                    p.drawPixmap(r, pix, QRectF(pix.rect()))
                else:
                    p.setPen(QColor(COLORS["text-muted"]))
                    p.setFont(ui_font(12))
                    p.drawText(vp, Qt.AlignmentFlag.AlignCenter, "Chưa có dữ liệu\n(Bấm 'Ghim Bản A' sau lần chạy 1)")
                self._draw_badge(p, lbl, vp.left() + 12, 12)
                p.restore()
            p.setPen(QPen(QColor(COLORS["border-hairline"]), 1.0))
            p.drawLine(QPointF(mid, 0), QPointF(mid, full.height()))
            p.end()
            return

        p.end()

    def _paint_empty(self, p: QPainter, full: QRectF):
        if not self.allow_empty_prompt:
            p.setPen(QColor(COLORS["text-muted"]))
            p.setFont(ui_font(12))
            p.drawText(full, Qt.AlignmentFlag.AlignCenter, "Chưa có hình ảnh hiển thị")
            return
        cw = min(230.0, max(168.0, (full.width() - 48.0) * 0.46))
        ch = min(220.0, max(150.0, full.height() * 0.48))
        gap = 14.0
        total_w = cw * 2 + gap
        x0 = full.center().x() - total_w * 0.5
        y0 = full.center().y() - ch * 0.5 - 12
        self._empty_rect_person = QRectF(x0, y0, cw, ch)
        self._empty_rect_product = QRectF(x0 + cw + gap, y0, cw, ch)

        for rect, title, sub, icon_name in [
            (self._empty_rect_person, "1. Chọn ảnh người mẫu", "Đứng thẳng chính diện\nHai tay buông tự nhiên", "person"),
            (self._empty_rect_product, "2. Chọn ảnh sản phẩm", "Áo chụp phẳng một sản phẩm\nNền sáng hoặc PNG trong suốt", "shirt"),
        ]:
            p.setBrush(QColor(COLORS["bg-panel"]))
            p.setPen(QPen(QColor(COLORS["border-strong"]), 1.0, Qt.PenStyle.DashLine))
            p.drawRoundedRect(rect, 10, 10)
            ic_pix = svg_icon(icon_name, COLORS["accent-highlight"], 26).pixmap(26, 26)
            p.drawPixmap(int(rect.center().x() - 13), int(rect.top() + 34), ic_pix)
            p.setPen(QColor(COLORS["text-primary"]))
            p.setFont(ui_font(12, bold=True))
            p.drawText(QRectF(rect.left() + 8, rect.top() + 72, rect.width() - 16, 26), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, title)
            p.setPen(QColor(COLORS["text-secondary"]))
            p.setFont(ui_font(11))
            p.drawText(QRectF(rect.left() + 10, rect.top() + 102, rect.width() - 20, 54), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, sub)
            btn_r = QRectF(rect.center().x() - 56, rect.bottom() - 42, 112, 28)
            p.setBrush(QColor(COLORS["bg-elevated"]))
            p.setPen(QPen(QColor(COLORS["border-hairline"]), 1.0))
            p.drawRoundedRect(btn_r, 6, 6)
            p.setPen(QColor(COLORS["text-primary"]))
            p.setFont(ui_font(11, bold=True))
            p.drawText(btn_r, Qt.AlignmentFlag.AlignCenter, "Mở từ máy")

        p.setPen(QColor(COLORS["text-muted"]))
        p.setFont(ui_font(11))
        p.drawText(
            QRectF(full.left() + 20, y0 + ch + 18, full.width() - 40, 22),
            Qt.AlignmentFlag.AlignCenter,
            "Hoặc kéo thả trực tiếp ảnh vào thẻ bên trái · Chọn ảnh mẫu demo để thử nhanh",
        )

    def _paint_preview(self, p: QPainter, full: QRectF):
        mid = full.width() * 0.5
        for vp, pix, lbl in [
            (QRectF(0, 0, mid - 1, full.height()), self.pix_before, "Người mẫu đầu vào"),
            (QRectF(mid + 1, 0, full.width() - mid - 1, full.height()), self.pix_primary, "Sản phẩm đầu vào"),
        ]:
            p.save()
            p.setClipRect(vp)
            if pix is not None:
                r = self._compute_image_rect(pix, vp)
                p.drawPixmap(r, pix, QRectF(pix.rect()))
            else:
                p.setPen(QColor(COLORS["text-muted"]))
                p.setFont(ui_font(12))
                p.drawText(vp, Qt.AlignmentFlag.AlignCenter, f"Chưa chọn {lbl.lower()}")
            self._draw_badge(p, lbl, vp.left() + 12, 12)
            p.restore()
        p.setPen(QPen(QColor(COLORS["border-hairline"]), 1.0))
        p.drawLine(QPointF(mid, 0), QPointF(mid, full.height()))

    def wheelEvent(self, event):
        if self.mode not in ("single", "curtain", "ab"):
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.22 if delta > 0 else (1.0 / 1.22)
        self.set_view(self.zoom * factor, self.norm_cx, self.norm_cy)

    def mousePressEvent(self, event):
        pos = event.position()
        if self.mode == "empty" and self.allow_empty_prompt and event.button() == Qt.MouseButton.LeftButton:
            if self._empty_rect_person.contains(pos):
                self.emptyPickPerson.emit()
                return
            if self._empty_rect_product.contains(pos):
                self.emptyPickProduct.emit()
                return
        if event.button() == Qt.MouseButton.LeftButton:
            if self.mode == "curtain" and self.pix_primary is not None:
                r = self._compute_image_rect(self.pix_primary, QRectF(self.rect()))
                split_x = r.left() + r.width() * self.curtain_ratio
                if abs(pos.x() - split_x) <= 18:
                    self._dragging_curtain = True
                    self.setCursor(Qt.CursorShape.SplitHCursor)
                    return
            if self.mode in ("single", "curtain", "ab"):
                self._dragging_pan = True
                self._drag_last = pos
                self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        pos = event.position()
        if self._dragging_curtain and self.pix_primary is not None:
            r = self._compute_image_rect(self.pix_primary, QRectF(self.rect()))
            if r.width() > 4:
                self.curtain_ratio = float(np.clip((pos.x() - r.left()) / r.width(), 0.0, 1.0))
                self.update()
            return
        if self._dragging_pan:
            dx = pos.x() - self._drag_last.x()
            dy = pos.y() - self._drag_last.y()
            self._drag_last = pos
            pix = self.pix_primary or self.pix_b or self.pix_a
            if pix is not None:
                vp = QRectF(self.rect())
                if self.mode == "ab":
                    vp.setWidth(vp.width() * 0.5)
                r = self._compute_image_rect(pix, vp)
                if r.width() > 4 and r.height() > 4:
                    self.set_view(self.zoom, self.norm_cx - dx / r.width(), self.norm_cy - dy / r.height())
            return
        if self.mode == "curtain" and self.pix_primary is not None:
            r = self._compute_image_rect(self.pix_primary, QRectF(self.rect()))
            split_x = r.left() + r.width() * self.curtain_ratio
            if abs(pos.x() - split_x) <= 16:
                self.setCursor(Qt.CursorShape.SplitHCursor)
                return
        self.setCursor(Qt.CursorShape.OpenHandCursor if self.mode in ("single", "curtain", "ab") else Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, event):
        self._dragging_curtain = False
        self._dragging_pan = False
        self.setCursor(Qt.CursorShape.ArrowCursor)

    def mouseDoubleClickEvent(self, event):
        if self.mode in ("single", "curtain", "ab"):
            if abs(self.zoom - 1.0) < 0.15:
                self.animate_view(2.5, 0.5, 0.42)
            else:
                self.animate_view(1.0, 0.5, 0.5)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Space and self.mode == "curtain" and not event.isAutoRepeat():
            self._flash_before = True
            self.update()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key.Key_Space and self._flash_before and not event.isAutoRepeat():
            self._flash_before = False
            self.update()
            return
        super().keyReleaseEvent(event)
