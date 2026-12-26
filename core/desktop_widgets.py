"""Reusable Tkinter widgets for FITQKM Desktop Studio:
- SyncZoomController + ZoomableImagePanel (smooth mouse-wheel zoom, drag pan, synchronized multi-panel zoom, Lightbox)
- LightboxDialog (full-window zoomable inspector)
- MaskEditorDialog (interactive Brush + Polygon manual mask editor with Undo & Human-in-the-Loop Dataset saving)
- PoseEditorDialog (interactive 17-keypoint COCO skeleton editor with live validation & YOLO-Pose Dataset saving)
"""
import copy
import tkinter as tk
from tkinter import ttk, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk

from core.human_analysis.body import COCO_NAMES, validate_person_input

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
    ("nose", "left_eye", "#f4b942"),
    ("nose", "right_eye", "#f4b942"),
    ("left_eye", "left_ear", "#f4b942"),
    ("right_eye", "right_ear", "#f4b942"),
    ("left_shoulder", "right_shoulder", "#00d4ff"),
    ("left_shoulder", "left_hip", "#00d4ff"),
    ("right_shoulder", "right_hip", "#00d4ff"),
    ("left_hip", "right_hip", "#00d4ff"),
    ("left_shoulder", "left_elbow", "#22d67a"),
    ("left_elbow", "left_wrist", "#22d67a"),
    ("right_shoulder", "right_elbow", "#ff7043"),
    ("right_elbow", "right_wrist", "#ff7043"),
    ("left_hip", "left_knee", "#94a3b8"),
    ("left_knee", "left_ankle", "#94a3b8"),
    ("right_hip", "right_knee", "#94a3b8"),
    ("right_knee", "right_ankle", "#94a3b8"),
]


def _arr_to_rgb_pil(arr: np.ndarray) -> Image.Image:
    im = Image.fromarray(arr)
    if im.mode == "RGBA":
        base = Image.new("RGBA", im.size, "#dce3de")
        im = Image.alpha_composite(base, im).convert("RGB")
    elif im.mode != "RGB":
        im = im.convert("RGB")
    return im


class SyncZoomController:
    """Synchronizes zoom level and normalized focus point across multiple ZoomableImagePanel widgets."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.panels: list["ZoomableImagePanel"] = []
        self._syncing = False

    def register(self, panel: "ZoomableImagePanel"):
        if panel not in self.panels:
            self.panels.append(panel)

    def broadcast(self, source: "ZoomableImagePanel", zoom: float, norm_cx: float, norm_cy: float):
        if not self.enabled or self._syncing:
            return
        self._syncing = True
        try:
            for p in self.panels:
                if p is not source and p.image is not None:
                    p.set_view(zoom, norm_cx, norm_cy, broadcast=False)
        finally:
            self._syncing = False

    def set_all(self, zoom: float = 1.0, norm_cx: float = 0.5, norm_cy: float = 0.5):
        self._syncing = True
        try:
            for p in self.panels:
                p.set_view(zoom, norm_cx, norm_cy, broadcast=False)
        finally:
            self._syncing = False


class ZoomableImagePanel(ttk.LabelFrame):
    """Image display panel with smooth mouse-wheel zoom (0.5x..8x), drag pan, mini-toolbar, and Lightbox."""

    def __init__(self, parent, title: str, sync_group: SyncZoomController | None = None):
        super().__init__(parent, text=title, padding=3)
        self.panel_title = title
        self.sync_group = sync_group
        if sync_group is not None:
            sync_group.register(self)

        # Compact mini toolbar for zoom & lightbox
        tb = ttk.Frame(self)
        tb.pack(fill="x", pady=(0, 2))
        self.zoom_lbl = tk.StringVar(value="100%")
        ttk.Button(tb, text="−", width=2, command=lambda: self.step_zoom(0.8)).pack(side="left", padx=(0, 1))
        ttk.Label(tb, textvariable=self.zoom_lbl, width=5, anchor="center").pack(side="left")
        ttk.Button(tb, text="+", width=2, command=lambda: self.step_zoom(1.25)).pack(side="left", padx=(1, 3))
        ttk.Button(tb, text="Fit", width=3, command=self.reset_view).pack(side="left", padx=(0, 2))
        ttk.Button(tb, text="Phóng lớn", width=9, command=self.open_lightbox).pack(side="right")

        self.canvas = tk.Canvas(self, bg="#e5ebe7", highlightthickness=0, width=100, height=100, cursor="hand2")
        self.canvas.pack(fill="both", expand=True)

        self.image: Image.Image | None = None
        self.raw_arr: np.ndarray | None = None
        self.photo = None
        self.zoom = 1.0
        self.norm_cx = 0.5
        self.norm_cy = 0.5
        self._drag_last = None
        self._last_scale = 1.0

        self.canvas.bind("<Configure>", lambda e: self.draw())
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.canvas.bind("<Button-4>", lambda e: self._zoom_at(1.25, e.x, e.y))
        self.canvas.bind("<Button-5>", lambda e: self._zoom_at(0.8, e.x, e.y))
        self.canvas.bind("<ButtonPress-1>", self._pan_start)
        self.canvas.bind("<B1-Motion>", self._pan_move)
        self.canvas.bind("<Double-Button-1>", self._on_double_click)

    def show(self, arr: np.ndarray | None = None, reset_zoom: bool = False):
        self.raw_arr = None if arr is None else np.asarray(arr)
        self.image = None if arr is None else _arr_to_rgb_pil(self.raw_arr)
        if reset_zoom or arr is None:
            self.zoom = 1.0
            self.norm_cx = 0.5
            self.norm_cy = 0.5
        self.draw()

    def set_view(self, zoom: float, norm_cx: float, norm_cy: float, broadcast: bool = True):
        self.zoom = float(np.clip(zoom, 0.5, 8.0))
        self.norm_cx = float(np.clip(norm_cx, 0.0, 1.0))
        self.norm_cy = float(np.clip(norm_cy, 0.0, 1.0))
        self.draw()
        if broadcast and self.sync_group is not None:
            self.sync_group.broadcast(self, self.zoom, self.norm_cx, self.norm_cy)

    def reset_view(self):
        self.set_view(1.0, 0.5, 0.5, broadcast=True)

    def step_zoom(self, factor: float):
        if self.image is None:
            return
        self.set_view(self.zoom * factor, self.norm_cx, self.norm_cy, broadcast=True)

    def _on_wheel(self, event):
        if self.image is None:
            return
        factor = 1.22 if event.delta > 0 else (1.0 / 1.22)
        self._zoom_at(factor, event.x, event.y)

    def _zoom_at(self, factor: float, cx: float, cy: float):
        if self.image is None:
            return
        cw = max(1, self.canvas.winfo_width())
        ch = max(1, self.canvas.winfo_height())
        iw, ih = self.image.size
        base_scale = min((cw - 6) / iw, (ch - 6) / ih)
        old_scale = max(1e-6, base_scale * self.zoom)
        new_zoom = float(np.clip(self.zoom * factor, 0.5, 8.0))
        new_scale = max(1e-6, base_scale * new_zoom)

        # Keep image point under cursor stationary during zoom
        img_x = self.norm_cx * iw + (cx - cw * 0.5) / old_scale
        img_y = self.norm_cy * ih + (cy - ch * 0.5) / old_scale
        new_cx = (img_x - (cx - cw * 0.5) / new_scale) / iw
        new_cy = (img_y - (cy - ch * 0.5) / new_scale) / ih
        self.set_view(new_zoom, new_cx, new_cy, broadcast=True)

    def _pan_start(self, event):
        self._drag_last = (event.x, event.y)

    def _pan_move(self, event):
        if self.image is None or self._drag_last is None:
            return
        dx = event.x - self._drag_last[0]
        dy = event.y - self._drag_last[1]
        self._drag_last = (event.x, event.y)
        iw, ih = self.image.size
        scale = max(1e-6, self._last_scale)
        new_cx = self.norm_cx - dx / (scale * iw)
        new_cy = self.norm_cy - dy / (scale * ih)
        self.set_view(self.zoom, new_cx, new_cy, broadcast=True)

    def _on_double_click(self, event):
        if self.image is None:
            return
        if abs(self.zoom - 1.0) < 0.15:
            self._zoom_at(2.5, event.x, event.y)
        else:
            self.reset_view()

    def draw(self):
        c = self.canvas
        c.delete("all")
        self.zoom_lbl.set(f"{int(round(self.zoom * 100))}%")
        if self.image is None:
            return
        cw = max(16, c.winfo_width())
        ch = max(16, c.winfo_height())
        iw, ih = self.image.size
        base_scale = min((cw - 6) / iw, (ch - 6) / ih)
        scale = max(1e-4, base_scale * self.zoom)
        self._last_scale = scale

        # Fast viewport crop so 8x zoom on high-res photos stays instant with low RAM!
        view_w_img = cw / scale
        view_h_img = ch / scale
        x0 = self.norm_cx * iw - view_w_img * 0.5
        y0 = self.norm_cy * ih - view_h_img * 0.5
        x1 = x0 + view_w_img
        y1 = y0 + view_h_img

        ix0 = max(0, int(np.floor(x0)))
        iy0 = max(0, int(np.floor(y0)))
        ix1 = min(iw, int(np.ceil(x1)))
        iy1 = min(ih, int(np.ceil(y1)))
        if ix1 <= ix0 or iy1 <= iy0:
            return

        crop = self.image.crop((ix0, iy0, ix1, iy1))
        dw = max(1, int(round((ix1 - ix0) * scale)))
        dh = max(1, int(round((iy1 - iy0) * scale)))
        interp = Image.Resampling.NEAREST if self.zoom >= 3.5 else Image.Resampling.BILINEAR
        if self.zoom <= 1.05:
            interp = Image.Resampling.LANCZOS
        resized = crop.resize((dw, dh), interp)
        self.photo = ImageTk.PhotoImage(resized, master=c)
        px = int(round((ix0 - x0) * scale))
        py = int(round((iy0 - y0) * scale))
        c.create_image(px, py, image=self.photo, anchor="nw")

    def open_lightbox(self):
        if self.raw_arr is None:
            return
        LightboxDialog(self.winfo_toplevel(), self.panel_title, self.raw_arr)


class LightboxDialog(tk.Toplevel):
    """Full-size zoomable image inspector popup."""

    def __init__(self, master, title: str, arr: np.ndarray):
        super().__init__(master)
        self.title(f"FITQKM | Phóng lớn — {title}")
        self.geometry("1040x820")
        self.minsize(640, 480)
        panel = ZoomableImagePanel(self, f"{title} (Cuộn chuột để Zoom · Kéo chuột trái để Di chuyển · Nhấp đúp để Zoom 2.5×)")
        panel.pack(fill="both", expand=True, padx=8, pady=8)
        panel.show(arr, reset_zoom=True)


class MaskEditorDialog(tk.Toplevel):
    """Interactive Brush & Polygon Mask Editor with Zoom/Pan, Undo, Apply, and Dataset Feedback Save."""

    def __init__(
        self,
        master,
        title: str,
        image_rgb: np.ndarray,
        initial_mask: np.ndarray,
        on_apply,
        on_save_dataset=None,
        overlay_color=(34, 214, 122),
    ):
        super().__init__(master)
        self.title(f"FITQKM | {title}")
        self.geometry("1120x820")
        self.minsize(780, 560)
        self.transient(master)
        self.grab_set()

        self.rgb = np.ascontiguousarray(image_rgb[:, :, :3])
        self.h, self.w = self.rgb.shape[:2]
        self.orig_mask = np.asarray(initial_mask, dtype=bool).copy()
        self.mask = self.orig_mask.copy()
        self.undo_stack: list[np.ndarray] = []
        self.poly_pts: list[tuple[float, float]] = []
        self.on_apply = on_apply
        self.on_save_dataset = on_save_dataset
        self.overlay_color = np.array(overlay_color, dtype=np.float32)

        self.zoom = 1.0
        self.norm_cx = 0.5
        self.norm_cy = 0.5
        self._scale = 1.0
        self._origin = (0.0, 0.0)
        self._pan_last = None
        self._painting = False
        self._last_img_pt = None
        self.photo = None

        # Top tool bar
        tb1 = ttk.Frame(self, padding=(8, 6))
        tb1.pack(fill="x")
        self.tool = tk.StringVar(value="brush_add")
        ttk.Radiobutton(tb1, text="+ Cọ thêm vùng", variable=self.tool, value="brush_add", command=self._clear_poly).pack(side="left", padx=(0, 6))
        ttk.Radiobutton(tb1, text="− Cọ xóa vùng", variable=self.tool, value="brush_erase", command=self._clear_poly).pack(side="left", padx=(0, 6))
        ttk.Radiobutton(tb1, text="⬟ Đa giác thêm", variable=self.tool, value="poly_add", command=self._clear_poly).pack(side="left", padx=(0, 6))
        ttk.Radiobutton(tb1, text="⬟ Đa giác xóa", variable=self.tool, value="poly_erase", command=self._clear_poly).pack(side="left", padx=(0, 10))

        ttk.Label(tb1, text="Cỡ cọ:").pack(side="left")
        self.brush_size = tk.IntVar(value=max(10, min(32, int(min(self.h, self.w) * 0.03))))
        ttk.Scale(tb1, from_=4, to=80, orient="horizontal", variable=self.brush_size, length=110).pack(side="left", padx=(3, 4))
        self.brush_lbl = tk.StringVar(value=f"{self.brush_size.get()}px")
        self.brush_size.trace_add("write", lambda *_: self.brush_lbl.set(f"{int(self.brush_size.get())}px"))
        ttk.Label(tb1, textvariable=self.brush_lbl, width=5).pack(side="left", padx=(0, 8))

        self.show_overlay = tk.BooleanVar(value=True)
        ttk.Checkbutton(tb1, text="Hiện lớp phủ", variable=self.show_overlay, command=self.draw).pack(side="left", padx=(0, 8))
        ttk.Button(tb1, text="Đóng đa giác (Enter)", command=self.apply_polygon).pack(side="left", padx=(0, 4))
        ttk.Button(tb1, text="Hoàn tác (Ctrl+Z)", command=self.undo).pack(side="left", padx=(0, 4))
        ttk.Button(tb1, text="Đặt lại", command=self.reset_initial).pack(side="left", padx=(0, 4))
        ttk.Button(tb1, text="Xóa trắng", command=self.clear_all).pack(side="left")

        # Second bar: Zoom + coverage info
        tb2 = ttk.Frame(self, padding=(8, 2))
        tb2.pack(fill="x")
        ttk.Button(tb2, text="Zoom −", command=lambda: self._step_zoom(0.8)).pack(side="left", padx=(0, 3))
        self.zoom_lbl = tk.StringVar(value="100%")
        ttk.Label(tb2, textvariable=self.zoom_lbl, width=6, anchor="center").pack(side="left")
        ttk.Button(tb2, text="Zoom +", command=lambda: self._step_zoom(1.25)).pack(side="left", padx=(3, 4))
        ttk.Button(tb2, text="Vừa khung", command=self.fit_view).pack(side="left", padx=(0, 12))
        self.cov_var = tk.StringVar(value="")
        ttk.Label(tb2, textvariable=self.cov_var, foreground="#12483b").pack(side="left")
        ttk.Label(tb2, text="Cuộn chuột: Zoom | Chuột phải kéo: Di chuyển ảnh | Chuột trái: Vẽ / Chọn điểm", foreground="#4a5d57").pack(side="right")

        self.canvas = tk.Canvas(self, bg="#252c29", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True, padx=8, pady=4)
        self.canvas.bind("<Configure>", lambda e: self.draw())
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.canvas.bind("<ButtonPress-1>", self._on_left_down)
        self.canvas.bind("<B1-Motion>", self._on_left_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_left_up)
        self.canvas.bind("<ButtonPress-3>", self._pan_start)
        self.canvas.bind("<B3-Motion>", self._pan_move)
        self.canvas.bind("<ButtonPress-2>", self._pan_start)
        self.canvas.bind("<B2-Motion>", self._pan_move)
        self.bind("<Control-z>", lambda e: self.undo())
        self.bind("<Return>", lambda e: self.apply_polygon())

        # Bottom action bar
        bot = ttk.Frame(self, padding=(8, 6))
        bot.pack(fill="x")
        ttk.Label(bot, text="Ghi chú (tùy chọn):").pack(side="left")
        self.note_var = tk.StringVar(value="")
        ttk.Entry(bot, textvariable=self.note_var, width=34).pack(side="left", padx=(4, 12))
        ttk.Button(bot, text="Đóng", command=self.destroy).pack(side="right", padx=(6, 0))
        ttk.Button(bot, text="✓ Áp dụng vào Thử đồ", command=self._do_apply, style="Accent.TButton").pack(side="right", padx=(6, 0))
        if self.on_save_dataset is not None:
            ttk.Button(bot, text="💾 Lưu vào Dataset Train + Áp dụng", command=self._do_save_and_apply).pack(side="right")

        self.after(30, self.draw)

    def _push_undo(self):
        self.undo_stack.append(self.mask.copy())
        if len(self.undo_stack) > 25:
            self.undo_stack.pop(0)

    def undo(self):
        if self.poly_pts:
            self.poly_pts.pop()
            self.draw()
            return
        if self.undo_stack:
            self.mask = self.undo_stack.pop()
            self.draw()

    def reset_initial(self):
        self._push_undo()
        self.mask = self.orig_mask.copy()
        self.poly_pts.clear()
        self.draw()

    def clear_all(self):
        self._push_undo()
        self.mask[:] = False
        self.poly_pts.clear()
        self.draw()

    def _clear_poly(self):
        self.poly_pts.clear()
        self.draw()

    def fit_view(self):
        self.zoom = 1.0
        self.norm_cx = 0.5
        self.norm_cy = 0.5
        self.draw()

    def _step_zoom(self, factor: float):
        self.zoom = float(np.clip(self.zoom * factor, 0.5, 8.0))
        self.draw()

    def _on_wheel(self, event):
        factor = 1.22 if event.delta > 0 else (1.0 / 1.22)
        cw, ch = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        ix, iy = self._canvas_to_img(event.x, event.y)
        base = min((cw - 12) / self.w, (ch - 12) / self.h)
        new_zoom = float(np.clip(self.zoom * factor, 0.5, 8.0))
        new_scale = max(1e-5, base * new_zoom)
        self.norm_cx = float(np.clip((ix - (event.x - cw * 0.5) / new_scale) / self.w, 0.0, 1.0))
        self.norm_cy = float(np.clip((iy - (event.y - ch * 0.5) / new_scale) / self.h, 0.0, 1.0))
        self.zoom = new_zoom
        self.draw()

    def _pan_start(self, event):
        self._pan_last = (event.x, event.y)

    def _pan_move(self, event):
        if self._pan_last is None:
            return
        dx, dy = event.x - self._pan_last[0], event.y - self._pan_last[1]
        self._pan_last = (event.x, event.y)
        sc = max(1e-5, self._scale)
        self.norm_cx = float(np.clip(self.norm_cx - dx / (sc * self.w), 0.0, 1.0))
        self.norm_cy = float(np.clip(self.norm_cy - dy / (sc * self.h), 0.0, 1.0))
        self.draw()

    def _canvas_to_img(self, cx: float, cy: float) -> tuple[float, float]:
        ox, oy = self._origin
        sc = max(1e-5, self._scale)
        return ((cx - ox) / sc, (cy - oy) / sc)

    def _img_to_canvas(self, ix: float, iy: float) -> tuple[float, float]:
        ox, oy = self._origin
        return (ox + ix * self._scale, oy + iy * self._scale)

    def _paint_stroke(self, pt0, pt1):
        val = 1 if self.tool.get() == "brush_add" else 0
        r = max(1, int(round(self.brush_size.get())))
        m_u8 = self.mask.astype(np.uint8)
        p0 = (int(round(pt0[0])), int(round(pt0[1])))
        p1 = (int(round(pt1[0])), int(round(pt1[1])))
        cv2.line(m_u8, p0, p1, val, thickness=max(1, 2 * r))
        cv2.circle(m_u8, p1, r, val, -1)
        self.mask = m_u8 > 0

    def _on_left_down(self, event):
        ix, iy = self._canvas_to_img(event.x, event.y)
        if not (0 <= ix < self.w and 0 <= iy < self.h):
            return
        mode = self.tool.get()
        if mode in ("poly_add", "poly_erase"):
            self.poly_pts.append((ix, iy))
            self.draw()
        else:
            self._push_undo()
            self._painting = True
            self._last_img_pt = (ix, iy)
            self._paint_stroke((ix, iy), (ix, iy))
            self.draw()

    def _on_left_drag(self, event):
        if not self._painting or self._last_img_pt is None:
            return
        ix, iy = self._canvas_to_img(event.x, event.y)
        self._paint_stroke(self._last_img_pt, (ix, iy))
        self._last_img_pt = (ix, iy)
        self.draw()

    def _on_left_up(self, event):
        self._painting = False
        self._last_img_pt = None

    def apply_polygon(self):
        if len(self.poly_pts) < 3:
            return
        self._push_undo()
        val = 1 if self.tool.get() == "poly_add" else 0
        pts = np.array([[int(round(x)), int(round(y))] for x, y in self.poly_pts], dtype=np.int32)
        m_u8 = self.mask.astype(np.uint8)
        cv2.fillPoly(m_u8, [pts], val)
        self.mask = m_u8 > 0
        self.poly_pts.clear()
        self.draw()

    def draw(self):
        cw = max(16, self.canvas.winfo_width())
        ch = max(16, self.canvas.winfo_height())
        base = min((cw - 12) / self.w, (ch - 12) / self.h)
        sc = max(1e-4, base * self.zoom)
        self._scale = sc

        view_w = cw / sc
        view_h = ch / sc
        x0 = self.norm_cx * self.w - view_w * 0.5
        y0 = self.norm_cy * self.h - view_h * 0.5
        self._origin = (-x0 * sc, -y0 * sc)

        ix0 = max(0, int(np.floor(x0)))
        iy0 = max(0, int(np.floor(y0)))
        ix1 = min(self.w, int(np.ceil(x0 + view_w)))
        iy1 = min(self.h, int(np.ceil(y0 + view_h)))
        self.canvas.delete("all")
        self.zoom_lbl.set(f"{int(round(self.zoom * 100))}%")
        self.cov_var.set(f"Độ phủ mask: {100.0 * float(self.mask.mean()):.1f}% ({int(self.mask.sum()):,} px)")
        if ix1 <= ix0 or iy1 <= iy0:
            return

        sub_rgb = self.rgb[iy0:iy1, ix0:ix1].astype(np.float32)
        if self.show_overlay.get():
            sub_m = self.mask[iy0:iy1, ix0:ix1]
            sub_rgb[sub_m] = sub_rgb[sub_m] * 0.58 + self.overlay_color * 0.42
            # Crisp 1px contour line around mask
            edge = cv2.morphologyEx(sub_m.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
            sub_rgb[edge] = np.array([255.0, 240.0, 90.0], dtype=np.float32)

        pil = Image.fromarray(np.rint(np.clip(sub_rgb, 0, 255)).astype(np.uint8))
        dw = max(1, int(round((ix1 - ix0) * sc)))
        dh = max(1, int(round((iy1 - iy0) * sc)))
        resized = pil.resize((dw, dh), Image.Resampling.NEAREST if self.zoom >= 3.0 else Image.Resampling.BILINEAR)
        self.photo = ImageTk.PhotoImage(resized, master=self.canvas)
        px = int(round((ix0 - x0) * sc))
        py = int(round((iy0 - y0) * sc))
        self.canvas.create_image(px, py, image=self.photo, anchor="nw")

        if self.poly_pts:
            cpts = [self._img_to_canvas(x, y) for x, y in self.poly_pts]
            if len(cpts) > 1:
                self.canvas.create_line(*[v for pt in cpts for v in pt], fill="#f6bf36", width=2)
            for cx, cy in cpts:
                self.canvas.create_oval(cx - 4, cy - 4, cx + 4, cy + 4, fill="#f6bf36", outline="#000")

    def _do_apply(self):
        self.on_apply(self.mask.copy())
        self.destroy()

    def _do_save_and_apply(self):
        if self.on_save_dataset is None:
            return
        try:
            info = self.on_save_dataset(self.mask.copy(), self.note_var.get().strip())
        except Exception as e:
            messagebox.showerror("Không lưu được vào Dataset", str(e), parent=self)
            return
        self.on_apply(self.mask.copy())
        messagebox.showinfo(
            "Đã lưu vào Dataset huấn luyện",
            f"Đã thêm mẫu đã chỉnh tay vào bộ dữ liệu tích lũy:\n{info.get('saved_dir', '')}\n\n"
            f"Mask đã được áp dụng ngay cho phiên thử đồ hiện tại.",
            parent=self,
        )
        self.destroy()


class PoseEditorDialog(tk.Toplevel):
    """Interactive 17-Keypoint COCO Skeleton Editor with Zoom/Pan, Live Validation & YOLO-Pose Export."""

    def __init__(self, master, image_rgb: np.ndarray, initial_pose: dict, on_apply, on_save_dataset=None):
        super().__init__(master)
        self.title("FITQKM | Chỉnh sửa Khung xương (17 khớp COCO) & Tích lũy Dataset Pose")
        self.geometry("1120x820")
        self.minsize(780, 560)
        self.transient(master)
        self.grab_set()

        self.rgb = np.ascontiguousarray(image_rgb[:, :, :3])
        self.h, self.w = self.rgb.shape[:2]
        self.orig_pose = copy.deepcopy(initial_pose)
        self.pose = copy.deepcopy(initial_pose)
        if not self.pose.get("keypoints"):
            self.pose["keypoints"] = {n: {"x": self.w * 0.5, "y": self.h * 0.5, "conf": 0.0} for n in COCO_NAMES}
        self.pose["people"] = 1
        self.undo_stack: list[dict] = []
        self.on_apply = on_apply
        self.on_save_dataset = on_save_dataset

        self.zoom = 1.0
        self.norm_cx = 0.5
        self.norm_cy = 0.5
        self._scale = 1.0
        self._origin = (0.0, 0.0)
        self._pan_last = None
        self._active_kp: str | None = None
        self.photo = None

        tb = ttk.Frame(self, padding=(8, 6))
        tb.pack(fill="x")
        ttk.Button(tb, text="Zoom −", command=lambda: self._step_zoom(0.8)).pack(side="left", padx=(0, 3))
        self.zoom_lbl = tk.StringVar(value="100%")
        ttk.Label(tb, textvariable=self.zoom_lbl, width=6, anchor="center").pack(side="left")
        ttk.Button(tb, text="Zoom +", command=lambda: self._step_zoom(1.25)).pack(side="left", padx=(3, 4))
        ttk.Button(tb, text="Vừa khung", command=self.fit_view).pack(side="left", padx=(0, 10))
        ttk.Button(tb, text="Hoàn tác (Ctrl+Z)", command=self.undo).pack(side="left", padx=(0, 4))
        ttk.Button(tb, text="Đặt lại YOLO gốc", command=self.reset_initial).pack(side="left", padx=(0, 10))
        self.show_labels = tk.BooleanVar(value=True)
        ttk.Checkbutton(tb, text="Hiện tên khớp", variable=self.show_labels, command=self.draw).pack(side="left")
        ttk.Label(tb, text="Kéo chuột trái: Sửa khớp | Chuột phải lên khớp: Ẩn/Hiện | Chuột phải kéo: Di chuyển | Cuộn: Zoom", foreground="#4a5d57").pack(side="right")

        self.val_var = tk.StringVar(value="")
        ttk.Label(self, textvariable=self.val_var, padding=(10, 2), foreground="#12483b").pack(anchor="w")

        self.canvas = tk.Canvas(self, bg="#252c29", highlightthickness=0, cursor="hand2")
        self.canvas.pack(fill="both", expand=True, padx=8, pady=4)
        self.canvas.bind("<Configure>", lambda e: self.draw())
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.canvas.bind("<ButtonPress-1>", self._on_left_down)
        self.canvas.bind("<B1-Motion>", self._on_left_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_left_up)
        self.canvas.bind("<ButtonPress-3>", self._on_right_down)
        self.canvas.bind("<B3-Motion>", self._pan_move)
        self.canvas.bind("<ButtonPress-2>", self._pan_start)
        self.canvas.bind("<B2-Motion>", self._pan_move)
        self.bind("<Control-z>", lambda e: self.undo())

        bot = ttk.Frame(self, padding=(8, 6))
        bot.pack(fill="x")
        self.sel_var = tk.StringVar(value="Chọn và kéo trực tiếp vào chấm tròn của khớp xương để điều chỉnh.")
        ttk.Label(bot, textvariable=self.sel_var).pack(side="left")
        ttk.Button(bot, text="Đóng", command=self.destroy).pack(side="right", padx=(6, 0))
        ttk.Button(bot, text="✓ Áp dụng Khung xương", command=self._do_apply, style="Accent.TButton").pack(side="right", padx=(6, 0))
        if self.on_save_dataset is not None:
            ttk.Button(bot, text="💾 Lưu YOLO-Pose vào Dataset + Áp dụng", command=self._do_save_and_apply).pack(side="right")

        self._refresh_validation()
        self.after(30, self.draw)

    def _refresh_validation(self):
        v = validate_person_input(self.pose, (self.h, self.w, 3))
        if v.is_valid and v.severity == "ok":
            self.val_var.set("Kiểm tra tư thế trực tiếp: ✓ Đạt chuẩn đứng thẳng chính diện.")
        elif v.is_valid:
            self.val_var.set("Kiểm tra tư thế: ⚠ Cảnh báo — " + "; ".join(v.issues[:2]))
        else:
            self.val_var.set("Kiểm tra tư thế: ✗ Chưa đạt — " + "; ".join(v.issues[:2]))

    def _push_undo(self):
        self.undo_stack.append(copy.deepcopy(self.pose))
        if len(self.undo_stack) > 30:
            self.undo_stack.pop(0)

    def undo(self):
        if self.undo_stack:
            self.pose = self.undo_stack.pop()
            self._refresh_validation()
            self.draw()

    def reset_initial(self):
        self._push_undo()
        self.pose = copy.deepcopy(self.orig_pose)
        self._refresh_validation()
        self.draw()

    def fit_view(self):
        self.zoom = 1.0
        self.norm_cx = 0.5
        self.norm_cy = 0.5
        self.draw()

    def _step_zoom(self, factor: float):
        self.zoom = float(np.clip(self.zoom * factor, 0.5, 6.0))
        self.draw()

    def _on_wheel(self, event):
        factor = 1.22 if event.delta > 0 else (1.0 / 1.22)
        cw, ch = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        ix, iy = self._canvas_to_img(event.x, event.y)
        base = min((cw - 12) / self.w, (ch - 12) / self.h)
        new_zoom = float(np.clip(self.zoom * factor, 0.5, 6.0))
        new_scale = max(1e-5, base * new_zoom)
        self.norm_cx = float(np.clip((ix - (event.x - cw * 0.5) / new_scale) / self.w, 0.0, 1.0))
        self.norm_cy = float(np.clip((iy - (event.y - ch * 0.5) / new_scale) / self.h, 0.0, 1.0))
        self.zoom = new_zoom
        self.draw()

    def _canvas_to_img(self, cx: float, cy: float) -> tuple[float, float]:
        ox, oy = self._origin
        sc = max(1e-5, self._scale)
        return ((cx - ox) / sc, (cy - oy) / sc)

    def _img_to_canvas(self, ix: float, iy: float) -> tuple[float, float]:
        ox, oy = self._origin
        return (ox + ix * self._scale, oy + iy * self._scale)

    def _nearest_kp(self, cx: float, cy: float, max_dist_px: float = 16.0) -> str | None:
        best_k, best_d = None, max_dist_px
        kps = self.pose.get("keypoints", {})
        for name in COCO_NAMES:
            pt = kps.get(name)
            if not pt:
                continue
            kx, ky = self._img_to_canvas(pt["x"], pt["y"])
            d = float(np.hypot(kx - cx, ky - cy))
            if d < best_d:
                best_d = d
                best_k = name
        return best_k

    def _on_left_down(self, event):
        k = self._nearest_kp(event.x, event.y)
        if k is not None:
            self._push_undo()
            self._active_kp = k
            pt = self.pose["keypoints"][k]
            self.sel_var.set(f"Đang chỉnh: {COCO_VI_NAMES.get(k, k)} ({pt['x']:.1f}, {pt['y']:.1f})")
            self.draw()

    def _on_left_drag(self, event):
        if self._active_kp is None:
            return
        ix, iy = self._canvas_to_img(event.x, event.y)
        ix = float(np.clip(ix, 1.0, self.w - 2.0))
        iy = float(np.clip(iy, 1.0, self.h - 2.0))
        self.pose["keypoints"][self._active_kp] = {"x": ix, "y": iy, "conf": 0.99}
        self.sel_var.set(f"Đang chỉnh: {COCO_VI_NAMES.get(self._active_kp, self._active_kp)} ({ix:.1f}, {iy:.1f})")
        self.draw()

    def _on_left_up(self, event):
        if self._active_kp is not None:
            self._active_kp = None
            self._refresh_validation()
            self.draw()

    def _pan_start(self, event):
        self._pan_last = (event.x, event.y)

    def _on_right_down(self, event):
        k = self._nearest_kp(event.x, event.y, max_dist_px=12.0)
        if k is not None:
            self._push_undo()
            cur = float(self.pose["keypoints"][k].get("conf", 0.0))
            self.pose["keypoints"][k]["conf"] = 0.0 if cur >= 0.25 else 0.99
            self._refresh_validation()
            self.draw()
            self._pan_last = None
        else:
            self._pan_last = (event.x, event.y)

    def _pan_move(self, event):
        if self._pan_last is None:
            return
        dx, dy = event.x - self._pan_last[0], event.y - self._pan_last[1]
        self._pan_last = (event.x, event.y)
        sc = max(1e-5, self._scale)
        self.norm_cx = float(np.clip(self.norm_cx - dx / (sc * self.w), 0.0, 1.0))
        self.norm_cy = float(np.clip(self.norm_cy - dy / (sc * self.h), 0.0, 1.0))
        self.draw()

    def draw(self):
        cw = max(16, self.canvas.winfo_width())
        ch = max(16, self.canvas.winfo_height())
        base = min((cw - 12) / self.w, (ch - 12) / self.h)
        sc = max(1e-4, base * self.zoom)
        self._scale = sc

        view_w, view_h = cw / sc, ch / sc
        x0 = self.norm_cx * self.w - view_w * 0.5
        y0 = self.norm_cy * self.h - view_h * 0.5
        self._origin = (-x0 * sc, -y0 * sc)

        ix0, iy0 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
        ix1, iy1 = min(self.w, int(np.ceil(x0 + view_w))), min(self.h, int(np.ceil(y0 + view_h)))
        self.canvas.delete("all")
        self.zoom_lbl.set(f"{int(round(self.zoom * 100))}%")
        if ix1 <= ix0 or iy1 <= iy0:
            return

        pil = Image.fromarray(self.rgb[iy0:iy1, ix0:ix1])
        dw, dh = max(1, int(round((ix1 - ix0) * sc))), max(1, int(round((iy1 - iy0) * sc)))
        resized = pil.resize((dw, dh), Image.Resampling.BILINEAR)
        self.photo = ImageTk.PhotoImage(resized, master=self.canvas)
        self.canvas.create_image(int(round((ix0 - x0) * sc)), int(round((iy0 - y0) * sc)), image=self.photo, anchor="nw")

        kps = self.pose.get("keypoints", {})
        for a, b, col in SKELETON_EDGES:
            pa, pb = kps.get(a), kps.get(b)
            if pa and pb and pa.get("conf", 0) >= 0.25 and pb.get("conf", 0) >= 0.25:
                ax, ay = self._img_to_canvas(pa["x"], pa["y"])
                bx, by = self._img_to_canvas(pb["x"], pb["y"])
                self.canvas.create_line(ax, ay, bx, by, fill=col, width=3)

        for name in COCO_NAMES:
            pt = kps.get(name)
            if not pt:
                continue
            kx, ky = self._img_to_canvas(pt["x"], pt["y"])
            vis = pt.get("conf", 0) >= 0.25
            fill = "#ffeb3b" if name == self._active_kp else ("#22d67a" if vis else "#64748b")
            r = 7 if name == self._active_kp else 5
            self.canvas.create_oval(kx - r, ky - r, kx + r, ky + r, fill=fill, outline="#000", width=2)
            if self.show_labels.get() and vis:
                short = COCO_VI_NAMES.get(name, name).split(" (")[0]
                self.canvas.create_text(kx + 9, ky - 8, text=short, fill="#ffffff", anchor="w", font=("Segoe UI", 8, "bold"))

    def _do_apply(self):
        self.on_apply(copy.deepcopy(self.pose))
        self.destroy()

    def _do_save_and_apply(self):
        if self.on_save_dataset is None:
            return
        try:
            info = self.on_save_dataset(copy.deepcopy(self.pose))
        except Exception as e:
            messagebox.showerror("Không lưu được nhãn Pose", str(e), parent=self)
            return
        self.on_apply(copy.deepcopy(self.pose))
        messagebox.showinfo(
            "Đã lưu vào Dataset Pose",
            f"Đã lưu ảnh + nhãn YOLO-Pose (.txt & .json) vào:\n{info.get('saved_dir', '')}\n\n"
            f"Khung xương mới đã được áp dụng cho phiên thử đồ hiện tại.",
            parent=self,
        )
        self.destroy()
