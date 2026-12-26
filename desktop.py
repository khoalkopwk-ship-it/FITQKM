"""FITQKM desktop entry point. Native Tkinter offline Virtual Try-On Studio, no FastAPI or browser."""
import argparse
from pathlib import Path
import json
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
from PIL import Image

from processing import analyze_person, analyze_product, save_result, read_image
from core.controller import TryOnController, TryOnConfig
from core.warping import WARP_METHODS
from core.inpainting import INPAINT_METHODS
from core.compositing import COMPOSITE_METHODS, COLOR_PRESERVE_METHODS
from core.human_analysis.body import pose_model
from core.feedback_dataset import (
    save_product_mask_feedback,
    save_person_mask_feedback,
    save_pose_feedback,
    get_feedback_counts,
)
from core.desktop_widgets import (
    SyncZoomController,
    ZoomableImagePanel,
    MaskEditorDialog,
    PoseEditorDialog,
)

PRODUCT_METHODS = {
    "Hybrid (Stage 2C)": "hybrid",
    "Product U-Net (Stage 2C)": "unet",
    "Tự động (Truyền thống)": "auto",
    "Flood Fill": "flood",
    "Lab + Flood Fill": "lab",
    "Lab + GrabCut": "grabcut",
}
WEAR_MODES = {"Tự động": "auto", "Replace Mode (Thay áo)": "replace", "Layer Mode (Mặc ngoài)": "layer"}
TRYON_ENGINES = {
    "CatVTON AI (Tối ưu ~25s)": ("catvton", "fast"),
    "CatVTON AI (Nét cao ~45s)": ("catvton", "high"),
    "Classic DIP (Baseline ~1.5s)": ("classic_dip", "fast"),
}
CATVTON_FRAMING = {
    "Full-Frame 768×1024 (Chuẩn)": True,
    "ROI Crop (Baseline cũ)": False,
}
GARMENT_TYPES = {
    "Tự động": None,
    "Áo thun tay ngắn": "tshirt_short",
    "Áo thun tay dài": "tshirt_long",
    "Áo thun oversize": "oversize_tshirt",
    "Polo tay ngắn": "polo_short",
    "Polo tay dài": "polo_long",
    "Sơ mi tay ngắn": "shirt_short",
    "Sơ mi tay dài": "shirt_long",
    "Áo len": "sweater",
    "Hoodie": "hoodie",
    "Vest / Blazer": "blazer",
    "Gile": "gile",
    "Áo khoác khóa kéo": "jacket_zip",
    "Áo ba lỗ": "tank_top",
}
RADII = {"Tự động (0)": 0, "Chi tiết (1)": 1, "Cân bằng (2)": 2, "Khử nhiễu mạnh (3)": 3}
FILE_TYPES = [("Ảnh", "*.jpg *.jpeg *.png *.webp *.bmp"), ("Tất cả", "*.*")]
BG = "#f3f5f3"


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("FITQKM | Studio Thử Trang Phục Ảo Desktop (Offline · HCMUTE DIP)")
        self.geometry("1440x900")
        self.minsize(1100, 720)
        self.configure(bg=BG)

        style = ttk.Style(self)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("TFrame", background=BG)
        style.configure("TLabel", background=BG, foreground="#1e362e")
        style.configure("TLabelframe", background=BG)
        style.configure("TLabelframe.Label", background=BG, foreground="#12483b", font=("Segoe UI", 9, "bold"))
        style.configure("TButton", padding=5)
        style.configure("Header.TLabel", font=("Segoe UI", 18, "bold"), foreground="#0f473a")
        style.configure("Sub.TLabel", font=("Segoe UI", 9), foreground="#425e55")
        style.configure("Accent.TButton", background="#135d4f", foreground="white", font=("Segoe UI", 9, "bold"))
        style.map("Accent.TButton", background=[("active", "#247a68"), ("disabled", "#9cb5ae")])

        self.controller = TryOnController()
        self.jobs = queue.Queue()
        self.paths = {"person": None, "product": None}
        self.mask_path: Path | None = None
        self.product_weights: Path | None = None
        self.product_gt: Path | None = None
        self.results = {}
        self.pinned_a = None  # Snapshot A for side-by-side comparison
        self.busy = False
        self.controls = []
        self.catvton_controls = []
        self.classic_controls = []
        self.panels = {}
        self.info = {}

        # Manual Human-in-the-Loop overrides (passed directly into TryOnController.run!)
        self.manual_pose_override: dict | None = None
        self.manual_person_mask: np.ndarray | None = None
        self.manual_product_mask: np.ndarray | None = None
        self.manual_protect_mask: np.ndarray | None = None

        # Shared reactive variables synced cleanly across ALL tabs
        self.research_mode = tk.BooleanVar(value=False)
        self.sync_zoom_var = tk.BooleanVar(value=True)
        self.engine_var = tk.StringVar(value="CatVTON AI (Tối ưu ~25s)")
        self.product_method_var = tk.StringVar(value="Hybrid (Stage 2C)")
        self.radius_var = tk.StringVar(value="Tự động (0)")
        self.wear_mode_var = tk.StringVar(value="Tự động")
        self.garment_type_var = tk.StringVar(value="Tự động")
        self.cat_frame_var = tk.StringVar(value="Full-Frame 768×1024 (Chuẩn)")
        self.cat_steps_var = tk.IntVar(value=20)
        self.cat_seed_var = tk.IntVar(value=42)
        self.warp_var = tk.StringVar(value="piecewise_affine")
        self.inpaint_var = tk.StringVar(value="skin_aware_hybrid")
        self.comp_var = tk.StringVar(value="edge_aware")
        self.color_var = tk.StringVar(value="adaptive_cielab")
        self.detail_var = tk.BooleanVar(value=True)
        self.width_var = tk.DoubleVar(value=1.0)
        self.length_var = tk.DoubleVar(value=1.0)
        self.allow_warn_pose_var = tk.BooleanVar(value=True)

        # Synchronized zoom controllers
        self.tryon_sync = SyncZoomController(enabled=True)
        self.compare_sync = SyncZoomController(enabled=True)
        self.person_sync = SyncZoomController(enabled=True)
        self.product_sync = SyncZoomController(enabled=True)

        # Header
        header = ttk.Frame(self, padding=(14, 8))
        header.pack(fill="x")
        ttk.Label(header, text="FITQKM", style="Header.TLabel").pack(side="left")
        ttk.Label(header, text="  Desktop Virtual Try-On Studio (100% Offline · HCMUTE DIP)", style="Sub.TLabel").pack(side="left", padx=6)

        self.feedback_badge = tk.StringVar(value="")
        ttk.Label(header, textvariable=self.feedback_badge, foreground="#135d4f", font=("Segoe UI", 9, "bold")).pack(side="right", padx=(10, 0))
        ttk.Checkbutton(
            header, text="Đồng bộ Zoom/Pan", variable=self.sync_zoom_var,
            command=self._toggle_sync_zoom,
        ).pack(side="right", padx=(8, 0))
        ttk.Checkbutton(
            header, text="Chế độ nghiên cứu (Hiện tầng trung gian)", variable=self.research_mode,
            command=self._toggle_research_mode,
        ).pack(side="right")

        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill="both", expand=True, padx=12, pady=(0, 6))

        self.build_tryon_page()
        self.build_compare_page()
        self.build_inspect_page("person", "Kiểm tra người mẫu", [
            ("person", "Ảnh gốc"), ("raw", "Mask ban đầu"), ("refined", "Refined"),
            ("overlay", "Overlay"), ("alpha", "Alpha"), ("cutout", "Áo tách nền"),
        ], self.person_sync)
        self.build_inspect_page("product", "Kiểm tra sản phẩm", [
            ("product", "Ảnh sản phẩm"), ("mask", "Mask sản phẩm"), ("cutout", "Sản phẩm tách nền"),
            ("alpha", "Alpha"), ("overlay", "Overlay"), ("difference", "So với Flood Fill"),
        ], self.product_sync)

        # Status bar
        self.status = tk.StringVar(value="Chọn ảnh người mẫu và ảnh sản phẩm để bắt đầu. Cuộn chuột trên bất kỳ khung ảnh nào để Phóng to / Thu nhỏ.")
        bottom = ttk.Frame(self, padding=(14, 4))
        bottom.pack(fill="x")
        self.cancel_btn = ttk.Button(bottom, text="Hủy", command=self.cancel_task, state="disabled")
        self.cancel_btn.pack(side="right", padx=(6, 0))
        self.progress = ttk.Progressbar(bottom, mode="determinate", length=180, maximum=100)
        self.progress.pack(side="right")
        ttk.Label(bottom, textvariable=self.status, wraplength=1040).pack(side="left", fill="x", expand=True)

        self.protocol("WM_DELETE_WINDOW", self.close)
        self._on_engine_changed()
        self._toggle_research_mode()
        self._refresh_override_badge()
        self._refresh_feedback_badge()

    def _reg_ctrl(self, widget, normal_state="normal", group=None):
        self.controls.append((widget, normal_state))
        if group == "catvton":
            self.catvton_controls.append((widget, normal_state))
        elif group == "classic":
            self.classic_controls.append((widget, normal_state))
        return widget

    def _toggle_sync_zoom(self):
        en = bool(self.sync_zoom_var.get())
        for sc in (self.tryon_sync, self.compare_sync, self.person_sync, self.product_sync):
            sc.enabled = en

    def _refresh_feedback_badge(self):
        c = get_feedback_counts()
        self.feedback_badge.set(f"Dataset tích lũy: Pose {c['pose']} | SP {c['product_seg']} | Người {c['person_seg']}")

    def _refresh_override_badge(self):
        tags = []
        if self.manual_pose_override is not None:
            tags.append("Khung xương")
        if self.manual_person_mask is not None or self.mask_path is not None:
            tags.append("Mask người")
        if self.manual_product_mask is not None:
            tags.append("Mask SP")
        if self.manual_protect_mask is not None:
            tags.append("Vùng bảo vệ")
        if tags:
            self.override_var.set("✓ Đang dùng chỉnh tay: " + ", ".join(tags))
        else:
            self.override_var.set("Chỉnh tay: Chưa bật (dùng tự động AI/DIP)")

    def _clear_all_overrides(self):
        self.manual_pose_override = None
        self.manual_person_mask = None
        self.manual_product_mask = None
        self.manual_protect_mask = None
        self.mask_path = None
        self._refresh_override_badge()
        self.status.set("Đã xóa toàn bộ chỉnh sửa thủ công, quay lại phân tích tự động.")

    def _reset_defaults(self):
        self.engine_var.set("CatVTON AI (Tối ưu ~25s)")
        self.product_method_var.set("Hybrid (Stage 2C)")
        self.radius_var.set("Tự động (0)")
        self.wear_mode_var.set("Tự động")
        self.garment_type_var.set("Tự động")
        self.cat_frame_var.set("Full-Frame 768×1024 (Chuẩn)")
        self.cat_steps_var.set(20)
        self.cat_seed_var.set(42)
        self.warp_var.set("piecewise_affine")
        self.inpaint_var.set("skin_aware_hybrid")
        self.comp_var.set("edge_aware")
        self.color_var.set("adaptive_cielab")
        self.detail_var.set(True)
        self.width_var.set(1.0)
        self.length_var.set(1.0)
        self.allow_warn_pose_var.set(True)
        self._on_engine_changed()
        self.status.set("Đã khôi phục toàn bộ cấu hình về mặc định tối ưu của hệ thống.")

    def _on_engine_changed(self, event=None):
        eng_name, cat_q = TRYON_ENGINES[self.engine_var.get()]
        is_cat = (eng_name == "catvton")
        if is_cat:
            self.cat_steps_var.set(20 if cat_q == "fast" else 35)
        if not self.busy:
            for w, st in self.catvton_controls:
                w.configure(state=st if is_cat else "disabled")
            for w, st in self.classic_controls:
                w.configure(state="disabled" if is_cat else st)
        if is_cat:
            self.engine_hint_var.set("CatVTON đang bật: Khung hình, Bước DDIM, Seed, Màu, Logo, Rộng/Dài đều có hiệu lực. Inpaint/Composite chỉ dùng cho Classic DIP.")
        else:
            self.engine_hint_var.set("Classic DIP đang bật: Toàn bộ 4 Warp, 3 Inpaint, 7 Composite, 5 Màu sắc, Rộng/Dài đều có hiệu lực (~1.5s, chạy CPU được).")

    def _make_scrollable_sidebar(self, parent, width=355):
        outer = ttk.Frame(parent, width=width)
        outer.pack(side="left", fill="y", padx=(0, 8))
        outer.pack_propagate(False)
        canvas = tk.Canvas(outer, bg=BG, highlightthickness=0, width=width - 16)
        sb = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        inner = ttk.Frame(canvas)
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        win_id = canvas.create_window((0, 0), window=inner, anchor="nw", width=width - 18)
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(win_id, width=e.width))
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        return inner

    def _row_combo(self, parent, label, var, values, group=None, cmd=None, width=21):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=label, width=14).pack(side="left")
        cb = ttk.Combobox(row, textvariable=var, values=list(values), state="readonly", width=width)
        cb.pack(side="right", fill="x", expand=True)
        if cmd:
            cb.bind("<<ComboboxSelected>>", cmd)
        return self._reg_ctrl(cb, "readonly", group=group)

    def build_tryon_page(self):
        page = ttk.Frame(self.tabs, padding=8)
        self.tabs.add(page, text="1. Thử đồ ảo (Try-On)")

        # LEFT SCROLLABLE SIDEBAR (Organized, clear, 100% wired)
        sb = self._make_scrollable_sidebar(page, width=360)

        # Card 1: Input & Manual Correction
        f_in = ttk.LabelFrame(sb, text="① Đầu vào & Chỉnh sửa thủ công", padding=6)
        f_in.pack(fill="x", pady=(0, 6))
        r_pick = ttk.Frame(f_in)
        r_pick.pack(fill="x", pady=(0, 4))
        self._reg_ctrl(ttk.Button(r_pick, text="Chọn Người mẫu", command=lambda: self.choose("person"))).pack(side="left", fill="x", expand=True, padx=(0, 3))
        self._reg_ctrl(ttk.Button(r_pick, text="Chọn Sản phẩm", command=lambda: self.choose("product"))).pack(side="left", fill="x", expand=True, padx=(3, 0))

        r_ed1 = ttk.Frame(f_in)
        r_ed1.pack(fill="x", pady=(0, 3))
        self._reg_ctrl(ttk.Button(r_ed1, text="Sửa Khung xương", command=self.open_pose_editor)).pack(side="left", fill="x", expand=True, padx=(0, 3))
        self._reg_ctrl(ttk.Button(r_ed1, text="Sửa Mask Người", command=self.open_person_mask_editor)).pack(side="left", fill="x", expand=True, padx=(3, 0))

        r_ed2 = ttk.Frame(f_in)
        r_ed2.pack(fill="x", pady=(0, 3))
        self._reg_ctrl(ttk.Button(r_ed2, text="Sửa Mask Sản phẩm", command=self.open_product_mask_editor)).pack(side="left", fill="x", expand=True, padx=(0, 3))
        self._reg_ctrl(ttk.Button(r_ed2, text="Vẽ Vùng bảo vệ", command=self.open_protect_mask_editor)).pack(side="left", fill="x", expand=True, padx=(3, 0))

        r_ov = ttk.Frame(f_in)
        r_ov.pack(fill="x")
        self.override_var = tk.StringVar(value="")
        ttk.Label(r_ov, textvariable=self.override_var, foreground="#0e6245", font=("Segoe UI", 8, "bold"), wraplength=240).pack(side="left", fill="x", expand=True)
        self._reg_ctrl(ttk.Button(r_ov, text="Xóa tay", width=7, command=self._clear_all_overrides)).pack(side="right")

        # Card 2: Core Engine & Segmentation
        f_core = ttk.LabelFrame(sb, text="② Động cơ & Phân vùng đầu vào", padding=6)
        f_core.pack(fill="x", pady=(0, 6))
        self._row_combo(f_core, "Engine:", self.engine_var, TRYON_ENGINES.keys(), cmd=self._on_engine_changed)
        self._row_combo(f_core, "Phân vùng SP:", self.product_method_var, PRODUCT_METHODS.keys())
        self._row_combo(f_core, "Mask người:", self.radius_var, RADII.keys())
        self._row_combo(f_core, "Chế độ mặc:", self.wear_mode_var, WEAR_MODES.keys())
        self._row_combo(f_core, "Loại áo:", self.garment_type_var, GARMENT_TYPES.keys())
        self.engine_hint_var = tk.StringVar(value="")
        ttk.Label(f_core, textvariable=self.engine_hint_var, style="Sub.TLabel", wraplength=322).pack(anchor="w", pady=(3, 0))

        # Card 3: CatVTON Specific Parameters
        f_cat = ttk.LabelFrame(sb, text="③ Tham số riêng CatVTON AI", padding=6)
        f_cat.pack(fill="x", pady=(0, 6))
        self._row_combo(f_cat, "Khung hình:", self.cat_frame_var, CATVTON_FRAMING.keys(), group="catvton")
        r_cs = ttk.Frame(f_cat)
        r_cs.pack(fill="x", pady=2)
        ttk.Label(r_cs, text="Bước DDIM:", width=11).pack(side="left")
        sp_steps = ttk.Spinbox(r_cs, from_=10, to=50, increment=5, textvariable=self.cat_steps_var, width=6)
        sp_steps.pack(side="left", padx=(2, 10))
        self._reg_ctrl(sp_steps, "normal", group="catvton")
        ttk.Label(r_cs, text="Seed:").pack(side="left")
        sp_seed = ttk.Spinbox(r_cs, from_=0, to=999999, increment=1, textvariable=self.cat_seed_var, width=7)
        sp_seed.pack(side="right")
        self._reg_ctrl(sp_seed, "normal", group="catvton")

        # Card 4: Classic DIP Parameters
        f_dip = ttk.LabelFrame(sb, text="④ Tham số Classic DIP (Baseline)", padding=6)
        f_dip.pack(fill="x", pady=(0, 6))
        self._row_combo(f_dip, "Warp (Cả 2):", self.warp_var, WARP_METHODS)
        self._row_combo(f_dip, "Inpaint (DIP):", self.inpaint_var, INPAINT_METHODS, group="classic")
        self._row_combo(f_dip, "Composite (DIP):", self.comp_var, COMPOSITE_METHODS, group="classic")

        # Card 5: Post-processing & Fit (Both Engines)
        f_post = ttk.LabelFrame(sb, text="⑤ Hậu xử lý Màu, Logo & Phom dáng", padding=6)
        f_post.pack(fill="x", pady=(0, 6))
        self._row_combo(f_post, "Bảo toàn màu:", self.color_var, COLOR_PRESERVE_METHODS)
        cb_det = ttk.Checkbutton(f_post, text="Bảo toàn Logo / Chữ 3D (Detail Preserve)", variable=self.detail_var)
        cb_det.pack(anchor="w", pady=2)
        self._reg_ctrl(cb_det, "normal")

        r_fit = ttk.Frame(f_post)
        r_fit.pack(fill="x", pady=2)
        ttk.Label(r_fit, text="Rộng (Width):").pack(side="left")
        sp_w = ttk.Spinbox(r_fit, from_=0.85, to=1.25, increment=0.05, textvariable=self.width_var, width=6)
        sp_w.pack(side="left", padx=(3, 10))
        self._reg_ctrl(sp_w, "normal")
        ttk.Label(r_fit, text="Dài (Length):").pack(side="left")
        sp_l = ttk.Spinbox(r_fit, from_=0.85, to=1.25, increment=0.05, textvariable=self.length_var, width=6)
        sp_l.pack(side="right")
        self._reg_ctrl(sp_l, "normal")

        cb_warn = ttk.Checkbutton(f_post, text="Cho phép chạy khi có cảnh báo tư thế nhẹ", variable=self.allow_warn_pose_var)
        cb_warn.pack(anchor="w", pady=(2, 0))
        self._reg_ctrl(cb_warn, "normal")

        # Card 6: Run & Compare Actions
        f_act = ttk.LabelFrame(sb, text="⑥ Thực thi & So sánh", padding=6)
        f_act.pack(fill="x", pady=(0, 6))
        self._reg_ctrl(ttk.Button(f_act, text="▶ CHẠY THỬ ĐỒ NGAY", command=self.run_tryon, style="Accent.TButton")).pack(fill="x", pady=(0, 4))
        r_a1 = ttk.Frame(f_act)
        r_a1.pack(fill="x", pady=(0, 3))
        self._reg_ctrl(ttk.Button(r_a1, text="📌 Ghim làm Bản A", command=self.pin_current_as_a)).pack(side="left", fill="x", expand=True, padx=(0, 3))
        self._reg_ctrl(ttk.Button(r_a1, text="💾 Lưu kết quả", command=lambda: self.save("tryon"))).pack(side="left", fill="x", expand=True, padx=(3, 0))
        self._reg_ctrl(ttk.Button(f_act, text="Khôi phục cấu hình mặc định", command=self._reset_defaults)).pack(fill="x")

        # RIGHT VISUALIZATION AREA
        right = ttk.Frame(page)
        right.pack(side="left", fill="both", expand=True)

        self.info["tryon"] = tk.StringVar(value="Chưa chạy thử đồ. Chọn ảnh người mẫu và ảnh sản phẩm ở cột bên trái.")
        ttk.Label(right, textvariable=self.info["tryon"], wraplength=1020, font=("Segoe UI", 9, "bold"), foreground="#0f473a").pack(anchor="w", pady=(0, 2))

        self.applied_cfg_var = tk.StringVar(value="Cấu hình thực thi: —")
        ttk.Label(right, textvariable=self.applied_cfg_var, wraplength=1020, style="Sub.TLabel").pack(anchor="w", pady=(0, 4))

        grid = ttk.Frame(right)
        grid.pack(fill="both", expand=True)
        self.tryon_grid = grid
        self.panels["tryon"] = {}
        user_specs = [
            ("person", "Ảnh người mẫu (Trước)"),
            ("product", "Sản phẩm đã chọn"),
            ("result", "Kết quả thử đồ (Sau)"),
        ]
        research_specs = [
            ("product_semantics", "Ngữ nghĩa & Mốc áo"),
            ("person_analysis", "Pose & Body Anchors"),
            ("inpaint_mask", "Mask tái tạo / Bảo vệ"),
        ]
        for i, (name, label) in enumerate(user_specs):
            p = ZoomableImagePanel(grid, label, sync_group=self.tryon_sync)
            p.grid(row=0, column=i, sticky="nsew", padx=3, pady=3)
            grid.columnconfigure(i, weight=1, uniform="tcol")
            self.panels["tryon"][name] = p
        grid.rowconfigure(0, weight=2)

        self.research_panels = []
        for i, (name, label) in enumerate(research_specs):
            p = ZoomableImagePanel(grid, label, sync_group=self.tryon_sync)
            self.panels["tryon"][name] = p
            self.research_panels.append((i, p))

        self.fit_var = tk.StringVar(value="")
        ttk.Label(right, textvariable=self.fit_var, wraplength=1020, foreground="#12483b", font=("Segoe UI", 9)).pack(anchor="w", pady=(4, 0))

    def build_compare_page(self):
        page = ttk.Frame(self.tabs, padding=8)
        self.tabs.add(page, text="2. So sánh A / B (Sync Zoom)")

        bar = ttk.Frame(page)
        bar.pack(fill="x", pady=(0, 6))
        ttk.Label(bar, text="So sánh song song 2 cấu hình (cuộn chuột hoặc kéo ở 1 khung → cả 4 ảnh phóng to đồng bộ cùng tọa độ!):", style="Sub.TLabel").pack(side="left")
        ttk.Button(bar, text="Xuất ảnh ghép A vs B", command=self.export_ab_image).pack(side="right", padx=(4, 0))
        ttk.Button(bar, text="Đảo A ↔ B", command=self.swap_ab).pack(side="right", padx=(4, 0))
        ttk.Button(bar, text="Zoom 4×", command=lambda: self.compare_sync.set_all(4.0, 0.5, 0.42)).pack(side="right", padx=(4, 0))
        ttk.Button(bar, text="Zoom 2.5×", command=lambda: self.compare_sync.set_all(2.5, 0.5, 0.42)).pack(side="right", padx=(4, 0))
        ttk.Button(bar, text="Vừa khung (Fit)", command=lambda: self.compare_sync.set_all(1.0, 0.5, 0.5)).pack(side="right", padx=(4, 0))

        grid = ttk.Frame(page)
        grid.pack(fill="both", expand=True)
        self.panels["compare"] = {}
        specs = [
            ("person", "Ảnh người mẫu gốc"),
            ("product", "Ảnh sản phẩm gốc"),
            ("result_a", "Bản A (Đã ghim Baseline)"),
            ("result_b", "Bản B (Lần chạy mới nhất)"),
        ]
        for i, (name, label) in enumerate(specs):
            p = ZoomableImagePanel(grid, label, sync_group=self.compare_sync)
            p.grid(row=0, column=i, sticky="nsew", padx=3, pady=3)
            grid.columnconfigure(i, weight=1, uniform="ccol")
            self.panels["compare"][name] = p
        grid.rowconfigure(0, weight=1)

        # Structured comparison table
        tbl_frame = ttk.LabelFrame(page, text="Đối chiếu cấu hình & chỉ số định lượng (Bản A vs Bản B)", padding=6)
        tbl_frame.pack(fill="x", pady=(6, 0))
        self.compare_text = tk.Text(tbl_frame, height=7, wrap="none", bg="#ffffff", fg="#1e362e", font=("Consolas", 9), relief="flat")
        self.compare_text.pack(fill="x")
        self.compare_text.insert("1.0", "Chưa có dữ liệu so sánh. Hãy chạy cấu hình 1 → bấm '📌 Ghim làm Bản A' → đổi tham số → chạy cấu hình 2 để so sánh trực quan tại đây.")
        self.compare_text.configure(state="disabled")

    def build_inspect_page(self, key, title, specs, sync_group):
        page = ttk.Frame(self.tabs, padding=8)
        self.tabs.add(page, text=("3. " if key == "person" else "4. ") + title)

        bar = ttk.Frame(page)
        bar.pack(fill="x", pady=(0, 6))
        self._reg_ctrl(ttk.Button(bar, text="Chọn ảnh", command=lambda: self.choose(key))).pack(side="left", padx=(0, 5))

        if key == "person":
            self._reg_ctrl(ttk.Button(bar, text="Mask đã lưu", command=self.choose_mask)).pack(side="left", padx=(0, 5))
            self._reg_ctrl(ttk.Button(bar, text="Dùng YOLO", command=self.clear_mask)).pack(side="left", padx=(0, 5))
            cb_r = ttk.Combobox(bar, textvariable=self.radius_var, values=list(RADII), state="readonly", width=18)
            cb_r.pack(side="left", padx=(0, 6))
            cb_r.bind("<<ComboboxSelected>>", self.radius_changed)
            self._reg_ctrl(cb_r, "readonly")
            self._reg_ctrl(ttk.Button(bar, text="Sửa Khung xương & Lưu Dataset", command=self.open_pose_editor)).pack(side="left", padx=(0, 5))
            self._reg_ctrl(ttk.Button(bar, text="Sửa Mask & Lưu Dataset", command=self.open_person_mask_editor)).pack(side="left", padx=(0, 5))
        else:
            cb_m = ttk.Combobox(bar, textvariable=self.product_method_var, values=list(PRODUCT_METHODS), state="readonly", width=23)
            cb_m.pack(side="left", padx=(0, 6))
            cb_m.bind("<<ComboboxSelected>>", lambda e: self.invalidate("product"))
            self._reg_ctrl(cb_m, "readonly")
            self._reg_ctrl(ttk.Button(bar, text="Weights áo", command=self.choose_product_weights)).pack(side="left", padx=(0, 5))
            self._reg_ctrl(ttk.Button(bar, text="GT / bỏ GT", command=self.choose_product_gt)).pack(side="left", padx=(0, 5))
            self._reg_ctrl(ttk.Button(bar, text="Sửa Mask & Lưu Dataset", command=self.open_product_mask_editor)).pack(side="left", padx=(0, 5))

        self._reg_ctrl(ttk.Button(bar, text="Phân tích", command=lambda: self.run_inspect(key), style="Accent.TButton")).pack(side="left", padx=(0, 5))
        self._reg_ctrl(ttk.Button(bar, text="Lưu kết quả", command=lambda: self.save(key))).pack(side="left")

        self.info[key] = tk.StringVar(value="Chưa chọn ảnh.")
        ttk.Label(page, textvariable=self.info[key], wraplength=1320).pack(anchor="w", pady=(0, 4))

        grid = ttk.Frame(page)
        grid.pack(fill="both", expand=True)
        self.panels[key] = {}
        for i, (name, label) in enumerate(specs):
            p = ZoomableImagePanel(grid, label, sync_group=sync_group)
            p.grid(row=i // 3, column=i % 3, sticky="nsew", padx=3, pady=3)
            grid.rowconfigure(i // 3, weight=1, uniform="row")
            grid.columnconfigure(i % 3, weight=1, uniform="col")
            self.panels[key][name] = p

    def _toggle_research_mode(self):
        on = self.research_mode.get()
        if on:
            self.tryon_grid.rowconfigure(1, weight=1)
            for i, p in self.research_panels:
                p.grid(row=1, column=i, sticky="nsew", padx=3, pady=3)
        else:
            self.tryon_grid.rowconfigure(1, weight=0)
            for _, p in self.research_panels:
                p.grid_forget()

    def invalidate(self, key, keep_original=True):
        self.results.pop(key, None)
        for name, p in self.panels[key].items():
            if not (keep_original and name == key):
                p.show()

    def choose(self, key):
        if self.busy:
            return
        path = filedialog.askopenfilename(filetypes=FILE_TYPES)
        if not path:
            return
        try:
            arr, _ = read_image(path, "RGB" if key == "person" else "RGBA")
        except Exception as e:
            messagebox.showerror("Không mở được ảnh", str(e), parent=self)
            return
        self.paths[key] = Path(path)
        if key == "person":
            self.mask_path = None
            self.manual_pose_override = None
            self.manual_person_mask = None
            self.manual_protect_mask = None
        else:
            self.product_gt = None
            self.manual_product_mask = None
        self._refresh_override_badge()
        self.invalidate(key, False)
        self.panels[key][key].show(arr, reset_zoom=True)
        self.panels["tryon"][key].show(arr, reset_zoom=True)
        self.panels["compare"][key].show(arr, reset_zoom=True)
        self.info[key].set(Path(path).name + (" | Chế độ YOLO" if key == "person" else ""))
        p_name = self.paths["person"].name if self.paths["person"] else "Chưa chọn"
        g_name = self.paths["product"].name if self.paths["product"] else "Chưa chọn"
        self.info["tryon"].set(f"Người mẫu: {p_name}  |  Sản phẩm: {g_name}")
        self.status.set("Đã nạp ảnh. Nhấn CHẠY THỬ ĐỒ NGAY hoặc mở các nút chỉnh sửa thủ công.")

    def choose_product_weights(self):
        p = filedialog.askopenfilename(filetypes=[("PyTorch weights", "*.pt")], parent=self)
        if p:
            self.product_weights = Path(p)
            self.invalidate("product")
            self.status.set(f"Đã chọn checkpoint sản phẩm riêng: {self.product_weights.name}")

    def choose_product_gt(self):
        if self.product_gt is not None:
            self.product_gt = None
            self.invalidate("product")
            self.status.set("Đã bỏ mask GT tham chiếu.")
            return
        if not self.paths["product"]:
            return
        p = filedialog.askopenfilename(filetypes=[("Mask PNG", "*.png")], parent=self)
        if p:
            self.product_gt = Path(p)
            self.invalidate("product")
            self.status.set(f"Đã chọn mask tham chiếu: {self.product_gt.name}")

    def radius_changed(self, event=None):
        self.invalidate("person")
        self.status.set("Radius đã thay đổi. Nhấn Phân tích hoặc Chạy thử đồ để áp dụng.")

    def choose_mask(self):
        if self.busy or not self.paths["person"]:
            return
        path = filedialog.askopenfilename(filetypes=FILE_TYPES, title="Chọn mask cùng ảnh người")
        if path:
            self.mask_path = Path(path)
            self.manual_person_mask = None
            self._refresh_override_badge()
            self.invalidate("person")
            self.info["person"].set(self.paths["person"].name + " | Mask file: " + self.mask_path.name)

    def clear_mask(self):
        if self.busy:
            return
        self.mask_path = None
        self.manual_person_mask = None
        self._refresh_override_badge()
        self.invalidate("person")
        self.info["person"].set((self.paths["person"].name if self.paths["person"] else "Chưa chọn ảnh") + " | Chế độ YOLO")

    # ---- Human-in-the-Loop Interactive Editors ----
    def open_pose_editor(self):
        if self.busy:
            return
        if not self.paths["person"]:
            messagebox.showinfo("Chưa có ảnh người mẫu", "Hãy chọn ảnh người mẫu trước khi sửa khung xương.", parent=self)
            return
        rgb, _ = read_image(self.paths["person"], "RGB")
        if self.manual_pose_override is not None:
            init_pose = self.manual_pose_override
        else:
            self.status.set("Đang trích xuất khung xương khởi tạo bằng YOLO26n-pose...")
            self.update_idletasks()
            bgr = np.ascontiguousarray(rgb[:, :, ::-1])
            init_pose = pose_model.predict(bgr)

        def on_apply(new_pose):
            self.manual_pose_override = new_pose
            self._refresh_override_badge()
            self.status.set("Đã áp dụng khung xương chỉnh tay! Nhấn CHẠY THỬ ĐỒ NGAY để chạy với khung xương mới.")

        def on_save(new_pose):
            info = save_pose_feedback(self.paths["person"], new_pose)
            self._refresh_feedback_badge()
            return info

        PoseEditorDialog(self, rgb, init_pose, on_apply=on_apply, on_save_dataset=on_save)

    def open_person_mask_editor(self):
        if self.busy:
            return
        if not self.paths["person"]:
            messagebox.showinfo("Chưa có ảnh người mẫu", "Hãy chọn ảnh người mẫu trước khi sửa mask.", parent=self)
            return
        rgb, _ = read_image(self.paths["person"], "RGB")
        if self.manual_person_mask is not None and self.manual_person_mask.shape == rgb.shape[:2]:
            init_mask = self.manual_person_mask
        elif "person" in self.results:
            init_mask = self.results["person"].images["refined"] > 0
        else:
            self.status.set("Đang lấy mask áo khởi tạo từ Male YOLO26s-seg...")
            self.update_idletasks()
            res = analyze_person(self.paths["person"], RADII[self.radius_var.get()], self.mask_path)
            self.results["person"] = res
            init_mask = res.images["refined"] > 0

        def on_apply(new_mask):
            self.manual_person_mask = new_mask
            self.mask_path = None
            self._refresh_override_badge()
            self.status.set("Đã áp dụng Mask áo người mẫu chỉnh tay! Nhấn CHẠY THỬ ĐỒ NGAY để áp dụng.")

        def on_save(new_mask, notes):
            info = save_person_mask_feedback(self.paths["person"], new_mask, notes=notes)
            self._refresh_feedback_badge()
            return info

        MaskEditorDialog(
            self, "Sửa Mask Áo Người Mẫu & Lưu Dataset YOLO-Seg", rgb, init_mask,
            on_apply=on_apply, on_save_dataset=on_save, overlay_color=(34, 214, 122),
        )

    def open_product_mask_editor(self):
        if self.busy:
            return
        if not self.paths["product"]:
            messagebox.showinfo("Chưa có ảnh sản phẩm", "Hãy chọn ảnh sản phẩm trước khi sửa mask.", parent=self)
            return
        rgba, _ = read_image(self.paths["product"], "RGBA")
        rgb = np.ascontiguousarray(rgba[:, :, :3])
        if self.manual_product_mask is not None and self.manual_product_mask.shape == rgb.shape[:2]:
            init_mask = self.manual_product_mask
        elif "product" in self.results:
            init_mask = self.results["product"].images["mask"] > 0
        else:
            self.status.set("Đang chạy phân vùng sản phẩm khởi tạo...")
            self.update_idletasks()
            m_key = PRODUCT_METHODS[self.product_method_var.get()]
            res = analyze_product(self.paths["product"], m_key, self.product_weights, self.product_gt, refine_unet=(m_key in ("unet", "hybrid")))
            self.results["product"] = res
            init_mask = res.images["mask"] > 0

        def on_apply(new_mask):
            self.manual_product_mask = new_mask
            self._refresh_override_badge()
            self.status.set("Đã áp dụng Mask sản phẩm chỉnh tay! Nhấn CHẠY THỬ ĐỒ NGAY để áp dụng.")

        def on_save(new_mask, notes):
            g_cat = GARMENT_TYPES[self.garment_type_var.get()] or "unclassified"
            info = save_product_mask_feedback(self.paths["product"], new_mask, category=g_cat, notes=notes)
            self._refresh_feedback_badge()
            return info

        MaskEditorDialog(
            self, "Sửa Mask Sản Phẩm & Lưu Dataset Train Product U-Net", rgb, init_mask,
            on_apply=on_apply, on_save_dataset=on_save, overlay_color=(45, 195, 250),
        )

    def open_protect_mask_editor(self):
        if self.busy:
            return
        if not self.paths["person"]:
            messagebox.showinfo("Chưa có ảnh người mẫu", "Hãy chọn ảnh người mẫu trước khi vẽ vùng bảo vệ.", parent=self)
            return
        rgb, _ = read_image(self.paths["person"], "RGB")
        init_mask = self.manual_protect_mask if (self.manual_protect_mask is not None and self.manual_protect_mask.shape == rgb.shape[:2]) else np.zeros(rgb.shape[:2], dtype=bool)

        def on_apply(new_mask):
            self.manual_protect_mask = new_mask if new_mask.any() else None
            self._refresh_override_badge()
            self.status.set("Đã cập nhật vùng bảo vệ thủ công (khóa cứng 100% pixel gốc ở vùng đã tô).")

        MaskEditorDialog(
            self, "Vẽ Vùng Bảo Vệ Thủ Công (Tóc, Đồng hồ, Dây chuyền, Tay...)", rgb, init_mask,
            on_apply=on_apply, on_save_dataset=None, overlay_color=(245, 175, 45),
        )

    # ---- Side-by-Side Comparison A / B ----
    def pin_current_as_a(self):
        if "tryon" not in self.results:
            messagebox.showinfo("Chưa có kết quả", "Hãy chạy thử đồ ít nhất 1 lần trước khi ghim làm Bản A.", parent=self)
            return
        self.pinned_a = self.results["tryon"]
        self.panels["compare"]["result_a"].show(self.pinned_a.images["result"], reset_zoom=False)
        self._update_compare_table()
        self.status.set("Đã ghim kết quả hiện tại làm Bản A. Hãy đổi cấu hình ở cột trái rồi bấm CHẠY THỬ ĐỒ NGAY để so sánh Bản B!")

    def swap_ab(self):
        if self.pinned_a is None or "tryon" not in self.results:
            return
        cur = self.results["tryon"]
        self.results["tryon"] = self.pinned_a
        self.pinned_a = cur
        self.panels["compare"]["result_a"].show(self.pinned_a.images["result"], reset_zoom=False)
        self.panels["compare"]["result_b"].show(self.results["tryon"].images["result"], reset_zoom=False)
        self._update_compare_table()

    def export_ab_image(self):
        if self.pinned_a is None or "tryon" not in self.results:
            messagebox.showinfo("Chưa đủ 2 bản", "Cần có cả Bản A (đã ghim) và Bản B (mới nhất) để xuất ảnh so sánh.", parent=self)
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")], parent=self)
        if not path:
            return
        b_res = self.results["tryon"]
        imgs = [b_res.images["person"], self.pinned_a.images["result"], b_res.images["result"]]
        th = imgs[0].shape[0]
        resized = []
        for arr in imgs:
            h, w = arr.shape[:2]
            nw = max(1, int(round(w * th / h)))
            resized.append(np.asarray(Image.fromarray(arr).resize((nw, th), Image.Resampling.LANCZOS)))
        combo = np.concatenate(resized, axis=1)
        Image.fromarray(combo).save(path)
        self.status.set(f"Đã xuất ảnh so sánh [Người mẫu | Bản A | Bản B]: {path}")

    def _update_compare_table(self):
        a = self.pinned_a
        b = self.results.get("tryon")

        def fmt(res):
            if res is None:
                return ("—", "—", "—", "—", "—", "—", "—", "—", "—")
            ac = res.meta.get("applied_config", {})
            eng = f"{ac.get('tryon_engine', '?')} ({ac.get('catvton_quality', '')}, {'Full' if ac.get('catvton_full_frame', True) else 'ROI'}, {ac.get('catvton_steps', '')}st)" if ac.get("tryon_engine") == "catvton" else f"classic_dip ({ac.get('warp_method')}/{ac.get('inpaint_method')}/{ac.get('composite_method')})"
            seg = f"SP:{ac.get('product_method')} | R={ac.get('person_radius')}"
            mode = f"{ac.get('wear_mode_effective')} / {ac.get('garment_type_effective')}"
            col = f"{ac.get('color_preserve_method')} | Logo:{'ON' if ac.get('preserve_logo_detail') else 'OFF'}"
            fit_sc = f"W={ac.get('width_scale', 1.0):.2f} L={ac.get('length_scale', 1.0):.2f}"
            ov = [k for k, v in ac.get("overrides", {}).items() if v]
            ov_s = ",".join(ov) if ov else "Auto"
            cm = res.meta.get("composite_meta", {})
            de = cm.get("garment_delta_e_ab", cm.get("color_preservation", {}).get("delta_e_after", "—"))
            prot = cm.get("protected_max_abs_diff", "—")
            perf = f"{res.timing_s.get('total', 0):.2f}s | {res.meta.get('vram_mb', 0):.0f}MB VRAM"
            vf = f"{res.visual_fit.get('visual_fit_score', 0)}/100 ({res.visual_fit.get('verdict', '')})"
            return (eng, seg, mode, col, fit_sc, ov_s, f"ΔE={de} | ProtDiff={prot}", perf, vf)

        fa, fb = fmt(a), fmt(b)
        lines = [
            f"{'Tiêu chí':<18} | {'Bản A (Đã ghim)':<54} | {'Bản B (Mới nhất)':<54}",
            "-" * 132,
            f"{'Engine & Tham số':<18} | {fa[0]:<54} | {fb[0]:<54}",
            f"{'Phân vùng':<18} | {fa[1]:<54} | {fb[1]:<54}",
            f"{'Chế độ / Loại áo':<18} | {fa[2]:<54} | {fb[2]:<54}",
            f"{'Màu & Logo':<18} | {fa[3]:<54} | {fb[3]:<54}",
            f"{'Phom & Chỉnh tay':<18} | {(fa[4] + ' | ' + fa[5]):<54} | {(fb[4] + ' | ' + fb[5]):<54}",
            f"{'Độ trung thực':<18} | {fa[6]:<54} | {fb[6]:<54}",
            f"{'Hiệu năng / Fit':<18} | {(fa[7] + ' | ' + fa[8]):<54} | {(fb[7] + ' | ' + fb[8]):<54}",
        ]
        self.compare_text.configure(state="normal")
        self.compare_text.delete("1.0", "end")
        self.compare_text.insert("1.0", "\n".join(lines))
        self.compare_text.configure(state="disabled")

    # ---- Execution & Polling ----
    def locked(self, value):
        self.busy = value
        if value:
            for widget, _ in self.controls:
                widget.configure(state="disabled")
        else:
            for widget, state in self.controls:
                widget.configure(state=state)
            self._on_engine_changed()
        self.cancel_btn.configure(state="normal" if value else "disabled")
        if not value:
            self.progress["value"] = 0

    def cancel_task(self):
        if self.busy:
            self.controller.request_cancel()
            self.status.set("Đang yêu cầu hủy tác vụ...")

    def _load_person_mask_override(self, person_path: Path):
        if self.manual_person_mask is not None:
            return self.manual_person_mask
        if self.mask_path is not None and self.mask_path.is_file():
            m_arr, _ = read_image(self.mask_path, "L")
            return m_arr > 127
        return None

    def run_tryon(self):
        if self.busy:
            return
        if not self.paths["person"] or not self.paths["product"]:
            self.status.set("Cần chọn đủ cả ảnh người mẫu và ảnh sản phẩm.")
            return
        eng_name, cat_q = TRYON_ENGINES[self.engine_var.get()]
        cfg = TryOnConfig(
            tryon_engine=eng_name,
            catvton_quality=cat_q,
            catvton_full_frame=bool(CATVTON_FRAMING[self.cat_frame_var.get()]),
            catvton_steps=int(self.cat_steps_var.get()),
            catvton_seed=int(self.cat_seed_var.get()),
            color_preserve_method=self.color_var.get(),
            preserve_logo_detail=bool(self.detail_var.get()),
            product_method=PRODUCT_METHODS[self.product_method_var.get()],
            product_weights=self.product_weights,
            wear_mode=WEAR_MODES[self.wear_mode_var.get()],
            garment_type=GARMENT_TYPES[self.garment_type_var.get()],
            warp_method=self.warp_var.get(),
            inpaint_method=self.inpaint_var.get(),
            composite_method=self.comp_var.get(),
            width_scale=float(self.width_var.get()),
            length_scale=float(self.length_var.get()),
            person_radius=RADII[self.radius_var.get()],
            allow_warning_pose=bool(self.allow_warn_pose_var.get()),
        )
        p_path, g_path = self.paths["person"], self.paths["product"]
        p_mask_ov = self._load_person_mask_override(p_path)
        pose_ov = self.manual_pose_override
        prod_mask_ov = self.manual_product_mask
        prot_ov = self.manual_protect_mask

        self.locked(True)
        self.progress["value"] = 2
        self.status.set(f"Đang chạy {eng_name.upper()} (Màu: {cfg.color_preserve_method}, SP: {cfg.product_method})...")

        def on_prog(pct, msg):
            self.jobs.put(("progress", (pct, msg), None))

        def work():
            try:
                res = self.controller.run(
                    p_path,
                    g_path,
                    config=cfg,
                    progress_cb=on_prog,
                    user_protect_mask=prot_ov,
                    person_mask_override=p_mask_ov,
                    pose_override=pose_ov,
                    product_mask_override=prod_mask_ov,
                )
                self.jobs.put(("tryon", res, None))
            except Exception as e:
                self.jobs.put(("tryon", None, f"{type(e).__name__}: {e}"))

        threading.Thread(target=work, daemon=True).start()
        self.after(80, self.poll)

    def run_inspect(self, key):
        if self.busy:
            return
        path = self.paths[key]
        if not path:
            self.status.set("Hãy chọn ảnh trước.")
            return
        radius = RADII[self.radius_var.get()]
        mask = self.mask_path
        method = PRODUCT_METHODS[self.product_method_var.get()]
        weights, gt = self.product_weights, self.product_gt
        self.invalidate(key)
        self.locked(True)
        self.progress["value"] = 25
        self.status.set("Đang phân tích...")

        def work():
            try:
                result = analyze_person(path, radius, mask) if key == "person" else analyze_product(
                    path, method, weights, gt, refine_unet=(method in ("unet", "hybrid"))
                )
                self.jobs.put((key, result, None))
            except Exception as e:
                self.jobs.put((key, None, f"{type(e).__name__}: {e}"))

        threading.Thread(target=work, daemon=True).start()
        self.after(80, self.poll)

    def poll(self):
        while True:
            try:
                key, result, error = self.jobs.get_nowait()
            except queue.Empty:
                if self.busy:
                    self.after(80, self.poll)
                return
            if key == "progress":
                pct, msg = result
                self.progress["value"] = pct
                self.status.set(msg)
                continue
            self.locked(False)
            if error:
                self.status.set(error)
                messagebox.showerror("Xử lý ảnh", error, parent=self)
                return
            self.results[key] = result
            if key == "tryon":
                for name, p in self.panels["tryon"].items():
                    if name in result.images:
                        p.show(result.images[name], reset_zoom=False)
                self.panels["compare"]["person"].show(result.images["person"], reset_zoom=False)
                self.panels["compare"]["product"].show(result.images["product"], reset_zoom=False)
                self.panels["compare"]["result_b"].show(result.images["result"], reset_zoom=False)
                self._update_compare_table()

                ac = result.meta.get("applied_config", {})
                fit = result.visual_fit
                t_tot = result.timing_s["total"]
                warn_txt = (" | Cảnh báo: " + "; ".join(result.meta["warnings"][:2])) if result.meta["warnings"] else ""
                self.info["tryon"].set(
                    f"Engine: {ac.get('tryon_engine', '').upper()} | Chế độ: {ac.get('wear_mode_effective', '').upper()} "
                    f"| Loại áo: {ac.get('garment_type_effective')} | Thời gian: {t_tot:.2f}s | RAM: {result.meta['ram_mb']} MB | VRAM: {result.meta['vram_mb']} MB{warn_txt}"
                )
                ov_active = [k for k, v in ac.get("overrides", {}).items() if v]
                if ac.get("tryon_engine") == "catvton":
                    eng_detail = f"CatVTON({'Full' if ac.get('catvton_full_frame') else 'ROI'}, {ac.get('catvton_steps')} bước, seed={ac.get('catvton_seed')})"
                else:
                    eng_detail = f"ClassicDIP(warp={ac.get('warp_method')}, inpaint={ac.get('inpaint_method')}, comp={ac.get('composite_method')})"
                self.applied_cfg_var.set(
                    f"Cấu hình THỰC TẾ đã chạy: {eng_detail} | SP={ac.get('product_method')} | Radius={ac.get('person_radius')} "
                    f"| Màu={ac.get('color_preserve_method')} | Logo={'ON' if ac.get('preserve_logo_detail') else 'OFF'} "
                    f"| W={ac.get('width_scale'):.2f}, L={ac.get('length_scale'):.2f} | Chỉnh tay: {','.join(ov_active) if ov_active else 'Không'}"
                )
                self.fit_var.set(
                    f"Đánh giá phù hợp trực quan: {fit['visual_fit_score']}/100 ({fit['verdict']}). "
                    f"(Không khẳng định size vật lý từ ảnh đơn 2D — bấm '📌 Ghim làm Bản A' rồi đổi cấu hình để so sánh trực quan ở Tab 2.)"
                )
                self.status.set("Hoàn tất thử đồ. Cuộn chuột lên ảnh để phóng to, hoặc ghim Bản A để so sánh 2 cấu hình.")
                return

            for name, p in self.panels[key].items():
                p.show(result.images[name], reset_zoom=False)
            m = result.meta
            if key == "person":
                conf = "—" if m["confidence"] is None else f"{m['confidence']:.3f}"
                line = f"{m['source']} | {m['device']} | Confidence: {conf} | {m['refinement_backend']} | Radius: {m['radius_used']} | {m['seconds']:.2f}s"
            else:
                line = f"{m['method']} | Diện tích mask: {100 * m['area_fraction']:.1f}% | {m['seconds']:.2f}s."
                if m.get("quality_score") is not None:
                    line += f" | Q={m['quality_score']:.2f}"
                if m.get("reference_metrics"):
                    q = m["reference_metrics"]
                    line += f" | IoU {q['iou']:.1%} | Dice {q['dice']:.1%} | BF1 {q['boundary_f1']:.1%}"
                if m.get("warnings"):
                    line += " | " + "; ".join(m["warnings"])
            self.info[key].set(Path(m["input"]).name + " | " + line)
            self.status.set("Hoàn tất phân tích. Có thể cuộn chuột để phóng to kiểm tra biên hoặc mở trình sửa Mask/Khung xương.")
            return

    def save(self, key):
        if self.busy:
            return
        if key not in self.results:
            self.status.set("Chưa có kết quả mới để lưu.")
            return
        directory = filedialog.askdirectory(parent=self)
        if directory:
            try:
                if key == "tryon":
                    saved = TryOnController.save(self.results[key], directory, "tryon")
                else:
                    saved = save_result(self.results[key], directory, key)
                self.status.set("Đã lưu: " + str(saved))
            except Exception as e:
                messagebox.showerror("Lỗi lưu", str(e), parent=self)

    def close(self):
        if self.busy:
            if not messagebox.askyesno("Thoát", "Đang xử lý. Bạn muốn dừng và thoát?", parent=self):
                return
            self.controller.request_cancel()
        self.destroy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tryon", action="store_true", help="Chạy thử đồ trọn quy trình (CLI)")
    p.add_argument("--person", type=Path)
    p.add_argument("--mask", type=Path)
    p.add_argument("--product", type=Path)
    p.add_argument("--radius", type=int, default=0, choices=range(4))
    p.add_argument("--out", type=Path)
    p.add_argument("--product-method", choices=list(PRODUCT_METHODS.values()), default="hybrid")
    p.add_argument("--product-weights", type=Path)
    p.add_argument("--product-gt", type=Path)
    p.add_argument("--wear-mode", choices=["auto", "replace", "layer"], default="auto")
    p.add_argument("--engine", choices=["auto", "catvton", "classic_dip"], default="auto")
    p.add_argument("--quality", choices=["fast", "high"], default="fast")
    p.add_argument("--warp", choices=list(WARP_METHODS), default="piecewise_affine")
    p.add_argument("--inpaint", choices=list(INPAINT_METHODS), default="skin_aware_hybrid")
    p.add_argument("--composite", choices=list(COMPOSITE_METHODS), default="edge_aware")
    p.add_argument("--color-preserve", choices=list(COLOR_PRESERVE_METHODS), default="adaptive_cielab")
    p.add_argument("--no-detail-preserve", action="store_true")
    p.add_argument("--catvton-roi-crop", action="store_true", help="Dùng lại chế độ ROI crop Baseline")
    a = p.parse_args()
    if a.mask and not a.person:
        p.error("--mask cần --person")
    if a.tryon:
        if not a.person or not a.product:
            p.error("--tryon cần cả --person và --product")
        ctrl = TryOnController()
        cfg = TryOnConfig(
            tryon_engine=a.engine,
            catvton_quality=a.quality,
            catvton_full_frame=not a.catvton_roi_crop,
            color_preserve_method=a.color_preserve,
            preserve_logo_detail=not a.no_detail_preserve,
            product_method=a.product_method,
            product_weights=a.product_weights,
            wear_mode=a.wear_mode,
            warp_method=a.warp,
            inpaint_method=a.inpaint,
            composite_method=a.composite,
            person_radius=a.radius,
        )
        res = ctrl.run(a.person, a.product, config=cfg)
        print(json.dumps({"meta": res.meta, "visual_fit": res.visual_fit, "validation": res.validation}, ensure_ascii=False, indent=2))
        if a.out:
            print(TryOnController.save(res, a.out, "tryon"))
    elif a.person or a.product:
        for name, path in (("person", a.person), ("product", a.product)):
            if path:
                res = analyze_person(path, a.radius, a.mask) if name == "person" else analyze_product(
                    path, a.product_method, a.product_weights, a.product_gt, refine_unet=(a.product_method in ("unet", "hybrid"))
                )
                print(json.dumps(res.meta, ensure_ascii=False, indent=2))
                if a.out:
                    print(save_result(res, a.out, name))
    else:
        App().mainloop()


if __name__ == "__main__":
    main()
