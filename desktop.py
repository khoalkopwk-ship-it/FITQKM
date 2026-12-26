"""FITQKM desktop entry point. Native Tkinter offline Virtual Try-On, no FastAPI or browser."""
import argparse
from pathlib import Path
import json
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
from processing import analyze_person, analyze_product, save_result, read_image
from core.controller import TryOnController, TryOnConfig
from core.warping import WARP_METHODS
from core.inpainting import INPAINT_METHODS
from core.compositing import COMPOSITE_METHODS, COLOR_PRESERVE_METHODS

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
GARMENT_TYPES = {
    "Tự động": None, "Áo thun tay ngắn": "tshirt_short", "Áo thun tay dài": "tshirt_long",
    "Áo thun oversize": "oversize_tshirt", "Polo tay ngắn": "polo_short", "Polo tay dài": "polo_long",
    "Sơ mi tay ngắn": "shirt_short", "Sơ mi tay dài": "shirt_long", "Áo len": "sweater",
    "Hoodie": "hoodie", "Vest / Blazer": "blazer", "Gile": "gile",
    "Áo khoác khóa kéo": "jacket_zip", "Áo ba lỗ": "tank_top",
}
RADII = {"Tự động": 0, "Chi tiết (1)": 1, "Cân bằng (2)": 2, "Khử nhiễu mạnh (3)": 3}
FILE_TYPES = [("Ảnh", "*.jpg *.jpeg *.png *.webp *.bmp"), ("Tất cả", "*.*")]
BG = "#f3f5f3"


class ImagePanel(ttk.LabelFrame):
    def __init__(self, parent, title):
        super().__init__(parent, text=title, padding=5)
        self.canvas = tk.Canvas(self, bg="#e9eeeb", highlightthickness=0, width=100, height=100)
        self.canvas.pack(fill="both", expand=True)
        self.image = None
        self.photo = None
        self.canvas.bind("<Configure>", self.draw)

    def show(self, arr=None):
        self.image = None if arr is None else Image.fromarray(arr)
        self.draw()

    def draw(self, event=None):
        c = self.canvas
        c.delete("all")
        if self.image is None:
            return
        im = self.image.copy()
        w, h = max(1, c.winfo_width() - 8), max(1, c.winfo_height() - 8)
        im.thumbnail((w, h), Image.Resampling.LANCZOS)
        if im.mode == "RGBA":
            base = Image.new("RGBA", im.size, "#dce3de")
            im = Image.alpha_composite(base, im).convert("RGB")
        self.photo = ImageTk.PhotoImage(im, master=c)
        c.create_image(c.winfo_width() // 2, c.winfo_height() // 2, image=self.photo)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("FITQKM | Ứng dụng Thử Trang Phục Ảo Desktop (Offline)")
        self.geometry("1320x860")
        self.minsize(960, 660)
        self.configure(bg=BG)
        style = ttk.Style(self)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("TFrame", background=BG)
        style.configure("TLabel", background=BG, foreground="#203a32")
        style.configure("TLabelframe", background=BG)
        style.configure("TLabelframe.Label", background=BG, foreground="#12483b")
        style.configure("TButton", padding=6)
        style.configure("Header.TLabel", font=("Segoe UI", 19, "bold"))
        style.configure("Accent.TButton", background="#135d4f", foreground="white")
        style.map("Accent.TButton", background=[("active", "#247a68"), ("disabled", "#9cb5ae")])

        self.controller = TryOnController()
        self.jobs = queue.Queue()
        self.paths = {"person": None, "product": None}
        self.mask_path = None
        self.product_weights = None
        self.product_gt = None
        self.results = {}
        self.busy = False
        self.controls = []
        self.panels = {}
        self.info = {}
        self.research_mode = tk.BooleanVar(value=False)

        header = ttk.Frame(self, padding=(16, 10))
        header.pack(fill="x")
        ttk.Label(header, text="FITQKM", style="Header.TLabel").pack(side="left")
        ttk.Label(header, text="  Desktop Virtual Try-On (Offline · HCMUTE DIP)").pack(side="left", padx=8)
        ttk.Checkbutton(
            header, text="Chế độ nghiên cứu / kiểm thử", variable=self.research_mode,
            command=self._toggle_research_mode
        ).pack(side="right")

        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill="both", expand=True, padx=14, pady=(0, 8))

        self.build_tryon_page()
        self.build_page("person", "Kiểm tra người mẫu", [
            ("person", "Ảnh gốc"), ("raw", "Mask ban đầu"), ("refined", "Refined"),
            ("overlay", "Overlay"), ("alpha", "Alpha"), ("cutout", "Áo tách nền"),
        ])
        self.build_page("product", "Kiểm tra sản phẩm", [
            ("product", "Ảnh sản phẩm"), ("mask", "Mask sản phẩm"), ("cutout", "Sản phẩm tách nền"),
            ("alpha", "Alpha"), ("overlay", "Overlay"), ("difference", "So với Flood Fill"),
        ])

        self.status = tk.StringVar(value="Chọn ảnh người mẫu và ảnh sản phẩm để bắt đầu thử đồ.")
        bottom = ttk.Frame(self, padding=(16, 4))
        bottom.pack(fill="x")
        self.cancel_btn = ttk.Button(bottom, text="Hủy", command=self.cancel_task, state="disabled")
        self.cancel_btn.pack(side="right", padx=(6, 0))
        self.progress = ttk.Progressbar(bottom, mode="determinate", length=160, maximum=100)
        self.progress.pack(side="right")
        ttk.Label(bottom, textvariable=self.status, wraplength=920).pack(side="left", fill="x", expand=True)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self._toggle_research_mode()

    def button(self, parent, label, command, accent=False):
        b = ttk.Button(parent, text=label, command=command, style="Accent.TButton" if accent else "TButton")
        b.pack(side="left", padx=(0, 6))
        self.controls.append((b, "normal"))
        return b

    def build_tryon_page(self):
        page = ttk.Frame(self.tabs, padding=10)
        self.tabs.add(page, text="Thử đồ ảo (Try-On)")

        bar1 = ttk.Frame(page)
        bar1.pack(fill="x", pady=(0, 6))
        self.button(bar1, "Chọn ảnh người mẫu", lambda: self.choose("person"))
        self.button(bar1, "Chọn ảnh sản phẩm", lambda: self.choose("product"))

        ttk.Label(bar1, text="Engine:").pack(side="left", padx=(6, 2))
        self.engine_cb = ttk.Combobox(bar1, values=list(TRYON_ENGINES), state="readonly", width=25)
        self.engine_cb.set("CatVTON AI (Tối ưu ~25s)")
        self.engine_cb.pack(side="left", padx=(0, 6))
        self.controls.append((self.engine_cb, "readonly"))

        ttk.Label(bar1, text="Chế độ:").pack(side="left", padx=(4, 2))
        self.wear_mode_cb = ttk.Combobox(bar1, values=list(WEAR_MODES), state="readonly", width=19)
        self.wear_mode_cb.set("Tự động")
        self.wear_mode_cb.pack(side="left", padx=(0, 6))
        self.controls.append((self.wear_mode_cb, "readonly"))

        ttk.Label(bar1, text="Loại áo:").pack(side="left", padx=(4, 2))
        self.garment_type_cb = ttk.Combobox(bar1, values=list(GARMENT_TYPES), state="readonly", width=16)
        self.garment_type_cb.set("Tự động")
        self.garment_type_cb.pack(side="left", padx=(0, 8))
        self.controls.append((self.garment_type_cb, "readonly"))

        self.button(bar1, "Chạy thử đồ", self.run_tryon, accent=True)
        self.button(bar1, "Lưu kết quả", lambda: self.save("tryon"))

        # Research-only parameter bar
        self.research_bar = ttk.Frame(page)
        ttk.Label(self.research_bar, text="Warp:").pack(side="left", padx=(0, 2))
        self.warp_cb = ttk.Combobox(self.research_bar, values=list(WARP_METHODS), state="readonly", width=15)
        self.warp_cb.set("piecewise_affine")
        self.warp_cb.pack(side="left", padx=(0, 8))
        self.controls.append((self.warp_cb, "readonly"))

        ttk.Label(self.research_bar, text="Inpaint:").pack(side="left", padx=(0, 2))
        self.inpaint_cb = ttk.Combobox(self.research_bar, values=list(INPAINT_METHODS), state="readonly", width=17)
        self.inpaint_cb.set("skin_aware_hybrid")
        self.inpaint_cb.pack(side="left", padx=(0, 8))
        self.controls.append((self.inpaint_cb, "readonly"))

        ttk.Label(self.research_bar, text="Composite:").pack(side="left", padx=(0, 2))
        self.comp_cb = ttk.Combobox(self.research_bar, values=list(COMPOSITE_METHODS), state="readonly", width=12)
        self.comp_cb.set("edge_aware")
        self.comp_cb.pack(side="left", padx=(0, 8))
        self.controls.append((self.comp_cb, "readonly"))

        ttk.Label(self.research_bar, text="Màu sắc:").pack(side="left", padx=(0, 2))
        self.color_cb = ttk.Combobox(self.research_bar, values=list(COLOR_PRESERVE_METHODS), state="readonly", width=18)
        self.color_cb.set("adaptive_cielab")
        self.color_cb.pack(side="left", padx=(0, 8))
        self.controls.append((self.color_cb, "readonly"))

        self.detail_var = tk.BooleanVar(value=True)
        cb_det = ttk.Checkbutton(self.research_bar, text="Bảo toàn Logo/Chữ", variable=self.detail_var)
        cb_det.pack(side="left", padx=(0, 8))
        self.controls.append((cb_det, "normal"))

        ttk.Label(self.research_bar, text="Rộng:").pack(side="left")
        self.width_var = tk.DoubleVar(value=1.0)
        ttk.Spinbox(self.research_bar, from_=0.85, to=1.25, increment=0.05, textvariable=self.width_var, width=5).pack(side="left", padx=(2, 8))
        ttk.Label(self.research_bar, text="Dài:").pack(side="left")
        self.length_var = tk.DoubleVar(value=1.0)
        ttk.Spinbox(self.research_bar, from_=0.85, to=1.25, increment=0.05, textvariable=self.length_var, width=5).pack(side="left", padx=(2, 8))

        self.info["tryon"] = tk.StringVar(value="Chưa chạy thử đồ. Chọn ảnh người mẫu chính diện và ảnh sản phẩm.")
        ttk.Label(page, textvariable=self.info["tryon"], wraplength=1220).pack(anchor="w", pady=(2, 4))

        # Main visual grid (3 panels in User Mode; extra research row in Research Mode)
        grid = ttk.Frame(page)
        grid.pack(fill="both", expand=True)
        self.tryon_grid = grid
        self.panels["tryon"] = {}
        user_specs = [("person", "Ảnh người mẫu (Trước)"), ("product", "Sản phẩm đã chọn"), ("result", "Kết quả thử đồ (Sau)")]
        research_specs = [("product_semantics", "Ngữ nghĩa & Mốc áo"), ("person_analysis", "Pose & Body Anchors"), ("inpaint_mask", "Mask tái tạo / Bảo vệ")]
        for i, (name, label) in enumerate(user_specs):
            p = ImagePanel(grid, label)
            p.grid(row=0, column=i, sticky="nsew", padx=4, pady=4)
            grid.columnconfigure(i, weight=1, uniform="tcol")
            self.panels["tryon"][name] = p
        grid.rowconfigure(0, weight=2)

        self.research_panels = []
        for i, (name, label) in enumerate(research_specs):
            p = ImagePanel(grid, label)
            self.panels["tryon"][name] = p
            self.research_panels.append((i, p))

        # Visual Fit summary box
        self.fit_var = tk.StringVar(value="")
        ttk.Label(page, textvariable=self.fit_var, wraplength=1240, foreground="#12483b").pack(anchor="w", pady=(4, 0))

    def _toggle_research_mode(self):
        on = self.research_mode.get()
        if on:
            self.research_bar.pack(fill="x", pady=(0, 6), before=self.tryon_grid)
            self.tryon_grid.rowconfigure(1, weight=1)
            for i, p in self.research_panels:
                p.grid(row=1, column=i, sticky="nsew", padx=4, pady=4)
        else:
            self.research_bar.pack_forget()
            self.tryon_grid.rowconfigure(1, weight=0)
            for _, p in self.research_panels:
                p.grid_forget()

    def build_page(self, key, title, specs):
        page = ttk.Frame(self.tabs, padding=10)
        self.tabs.add(page, text=title)
        bar = ttk.Frame(page)
        bar.pack(fill="x", pady=(0, 8))
        self.button(bar, "Chọn ảnh", lambda: self.choose(key))
        if key == "person":
            self.button(bar, "Mask đã lưu", self.choose_mask)
            self.button(bar, "Dùng YOLO", self.clear_mask)
            self.radius = ttk.Combobox(bar, values=list(RADII), state="readonly", width=18)
            self.radius.set("Tự động")
            self.radius.pack(side="left", padx=(0, 8))
            self.radius.bind("<<ComboboxSelected>>", self.radius_changed)
            self.controls.append((self.radius, "readonly"))
        if key == "product":
            self.product_method = ttk.Combobox(bar, values=list(PRODUCT_METHODS), state="readonly", width=23)
            self.product_method.set("Hybrid (Stage 2C)")
            self.product_method.pack(side="left", padx=(0, 8))
            self.product_method.bind("<<ComboboxSelected>>", lambda e: self.invalidate("product"))
            self.controls.append((self.product_method, "readonly"))
            self.button(bar, "Weights áo", self.choose_product_weights)
            self.button(bar, "GT / bỏ GT", self.choose_product_gt)
        self.button(bar, "Phân tích", lambda: self.run(key), True)
        self.button(bar, "Lưu kết quả", lambda: self.save(key))
        info = ttk.Frame(page)
        info.pack(fill="x")
        self.info[key] = tk.StringVar(value="Chưa chọn ảnh.")
        ttk.Label(info, textvariable=self.info[key], wraplength=1100).pack(anchor="w")
        grid = ttk.Frame(page)
        grid.pack(fill="both", expand=True, pady=(8, 0))
        self.panels[key] = {}
        for i, (name, label) in enumerate(specs):
            p = ImagePanel(grid, label)
            p.grid(row=i // 3, column=i % 3, sticky="nsew", padx=4, pady=4)
            grid.rowconfigure(i // 3, weight=1, uniform="row")
            grid.columnconfigure(i % 3, weight=1, uniform="col")
            self.panels[key][name] = p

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
        else:
            self.product_gt = None
        self.invalidate(key, False)
        self.panels[key][key].show(arr)
        if key in self.panels["tryon"]:
            self.panels["tryon"][key].show(arr)
        self.info[key].set(Path(path).name + (" | Chế độ YOLO" if key == "person" else ""))
        p_name = self.paths["person"].name if self.paths["person"] else "Chưa chọn"
        g_name = self.paths["product"].name if self.paths["product"] else "Chưa chọn"
        self.info["tryon"].set(f"Người mẫu: {p_name}  |  Sản phẩm: {g_name}")
        self.status.set("Đã nạp ảnh. Nhấn Chạy thử đồ hoặc Phân tích.")

    def choose_product_weights(self):
        p = filedialog.askopenfilename(filetypes=[("PyTorch weights", "*.pt")], parent=self)
        if p:
            self.product_weights = Path(p)
            self.invalidate("product")
            self.status.set("Đã chọn checkpoint áo riêng.")

    def choose_product_gt(self):
        if self.product_gt is not None:
            self.product_gt = None
            self.invalidate("product")
            self.status.set("Đã bỏ GT.")
            return
        if not self.paths["product"]:
            return
        p = filedialog.askopenfilename(filetypes=[("Mask PNG", "*.png")], parent=self)
        if p:
            self.product_gt = Path(p)
            self.invalidate("product")
            self.status.set("Đã chọn mask tham chiếu.")

    def radius_changed(self, event=None):
        self.invalidate("person")
        self.status.set("Radius đã thay đổi. Nhấn Phân tích để tính lại.")

    def choose_mask(self):
        if self.busy or not self.paths["person"]:
            return
        path = filedialog.askopenfilename(filetypes=FILE_TYPES, title="Chọn mask cùng ảnh người")
        if path:
            self.mask_path = Path(path)
            self.invalidate("person")
            self.info["person"].set(self.paths["person"].name + " | Mask: " + self.mask_path.name)

    def clear_mask(self):
        if self.busy:
            return
        self.mask_path = None
        self.invalidate("person")
        self.info["person"].set((self.paths["person"].name if self.paths["person"] else "Chưa chọn ảnh") + " | Chế độ YOLO")

    def locked(self, value):
        self.busy = value
        for widget, state in self.controls:
            widget.configure(state="disabled" if value else state)
        self.cancel_btn.configure(state="normal" if value else "disabled")
        if not value:
            self.progress["value"] = 0

    def cancel_task(self):
        if self.busy:
            self.controller.request_cancel()
            self.status.set("Đang yêu cầu hủy tác vụ...")

    def run_tryon(self):
        if self.busy:
            return
        if not self.paths["person"] or not self.paths["product"]:
            self.status.set("Cần chọn đủ cả ảnh người mẫu và ảnh sản phẩm.")
            return
        eng_name, cat_q = TRYON_ENGINES[self.engine_cb.get()]
        cfg = TryOnConfig(
            tryon_engine=eng_name,
            catvton_quality=cat_q,
            color_preserve_method=self.color_cb.get(),
            preserve_logo_detail=bool(self.detail_var.get()),
            product_method=PRODUCT_METHODS[self.product_method.get()],
            product_weights=self.product_weights,
            wear_mode=WEAR_MODES[self.wear_mode_cb.get()],
            garment_type=GARMENT_TYPES[self.garment_type_cb.get()],
            warp_method=self.warp_cb.get(),
            inpaint_method=self.inpaint_cb.get(),
            composite_method=self.comp_cb.get(),
            width_scale=float(self.width_var.get()),
            length_scale=float(self.length_var.get()),
            person_radius=RADII[self.radius.get()],
        )
        p_path, g_path = self.paths["person"], self.paths["product"]
        self.locked(True)
        self.progress["value"] = 2
        self.status.set("Đang chạy pipeline thử đồ offline...")

        def on_prog(pct, msg):
            self.jobs.put(("progress", (pct, msg), None))

        def work():
            try:
                res = self.controller.run(p_path, g_path, config=cfg, progress_cb=on_prog)
                self.jobs.put(("tryon", res, None))
            except Exception as e:
                self.jobs.put(("tryon", None, f"{type(e).__name__}: {e}"))

        threading.Thread(target=work, daemon=True).start()
        self.after(80, self.poll)

    def run(self, key):
        if self.busy:
            return
        path = self.paths[key]
        if not path:
            self.status.set("Hãy chọn ảnh trước.")
            return
        radius = RADII[self.radius.get()]
        mask = self.mask_path
        method = PRODUCT_METHODS[self.product_method.get()]
        weights, gt = self.product_weights, self.product_gt
        self.invalidate(key)
        self.locked(True)
        self.progress["value"] = 25
        self.status.set("Đang xử lý...")

        def work():
            try:
                result = analyze_person(path, radius, mask) if key == "person" else analyze_product(path, method, weights, gt, refine_unet=(method in ("unet", "hybrid")))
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
                        p.show(result.images[name])
                fit = result.visual_fit
                t_tot = result.timing_s["total"]
                mode_lbl = result.meta["wear_mode"].upper()
                eng_lbl = result.meta.get("tryon_engine", "classic_dip").upper()
                g_type = result.garment_info["garment_type"]
                warn_txt = (" | Cảnh báo: " + "; ".join(result.meta["warnings"][:2])) if result.meta["warnings"] else ""
                self.info["tryon"].set(
                    f"Engine: {eng_lbl} | Chế độ: {mode_lbl} | Loại áo: {g_type} | Thời gian: {t_tot:.2f}s | RAM: {result.meta['ram_mb']} MB | VRAM: {result.meta['vram_mb']} MB{warn_txt}"
                )
                self.fit_var.set(
                    f"Đánh giá phù hợp trực quan: {fit['visual_fit_score']}/100 ({fit['verdict']}). "
                    f"(Không khẳng định size vật lý từ ảnh đơn 2D.)"
                )
                self.status.set("Hoàn tất thử đồ. Có thể lưu kết quả hoặc bật Chế độ nghiên cứu để xem chi tiết.")
                return
            for name, p in self.panels[key].items():
                p.show(result.images[name])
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
            self.status.set("Hoàn tất. Có thể lưu ảnh và số liệu.")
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
                res = analyze_person(path, a.radius, a.mask) if name == "person" else analyze_product(path, a.product_method, a.product_weights, a.product_gt, refine_unet=(a.product_method in ("unet", "hybrid")))
                print(json.dumps(res.meta, ensure_ascii=False, indent=2))
                if a.out:
                    print(save_result(res, a.out, name))
    else:
        App().mainloop()


if __name__ == "__main__":
    main()
