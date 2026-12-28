"""FITQKM Main Studio Window (PySide6 + Token QSS) implementing design-system/fitqkm/MASTER.md.

Layout (1320x860, min 960x660):
- Top Bar (44px): Brand, Mode Navigation (Studio / Person Inspect / Product Inspect), Research Switch, Dataset & GPU pills
- Left Media Rail (216px, collapsible): Drag&Drop Person & Product cards, manual edit chips, quick demo samples
- Center Stage (Color-neutral #0E1013): Single / Before-After Split Curtain / Sync A-B, 5-stage Progress HUD, Telemetry, Research Filmstrip
- Right Inspector (300px): Ultra-clean User Mode + inline Research Mode drawer + single sticky Ice Cyan CTA
"""
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
from PIL import Image
from PySide6.QtCore import QEasingCurve, QObject, QPropertyAnimation, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from processing import analyze_person, analyze_product, read_image, save_result
from core.controller import TryOnConfig, TryOnController
from core.warping import WARP_METHODS, check_remote_catvton
from core.inpainting import INPAINT_METHODS
from core.compositing import COLOR_PRESERVE_METHODS, COMPOSITE_METHODS
from core.human_analysis.body import pose_model
from core.feedback_dataset import (
    get_feedback_counts,
    save_person_mask_feedback,
    save_pose_feedback,
    save_product_mask_feedback,
)
from core.ui_qt.theme import COLORS, build_dark_palette, build_qss, np_to_qpixmap, svg_icon, ui_font
from core.ui_qt.stage import DropMediaCard, ElidedLabel, SegmentedControl, StageCanvas, ToggleSwitch
from core.ui_qt.editors import QtLightboxDialog, QtMaskEditorDialog, QtPoseEditorDialog
from core.ui_qt.camera_capture import QtCameraCaptureDialog

ROOT = Path(__file__).resolve().parents[2]

PRODUCT_METHODS = [
    ("hybrid", "Hybrid (Stage 2C)"),
    ("unet", "Product U-Net (Stage 2C)"),
    ("auto", "Tự động (Truyền thống)"),
    ("flood", "Flood Fill"),
    ("lab", "Lab + Flood Fill"),
    ("grabcut", "Lab + GrabCut"),
]
GARMENT_TYPES = [
    (None, "Tự động nhận diện"),
    ("tshirt_short", "Áo thun tay ngắn"),
    ("tshirt_long", "Áo thun tay dài"),
    ("oversize_tshirt", "Áo thun oversize"),
    ("polo_short", "Polo tay ngắn"),
    ("polo_long", "Polo tay dài"),
    ("shirt_short", "Sơ mi tay ngắn"),
    ("shirt_long", "Sơ mi tay dài"),
    ("sweater", "Áo len"),
    ("hoodie", "Hoodie"),
    ("blazer", "Vest / Blazer"),
    ("gile", "Gile"),
    ("jacket_zip", "Áo khoác khóa kéo"),
    ("tank_top", "Áo ba lỗ"),
]
RADII = [(0, "Tự động (0)"), (1, "Chi tiết (1)"), (2, "Cân bằng (2)"), (3, "Khử nhiễu mạnh (3)")]
FILE_FILTER = "Ảnh (*.jpg *.jpeg *.png *.webp *.bmp);;Tất cả (*.*)"


class _TaskWorker(QObject):
    """Background worker executing Try-On or Inspection off the Qt GUI thread."""

    progress = Signal(int, str)
    finished = Signal(str, object)
    failed = Signal(str, str, str)  # task_key, friendly_msg, raw_type

    def __init__(self, key: str, fn):
        super().__init__()
        self.key = key
        self.fn = fn

    def run(self):
        try:
            res = self.fn(self.progress.emit)
            self.finished.emit(self.key, res)
        except InterruptedError:
            self.failed.emit(self.key, "Đã hủy tác vụ theo yêu cầu. Toàn bộ ảnh và thiết lập trước đó được giữ nguyên.", "InterruptedError")
        except Exception as e:
            self.failed.emit(self.key, str(e), type(e).__name__)


class _InspectPanel(QFrame):
    """Zoomable inspection tile with mini zoom bar & Lightbox trigger."""

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setObjectName("PanelCard")
        self.tile_title = title
        self.raw_arr: np.ndarray | None = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 5, 6, 6)
        lay.setSpacing(4)

        hdr = QHBoxLayout()
        hdr.setSpacing(4)
        lbl = QLabel(title)
        lbl.setObjectName("FieldLabel")
        hdr.addWidget(lbl)
        hdr.addStretch()
        self.z_lbl = QLabel("100%")
        self.z_lbl.setObjectName("MonoMetric")
        hdr.addWidget(self.z_lbl)
        btn_full = QPushButton()
        btn_full.setObjectName("GhostBtn")
        btn_full.setIcon(svg_icon("maximize", COLORS["text-secondary"], 12))
        btn_full.setToolTip("Phóng lớn kiểm tra chi tiết")
        btn_full.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_full.clicked.connect(self._open_lightbox)
        hdr.addWidget(btn_full)
        lay.addLayout(hdr)

        self.canvas = StageCanvas(self, allow_empty_prompt=False)
        self.canvas.setMinimumSize(160, 140)
        self.canvas.zoomChanged.connect(lambda z: self.z_lbl.setText(f"{int(round(z * 100))}%"))
        lay.addWidget(self.canvas, 1)

    def show_arr(self, arr: np.ndarray | None, reset_zoom: bool = False):
        self.raw_arr = None if arr is None else np.asarray(arr)
        self.canvas.set_single(self.raw_arr, caption="", reset_zoom=reset_zoom)

    def _open_lightbox(self):
        if self.raw_arr is not None:
            QtLightboxDialog(self.window(), self.tile_title, self.raw_arr).exec()


class FitqkmMainWindow(QMainWindow):
    """FITQKM Desktop Virtual Try-On Studio — Linear / Lightroom / Runway Dark Precision UI."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("FITQKM · AI Virtual Try-On Studio (Offline · HCMUTE DIP)")
        self.resize(1320, 860)
        self.setMinimumSize(1020, 660)

        self.controller = TryOnController()
        self._thread: QThread | None = None
        self._worker: _TaskWorker | None = None
        self.busy = False
        self._run_t0 = 0.0
        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(250)
        self._elapsed_timer.timeout.connect(self._tick_elapsed)

        self.paths: dict[str, Path | None] = {"person": None, "product": None}
        self.preview_rgb: dict[str, np.ndarray | None] = {"person": None, "product": None}
        self.mask_path: Path | None = None
        self.product_weights: Path | None = None
        self.product_gt: Path | None = None
        self.results: dict[str, object] = {}
        self.pinned_a = None
        self._active_film_key = "result"

        # Human-in-the-loop manual overrides + honest undo snapshot
        self.manual_pose_override: dict | None = None
        self.manual_person_mask: np.ndarray | None = None
        self.manual_product_mask: np.ndarray | None = None
        self.manual_protect_mask: np.ndarray | None = None
        self._last_cleared_overrides: dict | None = None

        self._syncing_inspect = False
        self._build_ui()
        self._wire_shortcuts()
        self._on_engine_changed(self.engine_seg.value())
        self._toggle_research_mode(False)
        self._refresh_override_chips()
        self._refresh_feedback_badge()
        self._refresh_ready_state()

    # ------------------------------------------------------------------ UI Construction
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        outer.addWidget(self._build_top_bar())

        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_studio_page())
        self.stack.addWidget(self._build_inspect_page("person", [
            ("person", "Ảnh gốc"), ("raw", "Mask YOLO ban đầu"), ("refined", "Mask tinh chỉnh"),
            ("overlay", "Lớp phủ Overlay"), ("alpha", "Kênh Alpha"), ("cutout", "Áo tách nền"),
        ]))
        self.stack.addWidget(self._build_inspect_page("product", [
            ("product", "Ảnh sản phẩm"), ("mask", "Mask sản phẩm"), ("cutout", "Sản phẩm tách nền"),
            ("alpha", "Kênh Alpha"), ("overlay", "Lớp phủ Overlay"), ("difference", "So với Flood Fill"),
        ]))
        outer.addWidget(self.stack, 1)

    def _build_top_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("TopBar")
        bar.setFixedHeight(44)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(14, 0, 14, 0)
        lay.setSpacing(10)

        # Minimal precision mark + brand
        mark = QLabel()
        mark.setFixedSize(10, 10)
        mark.setStyleSheet(f"background-color: {COLORS['accent-highlight']}; border-radius: 2px;")
        lay.addWidget(mark)
        brand = QLabel("FITQKM")
        brand.setFont(ui_font(14, bold=True))
        lay.addWidget(brand)

        sub = QLabel("Vision Studio")
        sub.setObjectName("HintLabel")
        self.brand_sub = sub
        lay.addWidget(sub)

        sep = QFrame()
        sep.setFixedSize(1, 18)
        sep.setStyleSheet(f"background-color: {COLORS['border-hairline']};")
        lay.addWidget(sep)

        self.nav_btns: list[QPushButton] = []
        for idx, title in enumerate(["Studio Thử đồ", "Kiểm tra Người mẫu", "Kiểm tra Sản phẩm"]):
            b = QPushButton(title)
            b.setObjectName("NavTab")
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda checked=False, i=idx: self._switch_page(i))
            lay.addWidget(b)
            self.nav_btns.append(b)
        self._set_nav_active(0)

        lay.addStretch()

        # Research Mode Switch
        res_ico = QLabel()
        res_ico.setPixmap(svg_icon("flask", COLORS["text-secondary"], 14).pixmap(14, 14))
        lay.addWidget(res_ico)
        res_lbl = QLabel("Chế độ Nghiên cứu")
        res_lbl.setObjectName("FieldLabel")
        lay.addWidget(res_lbl)
        self.research_sw = ToggleSwitch(checked=False)
        self.research_sw.toggled.connect(self._toggle_research_mode)
        lay.addWidget(self.research_sw)

        # Dataset feedback pill
        self.dataset_pill = QLabel("Dataset: 0")
        self.dataset_pill.setObjectName("PillBadge")
        self.dataset_pill.setToolTip("Số mẫu đã chỉnh tay và lưu vào datasets/human_feedback/ để tái huấn luyện")
        lay.addWidget(self.dataset_pill)

        # Hardware / offline pill
        hw_lbl = self._detect_hw_label()
        self.hw_pill = QLabel(hw_lbl)
        self.hw_pill.setObjectName("PillBadge")
        lay.addWidget(self.hw_pill)
        return bar

    def _detect_hw_label(self) -> str:
        try:
            import torch
            if torch.cuda.is_available():
                name = torch.cuda.get_device_name(0).replace("NVIDIA GeForce ", "")
                return f"Offline · {name}"
        except Exception:
            pass
        return "Offline · CPU"

    def _build_studio_page(self) -> QWidget:
        page = QWidget()
        lay = QHBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        lay.addWidget(self._build_left_rail())
        lay.addWidget(self._build_center_stage(), 1)
        lay.addWidget(self._build_right_inspector())
        return page

    def _build_left_rail(self) -> QFrame:
        self.left_rail = QFrame()
        self.left_rail.setObjectName("LeftRail")
        self.left_rail.setFixedWidth(256)

        rlay = QVBoxLayout(self.left_rail)
        rlay.setContentsMargins(10, 10, 6, 10)
        rlay.setSpacing(8)

        # Header + collapse toggle
        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 4, 0)
        lbl = QLabel("Đầu vào")
        lbl.setObjectName("SectionTitle")
        self.left_rail_title = lbl
        hdr.addWidget(lbl)
        hdr.addStretch()
        self.btn_collapse_rail = QPushButton()
        self.btn_collapse_rail.setObjectName("GhostBtn")
        self.btn_collapse_rail.setIcon(svg_icon("sidebar", COLORS["text-secondary"], 14))
        self.btn_collapse_rail.setToolTip("Thu gọn / Mở rộng khay ảnh đầu vào")
        self.btn_collapse_rail.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_collapse_rail.clicked.connect(self._toggle_left_rail)
        hdr.addWidget(self.btn_collapse_rail)
        rlay.addLayout(hdr)

        # Scrollable container for cards & quick demo samples
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.left_scroll_body = QWidget()
        self.left_scroll_body.setObjectName("ScrollBody")
        body = QVBoxLayout(self.left_scroll_body)
        body.setContentsMargins(0, 0, 6, 0)
        body.setSpacing(8)

        self.person_card = DropMediaCard("Người mẫu", "person", "Kéo thả ảnh người mẫu\nhoặc bấm để chọn")
        self.person_card.browseClicked.connect(lambda: self.choose_image("person"))
        self.person_card.fileDropped.connect(lambda p: self.load_image("person", p))
        self.btn_cam_capture = self.person_card.add_header_action(
            "Chụp", "camera", "Chụp ảnh người mẫu có điều kiện tư thế qua Webcam (kiểu FaceID)", self.open_camera_capture
        )
        self.chip_pose = self.person_card.add_action_chip("Pose", "pose", self.open_pose_editor)
        self.chip_pmask = self.person_card.add_action_chip("Mask", "brush", self.open_person_mask_editor)
        self.chip_prot = self.person_card.add_action_chip("Bảo vệ", "shield", self.open_protect_mask_editor)
        body.addWidget(self.person_card)

        self.product_card = DropMediaCard("Sản phẩm", "shirt", "Kéo thả ảnh áo sản phẩm\nhoặc bấm để chọn")
        self.product_card.browseClicked.connect(lambda: self.choose_image("product"))
        self.product_card.fileDropped.connect(lambda p: self.load_image("product", p))
        self.chip_gmask = self.product_card.add_action_chip("Sửa Mask áo", "brush", self.open_product_mask_editor)
        body.addWidget(self.product_card)

        # Manual override clear / undo bar
        self.override_bar = QFrame()
        self.override_bar.setObjectName("PanelCard")
        ov_lay = QHBoxLayout(self.override_bar)
        ov_lay.setContentsMargins(8, 5, 8, 5)
        ov_lay.setSpacing(4)
        self.override_lbl = QLabel("")
        self.override_lbl.setObjectName("HintLabel")
        self.override_lbl.setWordWrap(True)
        ov_lay.addWidget(self.override_lbl, 1)
        self.btn_clear_ov = QPushButton("Xóa tay")
        self.btn_clear_ov.setObjectName("GhostBtn")
        self.btn_clear_ov.clicked.connect(self._clear_overrides)
        ov_lay.addWidget(self.btn_clear_ov)
        self.btn_undo_ov = QPushButton("Hoàn tác")
        self.btn_undo_ov.setObjectName("GhostBtn")
        self.btn_undo_ov.clicked.connect(self._undo_clear_overrides)
        self.btn_undo_ov.setVisible(False)
        ov_lay.addWidget(self.btn_undo_ov)
        self.override_bar.setVisible(False)
        body.addWidget(self.override_bar)

        # Quick demo samples strip (1-click demo for defense!)
        demo_box = self._build_quick_demo_strip()
        if demo_box is not None:
            body.addWidget(demo_box)

        body.addStretch()
        scroll.setWidget(self.left_scroll_body)
        self.left_scroll = scroll
        rlay.addWidget(scroll, 1)
        return self.left_rail

    def _build_quick_demo_strip(self) -> QFrame | None:
        # Curated studio-grade demo samples (100% verified upright frontal male + real photographed garments)
        p_root = ROOT / "datasets" / "garment_fidelity_test" / "persons"
        preferred_persons = [
            p_root / "person_11_MEN-Shirts_Polos-id_00001866-07_4_full.jpg",
            p_root / "person_03_MEN-Denim-id_00000089-44_7_additional.jpg",
            p_root / "person_17_MEN-Sweaters-id_00004076-03_7_additional.jpg",
        ]
        persons = [p for p in preferred_persons if p.is_file()]
        if not persons:
            persons = sorted(p_root.glob("*.jpg"))[:3] or sorted((ROOT / "real_test" / "input").glob("*.jpg"))[:3]

        g_root = ROOT / "datasets" / "garment_fidelity_test" / "products"
        preferred_products = [
            ("Gile", g_root / "01_vest" / "01_vest_005.jpg"),
            ("Thun trơn", g_root / "02_plain_tshirt" / "02_plain_tshirt_001.jpg"),
            ("Logo", g_root / "03_logo" / "03_logo_004.jpg"),
            ("Caro", g_root / "05_plaid" / "05_plaid_001.jpg"),
        ]
        products = [(lbl, p) for lbl, p in preferred_products if p.is_file()]
        if not products:
            for lbl, sub in [("Gile", "01_vest"), ("Thun trơn", "02_plain_tshirt"), ("Logo", "03_logo"), ("Caro", "05_plaid")]:
                d = g_root / sub
                if d.is_dir():
                    fs = sorted(d.glob("*.jpg")) + sorted(d.glob("*.png"))
                    if fs:
                        products.append((lbl, fs[0]))
        if not persons and not products:
            return None

        box = QFrame()
        box.setObjectName("PanelCard")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(8, 6, 8, 8)
        lay.setSpacing(5)
        t = QLabel("Mẫu thử nhanh (Demo)")
        t.setObjectName("FieldLabel")
        lay.addWidget(t)

        if persons:
            r1 = QHBoxLayout()
            r1.setSpacing(4)
            for idx, p in enumerate(persons):
                b = QPushButton(f"Mẫu {idx + 1}")
                b.setObjectName("MiniChip")
                b.setToolTip(p.name)
                b.setCursor(Qt.CursorShape.PointingHandCursor)
                b.clicked.connect(lambda checked=False, path=str(p): self.load_image("person", path))
                r1.addWidget(b)
            lay.addLayout(r1)

        if products:
            grid = QGridLayout()
            grid.setSpacing(4)
            for idx, (lbl, p) in enumerate(products[:4]):
                b = QPushButton(lbl)
                b.setObjectName("MiniChip")
                b.setToolTip(p.name)
                b.setCursor(Qt.CursorShape.PointingHandCursor)
                b.clicked.connect(lambda checked=False, path=str(p): self.load_image("product", path))
                grid.addWidget(b, idx // 2, idx % 2)
            lay.addLayout(grid)
        return box

    def _build_center_stage(self) -> QWidget:
        wrap = QWidget()
        lay = QVBoxLayout(wrap)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        # Stage toolbar
        hdr = QFrame()
        hdr.setObjectName("StageHeader")
        hlay = QHBoxLayout(hdr)
        hlay.setContentsMargins(10, 6, 10, 6)
        hlay.setSpacing(8)

        self.view_seg = SegmentedControl([
            ("curtain", "Trước–Sau"),
            ("single", "Kết quả"),
            ("ab", "So sánh A/B"),
        ], initial="curtain")
        self.view_seg.setFixedWidth(214)
        self.view_seg.valueChanged.connect(self._on_stage_view_changed)
        hlay.addWidget(self.view_seg)

        # Explicit non-gesture Curtain presets (rule/gesture-has-control-alternative)
        self.curtain_btns = QWidget()
        cblay = QHBoxLayout(self.curtain_btns)
        cblay.setContentsMargins(0, 0, 0, 0)
        cblay.setSpacing(2)
        for lbl, ratio, bw in [("0%", 0.0, 32), ("50%", 0.5, 36), ("100%", 1.0, 42)]:
            b = QPushButton(lbl)
            b.setObjectName("GhostBtn")
            b.setFixedWidth(bw)
            b.setStyleSheet("padding: 3px 4px; font-size: 11px;")
            b.setToolTip("Đặt vị trí rèm Trước/Sau (hoặc giữ phím Space để xem ảnh gốc)")
            b.clicked.connect(lambda checked=False, r=ratio: self.stage.animate_curtain(r))
            cblay.addWidget(b)
        hlay.addWidget(self.curtain_btns)

        # A/B action buttons (shown only in A/B mode)
        self.ab_btns = QWidget()
        ablay = QHBoxLayout(self.ab_btns)
        ablay.setContentsMargins(0, 0, 0, 0)
        ablay.setSpacing(4)
        b_swap = QPushButton("Đảo A ↔ B")
        b_swap.setObjectName("GhostBtn")
        b_swap.setIcon(svg_icon("swap", COLORS["text-secondary"], 12))
        b_swap.clicked.connect(self._swap_ab)
        b_exp = QPushButton("Xuất ảnh A/B")
        b_exp.setObjectName("GhostBtn")
        b_exp.setIcon(svg_icon("save", COLORS["text-secondary"], 12))
        b_exp.clicked.connect(self._export_ab_image)
        ablay.addWidget(b_swap)
        ablay.addWidget(b_exp)
        self.ab_btns.setVisible(False)
        hlay.addWidget(self.ab_btns)

        hlay.addStretch()

        # Zoom controls
        btn_zm = QPushButton()
        btn_zm.setObjectName("GhostBtn")
        btn_zm.setIcon(svg_icon("zoom-out", COLORS["text-secondary"], 14))
        btn_zm.setToolTip("Thu nhỏ (Ctrl −)")
        btn_zm.clicked.connect(lambda: self.stage.step_zoom(0.8))
        hlay.addWidget(btn_zm)

        self.zoom_lbl = QLabel("100%")
        self.zoom_lbl.setObjectName("MonoMetric")
        self.zoom_lbl.setFixedWidth(40)
        self.zoom_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hlay.addWidget(self.zoom_lbl)

        btn_zp = QPushButton()
        btn_zp.setObjectName("GhostBtn")
        btn_zp.setIcon(svg_icon("zoom-in", COLORS["text-secondary"], 14))
        btn_zp.setToolTip("Phóng to (Ctrl +)")
        btn_zp.clicked.connect(lambda: self.stage.step_zoom(1.25))
        hlay.addWidget(btn_zp)

        btn_fit = QPushButton("Fit")
        btn_fit.setObjectName("GhostBtn")
        btn_fit.setToolTip("Vừa khung (Ctrl 0)")
        btn_fit.clicked.connect(lambda: self.stage.reset_view())
        hlay.addWidget(btn_fit)

        btn_25 = QPushButton("2.5×")
        btn_25.setObjectName("GhostBtn")
        btn_25.setToolTip("Phóng to vùng ngực/logo 2.5×")
        btn_25.clicked.connect(lambda: self.stage.set_view(2.5, 0.5, 0.42))
        btn_25.setVisible(False)  # keep toolbar ultra-clean at 960px (double-click canvas toggles 2.5x!)
        hlay.addWidget(btn_25)

        btn_lb = QPushButton()
        btn_lb.setObjectName("GhostBtn")
        btn_lb.setIcon(svg_icon("maximize", COLORS["text-secondary"], 14))
        btn_lb.setToolTip("Phóng lớn toàn cửa sổ")
        btn_lb.clicked.connect(self._open_stage_lightbox)
        hlay.addWidget(btn_lb)
        lay.addWidget(hdr)

        # Inline Alert / Recovery Banner (2-row stacked layout so Vietnamese text NEVER squishes at 960px!)
        self.banner_frame = QFrame()
        self.banner_frame.setVisible(False)
        bl = QVBoxLayout(self.banner_frame)
        bl.setContentsMargins(12, 8, 12, 8)
        bl.setSpacing(6)
        self.banner_lbl = QLabel("")
        self.banner_lbl.setWordWrap(True)
        self.banner_lbl.setTextFormat(Qt.TextFormat.RichText)
        bl.addWidget(self.banner_lbl)
        brow = QHBoxLayout()
        brow.setSpacing(6)
        self.banner_btn_fix = QPushButton("Sửa khung xương")
        self.banner_btn_fix.setIcon(svg_icon("pose", COLORS["text-primary"], 13))
        self.banner_btn_fix.clicked.connect(self.open_pose_editor)
        brow.addWidget(self.banner_btn_fix)
        self.banner_btn_alt = QPushButton("Chọn ảnh khác")
        self.banner_btn_alt.setIcon(svg_icon("upload", COLORS["text-secondary"], 13))
        self.banner_btn_alt.clicked.connect(lambda: self.choose_image("person"))
        brow.addWidget(self.banner_btn_alt)
        brow.addStretch()
        self.banner_btn_dismiss = QPushButton("Đóng")
        self.banner_btn_dismiss.setObjectName("GhostBtn")
        self.banner_btn_dismiss.clicked.connect(lambda: self.banner_frame.setVisible(False))
        brow.addWidget(self.banner_btn_dismiss)
        bl.addLayout(brow)
        lay.addWidget(self.banner_frame)

        # Non-blocking 5-Stage Progress Strip (smooth animated progress + subtle pulsing cyan dot)
        self.progress_panel = QFrame()
        self.progress_panel.setObjectName("StageHeader")
        self.progress_panel.setVisible(False)
        pl = QVBoxLayout(self.progress_panel)
        pl.setContentsMargins(12, 8, 12, 8)
        pl.setSpacing(6)
        ptop = QHBoxLayout()
        ptop.setSpacing(8)
        self.prog_dot = QLabel()
        self.prog_dot.setFixedSize(8, 8)
        self.prog_dot.setStyleSheet(f"background-color: {COLORS['accent-highlight']}; border-radius: 4px;")
        ptop.addWidget(self.prog_dot)
        self.prog_msg = ElidedLabel("Đang khởi tạo...")
        self.prog_msg.setObjectName("SectionTitle")
        ptop.addWidget(self.prog_msg, 1)
        self.prog_clock = QLabel("00:00")
        self.prog_clock.setObjectName("MonoMetric")
        self.prog_clock.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        ptop.addWidget(self.prog_clock)
        self.btn_cancel = QPushButton("Hủy tác vụ")
        self.btn_cancel.setObjectName("DangerBtn")
        self.btn_cancel.setIcon(svg_icon("stop", "#FCA5A5", 12))
        self.btn_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_cancel.clicked.connect(self.cancel_task)
        ptop.addWidget(self.btn_cancel)
        pl.addLayout(ptop)
        self.prog_bar = QProgressBar()
        self.prog_bar.setRange(0, 100)
        self.prog_bar.setTextVisible(False)
        self._prog_anim = QPropertyAnimation(self.prog_bar, b"value", self)
        self._prog_anim.setDuration(200)
        self._prog_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._pulse_phase = 0
        pl.addWidget(self.prog_bar)
        lay.addWidget(self.progress_panel)

        # Primary Stage Canvas
        self.stage = StageCanvas(self, allow_empty_prompt=True)
        self.stage.zoomChanged.connect(lambda z: self.zoom_lbl.setText(f"{int(round(z * 100))}%"))
        self.stage.emptyPickPerson.connect(lambda: self.choose_image("person"))
        self.stage.emptyPickProduct.connect(lambda: self.choose_image("product"))
        lay.addWidget(self.stage, 1)

        # A/B Quantitative Diff Panel (shown only in A/B view)
        self.ab_table = QPlainTextEdit()
        self.ab_table.setReadOnly(True)
        self.ab_table.setFixedHeight(112)
        self.ab_table.setVisible(False)
        lay.addWidget(self.ab_table)

        # Research Filmstrip (ONLY shown in Research Mode!)
        self.filmstrip = QFrame()
        self.filmstrip.setObjectName("FilmstripBar")
        self.filmstrip.setFixedHeight(104)
        fl = QHBoxLayout(self.filmstrip)
        fl.setContentsMargins(10, 6, 10, 6)
        fl.setSpacing(6)
        self.film_buttons: dict[str, QPushButton] = {}
        film_items = [
            ("result", "Kết quả"),
            ("product_mask", "Mask SP"),
            ("product_semantics", "Ngữ nghĩa & Mốc"),
            ("person_analysis", "Pose & Anchors"),
            ("inpaint_mask", "Mask tái tạo"),
            ("protected_mask", "Vùng bảo vệ"),
        ]
        for key, label in film_items:
            btn = QPushButton(label)
            btn.setObjectName("MiniChip")
            btn.setFixedHeight(88)
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda checked=False, k=key, lb=label: self._select_film_layer(k, lb))
            fl.addWidget(btn)
            self.film_buttons[key] = btn
        self.filmstrip.setVisible(False)
        lay.addWidget(self.filmstrip)

        # Bottom Telemetry Strip (32px, graceful elision + non-clipping Visual Fit pill)
        tel = QFrame()
        tel.setObjectName("TelemetryBar")
        tel.setFixedHeight(32)
        tlay = QHBoxLayout(tel)
        tlay.setContentsMargins(12, 0, 12, 0)
        tlay.setSpacing(10)
        self.telemetry_lbl = ElidedLabel("Sẵn sàng · Kéo thả ảnh người mẫu và sản phẩm để bắt đầu thử đồ offline.")
        self.telemetry_lbl.setObjectName("MonoMetric")
        tlay.addWidget(self.telemetry_lbl, 1)
        self.fit_pill = QLabel("")
        self.fit_pill.setObjectName("PillBadge")
        self.fit_pill.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.fit_pill.setVisible(False)
        tlay.addWidget(self.fit_pill)
        lay.addWidget(tel)
        return wrap

    def _build_right_inspector(self) -> QFrame:
        insp = QFrame()
        insp.setObjectName("RightInspector")
        insp.setFixedWidth(296)
        ilay = QVBoxLayout(insp)
        ilay.setContentsMargins(0, 0, 0, 0)
        ilay.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        content.setObjectName("ScrollBody")
        body = QVBoxLayout(content)
        body.setContentsMargins(12, 12, 18, 12)
        body.setSpacing(10)

        # ---- USER MODE (Minimal, Clean, Zero Clutter) ----
        body.addWidget(self._section_title("Động cơ xử lý"))
        self.engine_seg = SegmentedControl([
            ("catvton_fast", "CatVTON"),
            ("catvton_high", "Nét cao"),
            ("classic_dip", "Classic DIP"),
        ], initial="catvton_fast")
        self.engine_seg.valueChanged.connect(self._on_engine_changed)
        body.addWidget(self.engine_seg)

        self.engine_desc = QLabel("")
        self.engine_desc.setObjectName("HintLabel")
        self.engine_desc.setWordWrap(True)
        body.addWidget(self.engine_desc)

        # Optional Kaggle/Remote GPU CatVTON Worker (empty = 100% Offline Local)
        self.remote_box = QFrame()
        self.remote_box.setObjectName("PanelCard")
        rblay = QVBoxLayout(self.remote_box)
        rblay.setContentsMargins(8, 6, 8, 7)
        rblay.setSpacing(5)
        rblay.addWidget(self._field_label("Kaggle GPU Worker (Trống = Offline)"))
        r_url = QHBoxLayout()
        r_url.setSpacing(4)
        self.remote_url_edit = QLineEdit()
        self.remote_url_edit.setPlaceholderText("https://xxxx.trycloudflare.com")
        self.remote_url_edit.setToolTip(
            "Dán URL từ kaggle_catvton_server.py để đẩy riêng bước CatVTON lên GPU Kaggle T4.\n"
            "Để trống để chạy 100% Offline trên máy local."
        )
        self.remote_url_edit.textChanged.connect(self._on_remote_url_changed)
        r_url.addWidget(self.remote_url_edit, 1)
        self.btn_test_remote = QPushButton("Kết nối")
        self.btn_test_remote.setObjectName("MiniChip")
        self.btn_test_remote.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_test_remote.clicked.connect(self._test_remote_worker)
        r_url.addWidget(self.btn_test_remote)
        rblay.addLayout(r_url)
        self.remote_status_lbl = QLabel("Chế độ Offline Local (không gửi dữ liệu ra ngoài)")
        self.remote_status_lbl.setObjectName("HintLabel")
        self.remote_status_lbl.setWordWrap(True)
        rblay.addWidget(self.remote_status_lbl)
        body.addWidget(self.remote_box)

        body.addWidget(self._divider())

        body.addWidget(self._section_title("Chế độ mặc"))
        self.wear_seg = SegmentedControl([
            ("auto", "Tự động"),
            ("replace", "Thay áo"),
            ("layer", "Mặc ngoài"),
        ], initial="auto")
        body.addWidget(self.wear_seg)

        body.addWidget(self._field_label("Loại trang phục"))
        self.garment_cb = QComboBox()
        for val, lbl in GARMENT_TYPES:
            self.garment_cb.addItem(lbl, val)
        body.addWidget(self.garment_cb)

        r_logo = QHBoxLayout()
        r_logo.addWidget(self._field_label("Bảo toàn Logo & Chữ 3D"))
        r_logo.addStretch()
        self.detail_sw = ToggleSwitch(checked=True)
        r_logo.addWidget(self.detail_sw)
        body.addLayout(r_logo)

        # ---- RESEARCH MODE INLINE DRAWER (Hidden in User Mode!) ----
        self.research_drawer = QWidget()
        rd = QVBoxLayout(self.research_drawer)
        rd.setContentsMargins(0, 4, 0, 0)
        rd.setSpacing(8)

        rd.addWidget(self._divider())
        rd.addWidget(self._section_title("Nghiên cứu · Tham số CatVTON"))
        self.cat_frame_seg = SegmentedControl([("full", "Full-Frame 768×1024"), ("roi", "ROI Crop (Cũ)")], initial="full")
        rd.addWidget(self.cat_frame_seg)

        r_cs = QHBoxLayout()
        r_cs.setSpacing(6)
        r_cs.addWidget(self._field_label("Bước DDIM"))
        self.cat_steps_sp = QSpinBox()
        self.cat_steps_sp.setRange(10, 50)
        self.cat_steps_sp.setSingleStep(5)
        self.cat_steps_sp.setValue(20)
        r_cs.addWidget(self.cat_steps_sp)
        r_cs.addWidget(self._field_label("Seed"))
        self.cat_seed_sp = QSpinBox()
        self.cat_seed_sp.setRange(0, 999999)
        self.cat_seed_sp.setValue(42)
        r_cs.addWidget(self.cat_seed_sp)
        rd.addLayout(r_cs)

        rd.addWidget(self._divider())
        rd.addWidget(self._section_title("Nghiên cứu · Classic DIP (Baseline)"))
        self.warp_cb = self._labeled_combo(rd, "Warp (Cả 2):", WARP_METHODS, "piecewise_affine")
        self.inpaint_cb = self._labeled_combo(rd, "Inpaint (DIP):", INPAINT_METHODS, "skin_aware_hybrid")
        self.comp_cb = self._labeled_combo(rd, "Composite (DIP):", COMPOSITE_METHODS, "edge_aware")

        rd.addWidget(self._divider())
        rd.addWidget(self._section_title("Màu sắc, Phom dáng & Phân vùng"))
        self.color_cb = self._labeled_combo(rd, "Bảo toàn màu:", COLOR_PRESERVE_METHODS, "adaptive_cielab")

        r_fit = QHBoxLayout()
        r_fit.setSpacing(6)
        r_fit.addWidget(self._field_label("Rộng"))
        self.width_sp = QDoubleSpinBox()
        self.width_sp.setRange(0.85, 1.25)
        self.width_sp.setSingleStep(0.05)
        self.width_sp.setValue(1.00)
        r_fit.addWidget(self.width_sp)
        r_fit.addWidget(self._field_label("Dài"))
        self.length_sp = QDoubleSpinBox()
        self.length_sp.setRange(0.85, 1.25)
        self.length_sp.setSingleStep(0.05)
        self.length_sp.setValue(1.00)
        r_fit.addWidget(self.length_sp)
        rd.addLayout(r_fit)

        self.prod_method_cb = QComboBox()
        for k, lbl in PRODUCT_METHODS:
            self.prod_method_cb.addItem(lbl, k)
        r_pm = QHBoxLayout()
        r_pm.addWidget(self._field_label("Phân vùng SP:"))
        r_pm.addWidget(self.prod_method_cb, 1)
        rd.addLayout(r_pm)

        self.radius_cb = QComboBox()
        for val, lbl in RADII:
            self.radius_cb.addItem(lbl, val)
        r_rad = QHBoxLayout()
        r_rad.addWidget(self._field_label("Mask người:"))
        r_rad.addWidget(self.radius_cb, 1)
        rd.addLayout(r_rad)

        r_wp = QHBoxLayout()
        r_wp.addWidget(self._field_label("Chạy khi cảnh báo tư thế nhẹ"))
        r_wp.addStretch()
        self.warn_pose_sw = ToggleSwitch(checked=True)
        r_wp.addWidget(self.warn_pose_sw)
        rd.addLayout(r_wp)

        btn_rst = QPushButton("Khôi phục cấu hình mặc định")
        btn_rst.setIcon(svg_icon("refresh", COLORS["text-secondary"], 13))
        btn_rst.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_rst.clicked.connect(self._reset_defaults)
        self.btn_reset_defaults = btn_rst
        rd.addWidget(btn_rst)

        body.addWidget(self.research_drawer)
        body.addStretch()
        scroll.setWidget(content)
        ilay.addWidget(scroll, 1)

        # ---- STICKY FOOTER (Single Primary CTA) ----
        footer = QFrame()
        footer.setObjectName("InspectorFooter")
        flay = QVBoxLayout(footer)
        flay.setContentsMargins(12, 10, 12, 10)
        flay.setSpacing(6)

        self.btn_run = QPushButton("Chạy thử đồ")
        self.btn_run.setObjectName("PrimaryCTA")
        self.btn_run.setIcon(svg_icon("play", COLORS["text-primary"], 14))
        self.btn_run.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_run.clicked.connect(self.run_tryon)
        flay.addWidget(self.btn_run)

        r_sub = QHBoxLayout()
        r_sub.setSpacing(6)
        self.btn_pin_a = QPushButton("Ghim Bản A")
        self.btn_pin_a.setIcon(svg_icon("pin", COLORS["text-secondary"], 13))
        self.btn_pin_a.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_pin_a.clicked.connect(self._pin_current_as_a)
        self.btn_save = QPushButton("Lưu kết quả")
        self.btn_save.setIcon(svg_icon("save", COLORS["text-secondary"], 13))
        self.btn_save.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_save.clicked.connect(lambda: self.save_current("tryon"))
        r_sub.addWidget(self.btn_pin_a)
        r_sub.addWidget(self.btn_save)
        flay.addLayout(r_sub)

        self.run_hint = QLabel("Chọn ảnh người mẫu và sản phẩm để bắt đầu")
        self.run_hint.setObjectName("HintLabel")
        self.run_hint.setWordWrap(True)
        flay.addWidget(self.run_hint)
        ilay.addWidget(footer)
        return insp

    def _build_inspect_page(self, key: str, specs: list[tuple[str, str]]) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        bar = QFrame()
        bar.setObjectName("StageHeader")
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(12, 8, 12, 8)
        bl.setSpacing(6)

        btn_pick = QPushButton("Chọn ảnh")
        btn_pick.setIcon(svg_icon("upload", size=13))
        btn_pick.clicked.connect(lambda: self.choose_image(key))
        bl.addWidget(btn_pick)

        if key == "person":
            b_cam = QPushButton("Chụp Camera")
            b_cam.setIcon(svg_icon("camera", COLORS["accent-highlight"], 13))
            b_cam.setToolTip("Mở Webcam chụp ảnh có điều kiện tư thế kiểu FaceID")
            b_cam.clicked.connect(self.open_camera_capture)
            bl.addWidget(b_cam)
            b_m = QPushButton("Nạp file Mask")
            b_m.clicked.connect(self.choose_mask_file)
            b_y = QPushButton("Dùng YOLO")
            b_y.clicked.connect(self.clear_mask_file)
            self.inspect_radius_cb = QComboBox()
            for val, lbl in RADII:
                self.inspect_radius_cb.addItem(lbl, val)
            self.inspect_radius_cb.currentIndexChanged.connect(lambda i: self._sync_combo(self.radius_cb, i))
            self.radius_cb.currentIndexChanged.connect(lambda i: self._sync_combo(self.inspect_radius_cb, i))
            b_ep = QPushButton("Sửa Khung xương & Lưu Dataset")
            b_ep.setIcon(svg_icon("pose", COLORS["accent-highlight"], 13))
            b_ep.clicked.connect(self.open_pose_editor)
            b_em = QPushButton("Sửa Mask & Lưu Dataset")
            b_em.setIcon(svg_icon("brush", COLORS["accent-highlight"], 13))
            b_em.clicked.connect(self.open_person_mask_editor)
            for w in (b_m, b_y, self.inspect_radius_cb, b_ep, b_em):
                bl.addWidget(w)
        else:
            self.inspect_prod_cb = QComboBox()
            for k, lbl in PRODUCT_METHODS:
                self.inspect_prod_cb.addItem(lbl, k)
            self.inspect_prod_cb.currentIndexChanged.connect(lambda i: self._sync_combo(self.prod_method_cb, i))
            self.prod_method_cb.currentIndexChanged.connect(lambda i: self._sync_combo(self.inspect_prod_cb, i))
            b_w = QPushButton("Weights .pt")
            b_w.clicked.connect(self.choose_product_weights)
            b_gt = QPushButton("GT / bỏ GT")
            b_gt.clicked.connect(self.choose_product_gt)
            b_em = QPushButton("Sửa Mask & Lưu Dataset")
            b_em.setIcon(svg_icon("brush", COLORS["accent-highlight"], 13))
            b_em.clicked.connect(self.open_product_mask_editor)
            for w in (self.inspect_prod_cb, b_w, b_gt, b_em):
                bl.addWidget(w)

        bl.addStretch()
        b_run = QPushButton("Phân tích")
        b_run.setObjectName("PrimaryCTA")
        b_run.setIcon(svg_icon("play", size=13))
        b_run.clicked.connect(lambda: self.run_inspect(key))
        b_save = QPushButton("Lưu kết quả")
        b_save.setIcon(svg_icon("save", size=13))
        b_save.clicked.connect(lambda: self.save_current(key))
        bl.addWidget(b_run)
        bl.addWidget(b_save)
        lay.addWidget(bar)

        info_bar = QFrame()
        info_bar.setObjectName("StageHeader")
        il = QHBoxLayout(info_bar)
        il.setContentsMargins(12, 4, 12, 4)
        info_lbl = QLabel("Chưa chọn ảnh. Kéo thả ảnh ở tab Studio hoặc bấm Chọn ảnh.")
        info_lbl.setObjectName("MonoMetric")
        il.addWidget(info_lbl, 1)
        setattr(self, f"inspect_info_{key}", info_lbl)
        lay.addWidget(info_bar)

        grid_w = QWidget()
        grid = QGridLayout(grid_w)
        grid.setContentsMargins(8, 8, 8, 8)
        grid.setSpacing(8)
        tiles: dict[str, _InspectPanel] = {}
        for idx, (name, label) in enumerate(specs):
            tile = _InspectPanel(label)
            tile.canvas.viewSynced.connect(lambda z, cx, cy, k=key, src=tile: self._broadcast_inspect_zoom(k, src, z, cx, cy))
            grid.addWidget(tile, idx // 3, idx % 3)
            tiles[name] = tile
        setattr(self, f"inspect_tiles_{key}", tiles)
        lay.addWidget(grid_w, 1)
        return page

    # ------------------------------------------------------------------ Helpers
    def _section_title(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("SectionTitle")
        return lbl

    def _field_label(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("FieldLabel")
        return lbl

    def _divider(self) -> QFrame:
        f = QFrame()
        f.setObjectName("SectionDivider")
        return f

    def _labeled_combo(self, parent_layout, label: str, items, default: str) -> QComboBox:
        r = QHBoxLayout()
        r.addWidget(self._field_label(label))
        cb = QComboBox()
        for it in items:
            cb.addItem(str(it), it)
        idx = cb.findData(default)
        if idx >= 0:
            cb.setCurrentIndex(idx)
        r.addWidget(cb, 1)
        parent_layout.addLayout(r)
        return cb

    def _sync_combo(self, target: QComboBox, idx: int):
        if target.currentIndex() != idx:
            target.blockSignals(True)
            target.setCurrentIndex(idx)
            target.blockSignals(False)

    def _wire_shortcuts(self):
        QShortcut(QKeySequence("Ctrl+Return"), self, self.run_tryon)
        QShortcut(QKeySequence("Ctrl++"), self, lambda: self.stage.step_zoom(1.25))
        QShortcut(QKeySequence("Ctrl+="), self, lambda: self.stage.step_zoom(1.25))
        QShortcut(QKeySequence("Ctrl+-"), self, lambda: self.stage.step_zoom(0.8))
        QShortcut(QKeySequence("Ctrl+0"), self, lambda: self.stage.reset_view())

    def _set_nav_active(self, idx: int):
        for i, b in enumerate(self.nav_btns):
            b.setProperty("active", "true" if i == idx else "false")
            b.style().unpolish(b)
            b.style().polish(b)

    def _switch_page(self, idx: int):
        self._set_nav_active(idx)
        self.stack.setCurrentIndex(idx)

    def _toggle_left_rail(self):
        collapsed = self.left_scroll.isVisible()
        self.left_scroll.setVisible(not collapsed)
        self.left_rail_title.setVisible(not collapsed)
        self.left_rail.setFixedWidth(44 if collapsed else 256)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        narrow = self.width() < 1120
        if hasattr(self, "brand_sub"):
            self.brand_sub.setVisible(not narrow)
        if hasattr(self, "curtain_btns") and hasattr(self, "view_seg"):
            self.curtain_btns.setVisible((not narrow) and self.view_seg.value() == "curtain")

    def _toggle_research_mode(self, on: bool):
        self.research_drawer.setVisible(on)
        self.filmstrip.setVisible(on and ("tryon" in self.results))

    def _broadcast_inspect_zoom(self, key: str, src: _InspectPanel, z: float, cx: float, cy: float):
        if self._syncing_inspect:
            return
        self._syncing_inspect = True
        try:
            tiles = getattr(self, f"inspect_tiles_{key}")
            for tile in tiles.values():
                if tile is not src and tile.raw_arr is not None:
                    tile.canvas.set_view(z, cx, cy, emit_sync=False)
        finally:
            self._syncing_inspect = False

    def _on_engine_changed(self, eng_key: str):
        is_cat = eng_key.startswith("catvton")
        self.engine_desc.setTextFormat(Qt.TextFormat.RichText)
        if eng_key == "catvton_fast":
            self.cat_steps_sp.setValue(20)
            self.engine_desc.setText('<div style="line-height: 138%;">CatVTON Full-Frame 768×1024 · 20 bước (~25s · 4.9 GB VRAM). Tối ưu độ chân thực &amp; màu sắc.</div>')
        elif eng_key == "catvton_high":
            self.cat_steps_sp.setValue(35)
            self.engine_desc.setText('<div style="line-height: 138%;">CatVTON Nét cao 768×1024 · 35 bước (~42s · 4.9 GB VRAM). Bề mặt vải mịn hơn.</div>')
        else:
            self.engine_desc.setText('<div style="line-height: 138%;">Classic DIP Baseline (~1.5s · 155 MB VRAM, chạy CPU được). Bật đủ Warp / Inpaint / Composite.</div>')

        self.remote_box.setVisible(is_cat)
        self.remote_url_edit.setEnabled(is_cat and not self.busy)
        self.btn_test_remote.setEnabled(is_cat and not self.busy)
        self.cat_frame_seg.set_enabled_all(is_cat and not self.busy)
        self.cat_steps_sp.setEnabled(is_cat and not self.busy)
        self.cat_seed_sp.setEnabled(is_cat and not self.busy)
        self.inpaint_cb.setEnabled((not is_cat) and not self.busy)
        self.comp_cb.setEnabled((not is_cat) and not self.busy)
        self._refresh_ready_state()

    def _on_remote_url_changed(self, text: str):
        url = (text or "").strip()
        if not url:
            self.remote_status_lbl.setText("Chế độ Offline Local (không gửi dữ liệu ra ngoài)")
            self.remote_status_lbl.setStyleSheet("")
            self.hw_pill.setText(self._detect_hw_label())
        else:
            self.remote_status_lbl.setText("Đã nhập URL — bấm 'Kết nối' để kiểm tra Kaggle GPU")
            self.remote_status_lbl.setStyleSheet(f"color: {COLORS['accent-highlight']};")
        self._refresh_ready_state()

    def _test_remote_worker(self):
        url = self.remote_url_edit.text().strip()
        if not url:
            self.remote_status_lbl.setText("Chế độ Offline Local (ô URL đang trống)")
            self.remote_status_lbl.setStyleSheet("")
            self.hw_pill.setText(self._detect_hw_label())
            return
        self.btn_test_remote.setEnabled(False)
        self.remote_status_lbl.setText("Đang kiểm tra kết nối tới Kaggle GPU Worker...")
        self.remote_status_lbl.setStyleSheet(f"color: {COLORS['accent-highlight']};")
        QApplication.processEvents()
        try:
            info = check_remote_catvton(url, timeout_s=10.0)
            gpu = info.get("gpu", "GPU")
            vram = info.get("vram_gb", 0)
            loaded = "đã nạp sẵn" if info.get("loaded") else "chưa nạp"
            self.remote_status_lbl.setText(f"✓ Kết nối OK · {gpu} ({vram} GB · {loaded})")
            self.remote_status_lbl.setStyleSheet(f"color: {COLORS['status-ok']};")
            self.hw_pill.setText(f"Remote · {gpu.replace('NVIDIA ', '')}")
            self.telemetry_lbl.setText(f"Đã kết nối Kaggle GPU Worker ({gpu}) — giao diện & camera giữ nguyên 100% trên máy local.")
        except Exception as e:
            self.remote_status_lbl.setText(f"✕ Lỗi kết nối: {str(e)[:90]}")
            self.remote_status_lbl.setStyleSheet(f"color: {COLORS['status-error']};")
        finally:
            self.btn_test_remote.setEnabled(not self.busy)

    def _reset_defaults(self):
        self.engine_seg.set_value("catvton_fast", emit=True)
        self.wear_seg.set_value("auto")
        self.garment_cb.setCurrentIndex(0)
        self.detail_sw.setChecked(True)
        self.cat_frame_seg.set_value("full")
        self.cat_steps_sp.setValue(20)
        self.cat_seed_sp.setValue(42)
        self.remote_url_edit.clear()
        self.warp_cb.setCurrentText("piecewise_affine")
        self.inpaint_cb.setCurrentText("skin_aware_hybrid")
        self.comp_cb.setCurrentText("edge_aware")
        self.color_cb.setCurrentText("adaptive_cielab")
        self.width_sp.setValue(1.0)
        self.length_sp.setValue(1.0)
        self.prod_method_cb.setCurrentIndex(0)
        self.radius_cb.setCurrentIndex(0)
        self.warn_pose_sw.setChecked(True)
        self._flash_button_confirm(self.btn_reset_defaults, "Đã khôi phục mặc định")
        self.telemetry_lbl.setText("Đã khôi phục toàn bộ thông số về cấu hình mặc định tối ưu.")

    def _flash_button_confirm(self, btn: QPushButton, confirmed_text: str, ms: int = 1500):
        """Confirm action in-place on the trigger control (`ui-animation` principle)."""
        if getattr(btn, "_confirm_timer", None) is not None:
            btn._confirm_timer.stop()
        else:
            btn._orig_text = btn.text()
            btn._orig_icon = btn.icon()
        btn.setText(confirmed_text)
        btn.setIcon(svg_icon("check", COLORS["status-ok"], 13))
        timer = QTimer(btn)
        timer.setSingleShot(True)

        def restore():
            btn.setText(btn._orig_text)
            btn.setIcon(btn._orig_icon)
            btn._confirm_timer = None

        timer.timeout.connect(restore)
        btn._confirm_timer = timer
        timer.start(ms)

    def _refresh_feedback_badge(self):
        c = get_feedback_counts()
        self.dataset_pill.setText(f"Dữ liệu: {c['pose']}/{c['product_seg']}/{c['person_seg']}")
        self.dataset_pill.setToolTip(
            f"Dataset tích lũy (datasets/human_feedback/):\n"
            f"- Khung xương (Pose): {c['pose']}\n- Mask sản phẩm: {c['product_seg']}\n- Mask người mẫu: {c['person_seg']}"
        )

    def _refresh_override_chips(self):
        def _mark(btn: QPushButton, active: bool):
            btn.setProperty("edited", "true" if active else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

        _mark(self.chip_pose, self.manual_pose_override is not None)
        _mark(self.chip_pmask, self.manual_person_mask is not None or self.mask_path is not None)
        _mark(self.chip_prot, self.manual_protect_mask is not None)
        _mark(self.chip_gmask, self.manual_product_mask is not None)

        active = []
        if self.manual_pose_override is not None:
            active.append("Khung xương")
        if self.manual_person_mask is not None or self.mask_path is not None:
            active.append("Mask người")
        if self.manual_product_mask is not None:
            active.append("Mask áo")
        if self.manual_protect_mask is not None:
            active.append("Vùng bảo vệ")
        if active:
            self.override_lbl.setText("Đang dùng chỉnh tay: " + ", ".join(active))
            self.btn_clear_ov.setVisible(True)
            self.btn_undo_ov.setVisible(False)
            self.override_bar.setVisible(True)
        elif self._last_cleared_overrides is not None:
            self.override_lbl.setText("Đã xóa chỉnh tay tạm thời.")
            self.btn_clear_ov.setVisible(False)
            self.btn_undo_ov.setVisible(True)
            self.override_bar.setVisible(True)
        else:
            self.override_bar.setVisible(False)

    def _clear_overrides(self):
        self._last_cleared_overrides = {
            "pose": self.manual_pose_override,
            "pmask": self.manual_person_mask,
            "gmask": self.manual_product_mask,
            "prot": self.manual_protect_mask,
            "mpath": self.mask_path,
        }
        self.manual_pose_override = None
        self.manual_person_mask = None
        self.manual_product_mask = None
        self.manual_protect_mask = None
        self.mask_path = None
        self._refresh_override_chips()

    def _undo_clear_overrides(self):
        if self._last_cleared_overrides:
            s = self._last_cleared_overrides
            self.manual_pose_override = s["pose"]
            self.manual_person_mask = s["pmask"]
            self.manual_product_mask = s["gmask"]
            self.manual_protect_mask = s["prot"]
            self.mask_path = s["mpath"]
            self._last_cleared_overrides = None
            self._refresh_override_chips()

    def _refresh_ready_state(self):
        has_p = self.paths["person"] is not None
        has_g = self.paths["product"] is not None
        ready = has_p and has_g and not self.busy
        self.btn_run.setEnabled(ready)
        self.btn_pin_a.setEnabled(("tryon" in self.results) and not self.busy)
        self.btn_save.setEnabled(("tryon" in self.results) and not self.busy)
        if self.busy:
            self.run_hint.setText("Đang xử lý ở luồng nền — giao diện vẫn phản hồi và có thể hủy bất cứ lúc nào.")
        elif not has_p and not has_g:
            self.run_hint.setText("Chọn hoặc kéo thả ảnh người mẫu và ảnh sản phẩm để bắt đầu.")
        elif not has_p:
            self.run_hint.setText("Còn thiếu ảnh người mẫu chính diện.")
        elif not has_g:
            self.run_hint.setText("Còn thiếu ảnh sản phẩm thân trên.")
        else:
            eng = self.engine_seg.value()
            eta = "~25s" if eng == "catvton_fast" else ("~42s" if eng == "catvton_high" else "~1.5s")
            self.run_hint.setText(f"Sẵn sàng chạy ({eta}) · Nhấn Ctrl+Enter để khởi chạy nhanh.")

    # ------------------------------------------------------------------ Image I/O
    def choose_image(self, key: str):
        if self.busy:
            return
        title = "Chọn ảnh người mẫu chính diện" if key == "person" else "Chọn ảnh sản phẩm thân trên"
        path, _ = QFileDialog.getOpenFileName(self, title, str(ROOT), FILE_FILTER)
        if path:
            self.load_image(key, path)

    def load_image(self, key: str, path: str):
        if self.busy:
            return
        try:
            arr, _ = read_image(path, "RGB" if key == "person" else "RGBA")
        except Exception as e:
            self._show_banner("error", f"Không đọc được tệp ảnh ({Path(path).name}): {e}")
            return
        self.paths[key] = Path(path)
        self.preview_rgb[key] = arr
        if key == "person":
            self.mask_path = None
            self.manual_pose_override = None
            self.manual_person_mask = None
            self.manual_protect_mask = None
            self.person_card.set_image(arr, Path(path).name)
            getattr(self, "inspect_tiles_person")["person"].show_arr(arr, reset_zoom=True)
            getattr(self, "inspect_info_person").setText(f"{Path(path).name} · Chế độ Male YOLO26s-seg")
        else:
            self.product_gt = None
            self.manual_product_mask = None
            self.product_card.set_image(arr, Path(path).name)
            getattr(self, "inspect_tiles_product")["product"].show_arr(arr, reset_zoom=True)
            getattr(self, "inspect_info_product").setText(f"{Path(path).name} · Sẵn sàng phân vùng")

        self._last_cleared_overrides = None
        self._refresh_override_chips()
        self.banner_frame.setVisible(False)
        self.stage.set_preview(self.preview_rgb["person"], self.preview_rgb["product"])
        self._refresh_ready_state()
        self.telemetry_lbl.setText(f"Đã nạp {Path(path).name} · Sẵn sàng phân tích hoặc chạy thử đồ.")

    def choose_mask_file(self):
        if self.busy or not self.paths["person"]:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Chọn file Mask cùng kích thước ảnh người", str(ROOT), FILE_FILTER)
        if path:
            self.mask_path = Path(path)
            self.manual_person_mask = None
            self._refresh_override_chips()
            getattr(self, "inspect_info_person").setText(f"{self.paths['person'].name} · Mask ngoài: {self.mask_path.name}")

    def clear_mask_file(self):
        self.mask_path = None
        self.manual_person_mask = None
        self._refresh_override_chips()
        if self.paths["person"]:
            getattr(self, "inspect_info_person").setText(f"{self.paths['person'].name} · Chế độ Male YOLO26s-seg")

    def choose_product_weights(self):
        p, _ = QFileDialog.getOpenFileName(self, "Chọn checkpoint Product U-Net (.pt)", str(ROOT), "PyTorch (*.pt)")
        if p:
            self.product_weights = Path(p)
            self.telemetry_lbl.setText(f"Đã chọn trọng số sản phẩm riêng: {self.product_weights.name}")

    def choose_product_gt(self):
        if self.product_gt is not None:
            self.product_gt = None
            self.telemetry_lbl.setText("Đã bỏ mask Ground Truth tham chiếu.")
            return
        p, _ = QFileDialog.getOpenFileName(self, "Chọn Mask Ground Truth tham chiếu (.png)", str(ROOT), "PNG (*.png)")
        if p:
            self.product_gt = Path(p)
            self.telemetry_lbl.setText(f"Đã chọn Ground Truth: {self.product_gt.name}")

    # ------------------------------------------------------------------ Interactive Editors
    def open_camera_capture(self):
        if self.busy:
            return
        QtCameraCaptureDialog(
            self,
            on_captured=lambda p: self.load_image("person", p),
        ).exec()

    def open_pose_editor(self):
        if self.busy:
            return
        if not self.paths["person"]:
            QMessageBox.information(self, "Chưa có ảnh người mẫu", "Hãy chọn ảnh người mẫu trước khi chỉnh sửa khung xương.")
            return
        rgb, _ = read_image(self.paths["person"], "RGB")
        if self.manual_pose_override is not None:
            init_pose = self.manual_pose_override
        else:
            self.telemetry_lbl.setText("Đang trích xuất khung xương khởi tạo bằng YOLO26n-pose...")
            QApplication.processEvents()
            init_pose = pose_model.predict(np.ascontiguousarray(rgb[:, :, ::-1]))

        def on_apply(new_pose):
            self.manual_pose_override = new_pose
            self._last_cleared_overrides = None
            self.banner_frame.setVisible(False)
            self._refresh_override_chips()
            self.telemetry_lbl.setText("Đã áp dụng khung xương chỉnh tay · Nhấn Chạy thử đồ để áp dụng.")

        def on_save(new_pose):
            info = save_pose_feedback(self.paths["person"], new_pose)
            self._refresh_feedback_badge()
            return info

        QtPoseEditorDialog(self, rgb, init_pose, on_apply=on_apply, on_save_dataset=on_save).exec()

    def open_person_mask_editor(self):
        if self.busy:
            return
        if not self.paths["person"]:
            QMessageBox.information(self, "Chưa có ảnh người mẫu", "Hãy chọn ảnh người mẫu trước khi chỉnh sửa mask.")
            return
        rgb, _ = read_image(self.paths["person"], "RGB")
        if self.manual_person_mask is not None and self.manual_person_mask.shape == rgb.shape[:2]:
            init_mask = self.manual_person_mask
        elif "person" in self.results:
            init_mask = self.results["person"].images["refined"] > 0
        else:
            self.telemetry_lbl.setText("Đang tách mask khởi tạo bằng Male YOLO26s-seg...")
            QApplication.processEvents()
            res = analyze_person(self.paths["person"], self.radius_cb.currentData(), self.mask_path)
            self.results["person"] = res
            init_mask = res.images["refined"] > 0

        def on_apply(new_mask):
            self.manual_person_mask = new_mask
            self.mask_path = None
            self._last_cleared_overrides = None
            self._refresh_override_chips()
            self.telemetry_lbl.setText("Đã áp dụng Mask áo người mẫu chỉnh tay.")

        def on_save(new_mask, notes):
            info = save_person_mask_feedback(self.paths["person"], new_mask, notes=notes)
            self._refresh_feedback_badge()
            return info

        QtMaskEditorDialog(
            self, "Chỉnh sửa Mask Áo Người Mẫu & Lưu YOLO-Seg", rgb, init_mask,
            on_apply=on_apply, on_save_dataset=on_save, overlay_rgb=(34, 197, 94),
        ).exec()

    def open_product_mask_editor(self):
        if self.busy:
            return
        if not self.paths["product"]:
            QMessageBox.information(self, "Chưa có ảnh sản phẩm", "Hãy chọn ảnh sản phẩm trước khi chỉnh sửa mask.")
            return
        rgba, _ = read_image(self.paths["product"], "RGBA")
        rgb = np.ascontiguousarray(rgba[:, :, :3])
        if self.manual_product_mask is not None and self.manual_product_mask.shape == rgb.shape[:2]:
            init_mask = self.manual_product_mask
        elif "product" in self.results:
            init_mask = self.results["product"].images["mask"] > 0
        else:
            self.telemetry_lbl.setText("Đang tách mask sản phẩm khởi tạo...")
            QApplication.processEvents()
            mk = self.prod_method_cb.currentData()
            res = analyze_product(self.paths["product"], mk, self.product_weights, self.product_gt, refine_unet=(mk in ("unet", "hybrid")))
            self.results["product"] = res
            init_mask = res.images["mask"] > 0

        def on_apply(new_mask):
            self.manual_product_mask = new_mask
            self._last_cleared_overrides = None
            self._refresh_override_chips()
            self.telemetry_lbl.setText("Đã áp dụng Mask sản phẩm chỉnh tay.")

        def on_save(new_mask, notes):
            cat = self.garment_cb.currentData() or "unclassified"
            info = save_product_mask_feedback(self.paths["product"], new_mask, category=cat, notes=notes)
            self._refresh_feedback_badge()
            return info

        QtMaskEditorDialog(
            self, "Chỉnh sửa Mask Sản Phẩm & Lưu Dataset U-Net", rgb, init_mask,
            on_apply=on_apply, on_save_dataset=on_save, overlay_rgb=(56, 189, 248),
        ).exec()

    def open_protect_mask_editor(self):
        if self.busy:
            return
        if not self.paths["person"]:
            QMessageBox.information(self, "Chưa có ảnh người mẫu", "Hãy chọn ảnh người mẫu trước khi vẽ vùng bảo vệ.")
            return
        rgb, _ = read_image(self.paths["person"], "RGB")
        init_mask = self.manual_protect_mask if (self.manual_protect_mask is not None and self.manual_protect_mask.shape == rgb.shape[:2]) else np.zeros(rgb.shape[:2], dtype=bool)

        def on_apply(new_mask):
            self.manual_protect_mask = new_mask if new_mask.any() else None
            self._last_cleared_overrides = None
            self._refresh_override_chips()
            self.telemetry_lbl.setText("Đã cập nhật vùng bảo vệ thủ công (khóa cứng pixel gốc diff=0).")

        QtMaskEditorDialog(
            self, "Vẽ Vùng Bảo Vệ Thủ Công (Tóc, Đồng hồ, Dây chuyền, Tay...)", rgb, init_mask,
            on_apply=on_apply, on_save_dataset=None, overlay_rgb=(245, 158, 11),
        ).exec()

    # ------------------------------------------------------------------ Stage Views & Compare A/B
    def _on_stage_view_changed(self, view_mode: str):
        self.curtain_btns.setVisible(view_mode == "curtain" and self.width() >= 1120)
        self.ab_btns.setVisible(view_mode == "ab")
        self.ab_table.setVisible(view_mode == "ab")
        if "tryon" not in self.results:
            return
        res = self.results["tryon"]
        if view_mode == "curtain":
            self.stage.set_curtain(res.images["person"], res.images["result"], reset_zoom=False)
        elif view_mode == "single":
            self.stage.set_single(res.images.get(self._active_film_key, res.images["result"]), caption=self._active_film_key, reset_zoom=False)
        elif view_mode == "ab":
            a_img = self.pinned_a.images["result"] if self.pinned_a is not None else None
            self.stage.set_ab(a_img, res.images["result"], reset_zoom=False)
            self._update_ab_table()

    def _select_film_layer(self, key: str, label: str):
        if "tryon" not in self.results:
            return
        self._active_film_key = key
        self.view_seg.set_value("single", emit=False)
        self.curtain_btns.setVisible(False)
        self.ab_btns.setVisible(False)
        self.ab_table.setVisible(False)
        self.stage.set_single(self.results["tryon"].images[key], caption=label, reset_zoom=False)

    def _open_stage_lightbox(self):
        if "tryon" in self.results:
            arr = self.results["tryon"].images.get(self._active_film_key, self.results["tryon"].images["result"])
            QtLightboxDialog(self, "Kết quả Thử đồ", arr).exec()

    def _pin_current_as_a(self):
        if "tryon" not in self.results:
            return
        self.pinned_a = self.results["tryon"]
        self._update_ab_table()
        if self.view_seg.value() == "ab":
            self.stage.set_ab(self.pinned_a.images["result"], self.results["tryon"].images["result"])
        self._flash_button_confirm(self.btn_pin_a, "Đã ghim A")
        self.telemetry_lbl.setText("Đã ghim kết quả hiện tại làm Bản A · Đổi tham số và chạy lại để so sánh song song ở chế độ A/B.")

    def _swap_ab(self):
        if self.pinned_a is None or "tryon" not in self.results:
            return
        cur = self.results["tryon"]
        self.results["tryon"] = self.pinned_a
        self.pinned_a = cur
        self._on_stage_view_changed("ab")

    def _export_ab_image(self):
        if self.pinned_a is None or "tryon" not in self.results:
            QMessageBox.information(self, "Chưa đủ 2 bản", "Hãy ghim Bản A rồi chạy thêm Bản B trước khi xuất ảnh so sánh.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Xuất ảnh ghép So sánh A vs B", str(ROOT / "compare_ab.png"), "PNG (*.png)")
        if not path:
            return
        b_res = self.results["tryon"]
        imgs = [b_res.images["person"], self.pinned_a.images["result"], b_res.images["result"]]
        th = imgs[0].shape[0]
        parts = []
        for arr in imgs:
            h, w = arr.shape[:2]
            nw = max(1, int(round(w * th / h)))
            parts.append(np.asarray(Image.fromarray(arr).resize((nw, th), Image.Resampling.LANCZOS)))
        Image.fromarray(np.concatenate(parts, axis=1)).save(path)
        self.telemetry_lbl.setText(f"Đã xuất ảnh so sánh [Gốc | Bản A | Bản B]: {Path(path).name}")

    def _update_ab_table(self):
        def fmt(res):
            if res is None:
                return ("—", "—", "—", "—", "—")
            ac = res.meta.get("applied_config", {})
            eng = (
                f"CatVTON({ac.get('catvton_steps')}st, {'Full' if ac.get('catvton_full_frame') else 'ROI'})"
                if ac.get("tryon_engine") == "catvton"
                else f"ClassicDIP({ac.get('warp_method')}/{ac.get('inpaint_method')}/{ac.get('composite_method')})"
            )
            col = f"{ac.get('color_preserve_method')} | Logo:{'ON' if ac.get('preserve_logo_detail') else 'OFF'} | SP:{ac.get('product_method')}"
            mode = f"{ac.get('wear_mode_effective')} / {ac.get('garment_type_effective')} | W={ac.get('width_scale',1):.2f} L={ac.get('length_scale',1):.2f}"
            cm = res.meta.get("composite_meta", {})
            de = cm.get("garment_delta_e_ab", cm.get("color_preservation", {}).get("delta_e_after", "—"))
            qual = f"ΔE={de} | ProtDiff={cm.get('protected_max_abs_diff', '—')} | Fit={res.visual_fit.get('visual_fit_score',0)}/100"
            perf = f"{res.timing_s.get('total', 0):.2f}s | {res.meta.get('vram_mb', 0):.0f} MB VRAM"
            return (eng, col, mode, qual, perf)

        fa, fb = fmt(self.pinned_a), fmt(self.results.get("tryon"))
        rows = [
            f"{'Tiêu chí':<14} | {'Bản A (Đã ghim)':<52} | {'Bản B (Mới nhất)':<52}",
            "-" * 124,
            f"{'Engine':<14} | {fa[0]:<52} | {fb[0]:<52}",
            f"{'Màu / Logo':<14} | {fa[1]:<52} | {fb[1]:<52}",
            f"{'Chế độ / Phom':<14} | {fa[2]:<52} | {fb[2]:<52}",
            f"{'Chất lượng':<14} | {fa[3]:<52} | {fb[3]:<52}",
            f"{'Hiệu năng':<14} | {fa[4]:<52} | {fb[4]:<52}",
        ]
        self.ab_table.setPlainText("\n".join(rows))

    # ------------------------------------------------------------------ Async Execution
    def _set_busy(self, busy: bool):
        self.busy = busy
        self.progress_panel.setVisible(busy)
        self.engine_seg.set_enabled_all(not busy)
        self.wear_seg.set_enabled_all(not busy)
        self.garment_cb.setEnabled(not busy)
        self.detail_sw.setEnabled(not busy)
        self.warp_cb.setEnabled(not busy)
        self.color_cb.setEnabled(not busy)
        self.width_sp.setEnabled(not busy)
        self.length_sp.setEnabled(not busy)
        self.prod_method_cb.setEnabled(not busy)
        self.radius_cb.setEnabled(not busy)
        self.warn_pose_sw.setEnabled(not busy)
        self.person_card.pick_btn.setEnabled(not busy)
        self.btn_cam_capture.setEnabled(not busy)
        self.product_card.pick_btn.setEnabled(not busy)
        if not busy:
            self._elapsed_timer.stop()
            self._on_engine_changed(self.engine_seg.value())
        else:
            self.remote_url_edit.setEnabled(False)
            self.btn_test_remote.setEnabled(False)
            self.cat_frame_seg.set_enabled_all(False)
            self.cat_steps_sp.setEnabled(False)
            self.cat_seed_sp.setEnabled(False)
            self.inpaint_cb.setEnabled(False)
            self.comp_cb.setEnabled(False)
            self._run_t0 = perf_counter()
            self._elapsed_timer.start()
        self._refresh_ready_state()

    def _tick_elapsed(self):
        dt = int(perf_counter() - self._run_t0)
        mm, ss = divmod(dt, 60)
        eng = self.engine_seg.value()
        eta = "/~25s" if eng == "catvton_fast" else ("/~42s" if eng == "catvton_high" else "/~1.5s")
        self.prog_clock.setText(f"{mm:02d}:{ss:02d} {eta}")
        # Subtle breathing cyan activity dot while running
        self._pulse_phase = (self._pulse_phase + 1) % 4
        dot_col = COLORS["accent-highlight"] if self._pulse_phase in (0, 1) else COLORS["accent-primary"]
        self.prog_dot.setStyleSheet(f"background-color: {dot_col}; border-radius: 4px;")

    def _start_worker(self, key: str, fn):
        self._set_busy(True)
        self.prog_bar.setValue(3)
        self.prog_msg.setText("Đang khởi chạy pipeline offline...")
        self.banner_frame.setVisible(False)

        self._thread = QThread(self)
        self._worker = _TaskWorker(key, fn)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.finished.connect(self._cleanup_thread)
        self._thread.start()

    def _cleanup_thread(self):
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None
        if self._thread is not None:
            self._thread.deleteLater()
            self._thread = None

    def _on_progress(self, pct: int, msg: str):
        target = max(0, min(100, int(pct)))
        self._prog_anim.stop()
        self._prog_anim.setStartValue(self.prog_bar.value())
        self._prog_anim.setEndValue(target)
        self._prog_anim.start()
        self.prog_msg.setText(msg)

    def cancel_task(self):
        if self.busy:
            self.controller.request_cancel()
            self.prog_msg.setText("Đang dừng an toàn sau bước hiện tại...")
            self.btn_cancel.setEnabled(False)

    def _load_person_mask_override(self):
        if self.manual_person_mask is not None:
            return self.manual_person_mask
        if self.mask_path is not None and self.mask_path.is_file():
            m, _ = read_image(self.mask_path, "L")
            return m > 127
        return None

    def run_tryon(self):
        if self.busy or not self.paths["person"] or not self.paths["product"]:
            return
        eng_key = self.engine_seg.value()
        eng_name = "classic_dip" if eng_key == "classic_dip" else "catvton"
        cat_q = "high" if eng_key == "catvton_high" else "fast"
        cfg = TryOnConfig(
            tryon_engine=eng_name,
            catvton_quality=cat_q,
            catvton_full_frame=(self.cat_frame_seg.value() == "full"),
            catvton_steps=int(self.cat_steps_sp.value()),
            catvton_seed=int(self.cat_seed_sp.value()),
            catvton_remote_url=(self.remote_url_edit.text().strip() or None),
            color_preserve_method=self.color_cb.currentData(),
            preserve_logo_detail=bool(self.detail_sw.isChecked()),
            product_method=self.prod_method_cb.currentData(),
            product_weights=self.product_weights,
            wear_mode=self.wear_seg.value(),
            garment_type=self.garment_cb.currentData(),
            warp_method=self.warp_cb.currentData(),
            inpaint_method=self.inpaint_cb.currentData(),
            composite_method=self.comp_cb.currentData(),
            width_scale=float(self.width_sp.value()),
            length_scale=float(self.length_sp.value()),
            person_radius=int(self.radius_cb.currentData()),
            allow_warning_pose=bool(self.warn_pose_sw.isChecked()),
        )
        p_path, g_path = self.paths["person"], self.paths["product"]
        p_mask_ov = self._load_person_mask_override()
        pose_ov = self.manual_pose_override
        prod_mask_ov = self.manual_product_mask
        prot_ov = self.manual_protect_mask
        self.btn_cancel.setEnabled(True)

        def job(emit_prog):
            return self.controller.run(
                p_path, g_path, config=cfg, progress_cb=emit_prog,
                user_protect_mask=prot_ov, person_mask_override=p_mask_ov,
                pose_override=pose_ov, product_mask_override=prod_mask_ov,
            )

        self._start_worker("tryon", job)

    def run_inspect(self, key: str):
        if self.busy:
            return
        path = self.paths[key]
        if not path:
            QMessageBox.information(self, "Chưa chọn ảnh", "Hãy chọn ảnh trước khi nhấn Phân tích.")
            return
        rad = int(self.radius_cb.currentData())
        mask = self.mask_path
        method = self.prod_method_cb.currentData()
        weights, gt = self.product_weights, self.product_gt
        self.btn_cancel.setEnabled(False)

        def job(emit_prog):
            emit_prog(30, f"Đang phân tích ảnh {'người mẫu' if key == 'person' else 'sản phẩm'}...")
            if key == "person":
                return analyze_person(path, rad, mask)
            return analyze_product(path, method, weights, gt, refine_unet=(method in ("unet", "hybrid")))

        self._start_worker(key, job)

    def _on_finished(self, key: str, res):
        self._set_busy(False)
        self.results[key] = res
        if key == "tryon":
            self._active_film_key = "result"
            self._populate_filmstrip(res)
            self.filmstrip.setVisible(self.research_sw.isChecked())
            self._on_stage_view_changed(self.view_seg.value())
            self._update_ab_table()

            ac = res.meta.get("applied_config", {})
            cm = res.meta.get("composite_meta", {})
            de = cm.get("garment_delta_e_ab", cm.get("color_preservation", {}).get("delta_e_after", "—"))
            eng_txt = (
                f"CatVTON{'-Kaggle' if ac.get('catvton_remote_url') else ''}({'Full' if ac.get('catvton_full_frame') else 'ROI'}, {ac.get('catvton_steps')}st)"
                if ac.get("tryon_engine") == "catvton"
                else f"ClassicDIP({ac.get('warp_method')}/{ac.get('composite_method')})"
            )
            ov = [k for k, v in ac.get("overrides", {}).items() if v]
            ov_s = f" · Tay:{','.join(ov)}" if ov else ""
            self.telemetry_lbl.setText(
                f"{eng_txt} · {ac.get('wear_mode_effective').upper()}/{ac.get('garment_type_effective')} · "
                f"SP:{ac.get('product_method')} · Màu:{ac.get('color_preserve_method')} · ΔE {de} · "
                f"{res.timing_s['total']:.2f}s · {res.meta['vram_mb']:.0f}MB VRAM{ov_s}"
            )
            fit = res.visual_fit
            self.fit_pill.setText(f"Fit {fit['visual_fit_score']}/100 · {fit['verdict']}")
            self.fit_pill.setToolTip("Điểm hài hòa trực quan ảnh ghép 2D — không khẳng định size vật lý S/M/L/XL.")
            self.fit_pill.setVisible(True)

            raw_warns = list(res.meta.get("warnings", []))
            prod_q = res.meta.get("product_meta", {}).get("quality_score")
            # Do not flash an alarming yellow banner for clean automatic Hybrid fallbacks (Q >= 0.85)
            actionable = [
                w for w in raw_warns
                if not ("Đã kích hoạt dự phòng Hybrid" in w and prod_q is not None and float(prod_q) >= 0.85)
            ]
            if actionable:
                w_joined = "; ".join(actionable[:2])
                is_prod_warn = ("Hybrid" in w_joined or "U-Net" in w_joined or "mask" in w_joined.lower())
                self._show_banner("warn", w_joined, context="product" if is_prod_warn else "pose")
            return

        # Inspection page finished
        tiles = getattr(self, f"inspect_tiles_{key}")
        for name, tile in tiles.items():
            if name in res.images:
                tile.show_arr(res.images[name], reset_zoom=True)
        m = res.meta
        if key == "person":
            conf = "—" if m["confidence"] is None else f"{m['confidence']:.3f}"
            txt = f"{Path(m['input']).name} · {m['source']} · {m['device']} · Conf {conf} · {m['refinement_backend']} (R={m['radius_used']}) · {m['seconds']:.2f}s"
        else:
            txt = f"{Path(m['input']).name} · {m['method']} · Diện tích {100 * m['area_fraction']:.1f}% · {m['seconds']:.2f}s"
            if m.get("quality_score") is not None:
                txt += f" · Q={m['quality_score']:.2f}"
            if m.get("reference_metrics"):
                q = m["reference_metrics"]
                txt += f" · IoU {q['iou']:.1%} · Dice {q['dice']:.1%} · BF1 {q['boundary_f1']:.1%}"
        getattr(self, f"inspect_info_{key}").setText(txt)

    def _on_failed(self, key: str, msg: str, err_type: str):
        self._set_busy(False)
        if err_type == "InterruptedError":
            self.telemetry_lbl.setText(msg)
            return
        kind = "warn" if "Cảnh báo tư thế" in msg else "error"
        self._show_banner(kind, msg)
        self.telemetry_lbl.setText(f"Tác vụ dừng do điều kiện đầu vào: {msg[:95]}")

    def _show_banner(self, kind: str, message: str, context: str = "pose"):
        import html
        self.banner_lbl.setObjectName("StatusWarn" if kind == "warn" else "StatusErr")
        prefix = "Lưu ý: " if kind == "warn" else "Lỗi đầu vào: "
        safe_msg = html.escape(message)
        self.banner_lbl.setText(f'<div style="line-height: 140%;"><b>{prefix}</b>{safe_msg}</div>')
        self.banner_lbl.style().unpolish(self.banner_lbl)
        self.banner_lbl.style().polish(self.banner_lbl)
        # Match recovery buttons to the actual issue context (pose vs product mask)
        try:
            self.banner_btn_fix.clicked.disconnect()
            self.banner_btn_alt.clicked.disconnect()
        except Exception:
            pass
        if context == "product":
            self.banner_btn_fix.setText("Sửa Mask áo")
            self.banner_btn_fix.setIcon(svg_icon("brush", COLORS["text-primary"], 13))
            self.banner_btn_fix.clicked.connect(self.open_product_mask_editor)
            self.banner_btn_alt.setText("Chọn áo khác")
            self.banner_btn_alt.clicked.connect(lambda: self.choose_image("product"))
        else:
            self.banner_btn_fix.setText("Sửa khung xương")
            self.banner_btn_fix.setIcon(svg_icon("pose", COLORS["text-primary"], 13))
            self.banner_btn_fix.clicked.connect(self.open_pose_editor)
            self.banner_btn_alt.setText("Chọn ảnh khác")
            self.banner_btn_alt.clicked.connect(lambda: self.choose_image("person"))
        self.banner_frame.setVisible(True)

    def _populate_filmstrip(self, res):
        for key, btn in self.film_buttons.items():
            if key in res.images:
                pix = np_to_qpixmap(res.images[key]).scaled(68, 62, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                btn.setIcon(pix)
                btn.setIconSize(QSize(68, 62))

    def save_current(self, key: str):
        if self.busy or key not in self.results:
            return
        directory = QFileDialog.getExistingDirectory(self, "Chọn thư mục lưu kết quả", str(ROOT))
        if not directory:
            return
        try:
            saved = TryOnController.save(self.results[key], directory, "tryon") if key == "tryon" else save_result(self.results[key], directory, key)
            self.telemetry_lbl.setText(f"Đã lưu kết quả tại: {saved}")
        except Exception as e:
            QMessageBox.critical(self, "Lỗi khi lưu", str(e))

    def closeEvent(self, event):
        if self.busy:
            ans = QMessageBox.question(
                self, "Đang xử lý",
                "Đang chạy tiến trình thử đồ. Bạn có muốn dừng an toàn và thoát ứng dụng?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.controller.request_cancel()
            if self._thread is not None and self._thread.isRunning():
                self._thread.wait(3000)
        event.accept()


def launch_app():
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setPalette(build_dark_palette())
    app.setFont(ui_font(12))
    app.setStyleSheet(build_qss())
    win = FitqkmMainWindow()
    win.show()
    return app.exec()
