"""FITQKM Design System Token Loader, QSS Theme Builder, Vector SVG Icon Factory, and Image Helpers.

Reads design-system/fitqkm/tokens.json directly so colors, spacing, radius, and typography
stay 100% synchronized with MASTER.md (Dark Graphite Precision Tool + Ice Cyan Accent).
"""
from pathlib import Path
import json
import numpy as np
from PySide6.QtCore import Qt, QByteArray
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QImage, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer

ROOT = Path(__file__).resolve().parents[2]
TOKENS_PATH = ROOT / "design-system" / "fitqkm" / "tokens.json"

DEFAULT_COLORS = {
    "bg-canvas": "#0E1013",
    "bg-chrome": "#13161B",
    "bg-panel": "#1A1E25",
    "bg-elevated": "#222731",
    "border-hairline": "#2A303C",
    "border-strong": "#394150",
    "text-primary": "#F1F5F9",
    "text-secondary": "#A8B2C1",
    "text-muted": "#8994A4",
    "accent-primary": "#0369A1",
    "accent-hover": "#0272AE",
    "accent-active": "#075985",
    "accent-highlight": "#38BDF8",
    "status-ok": "#22C55E",
    "status-warn": "#F59E0B",
    "status-error": "#EF4444",
}


def load_semantic_colors() -> dict[str, str]:
    """Resolve semantic color tokens from design-system/fitqkm/tokens.json."""
    colors = dict(DEFAULT_COLORS)
    if not TOKENS_PATH.is_file():
        return colors
    try:
        raw = json.loads(TOKENS_PATH.read_text(encoding="utf-8"))
        prim = raw.get("primitive", {}).get("color", {})
        sem = raw.get("semantic", {}).get("color", {})
        for k, meta in sem.items():
            val = meta.get("$value", "")
            if isinstance(val, str) and val.startswith("{primitive.color.") and val.endswith("}"):
                pkey = val[len("{primitive.color."):-1]
                resolved = prim.get(pkey, {}).get("$value")
                if resolved:
                    colors[k] = resolved
            elif isinstance(val, str) and val.startswith("#"):
                colors[k] = val
    except Exception:
        pass
    return colors


COLORS = load_semantic_colors()

# Clean 1.5px stroke monochrome SVG icons (Lucide-inspired — zero emoji icons!)
_SVG_PATHS = {
    "upload": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/>',
    "person": '<path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>',
    "shirt": '<path d="M20.38 3.46 16 2a4 4 0 0 1-8 0L3.62 3.46a2 2 0 0 0-1.34 2.23l.58 3.47a1 1 0 0 0 .99.84H6v10c0 1.1.9 2 2 2h8a2 2 0 0 0 2-2V10h2.15a1 1 0 0 0 .99-.84l.58-3.47a2 2 0 0 0-1.34-2.23z"/>',
    "play": '<polygon points="6 3 20 12 6 21 6 3"/>',
    "stop": '<rect x="5" y="5" width="14" height="14" rx="2"/>',
    "pin": '<path d="M12 17v5"/><path d="M9 10.76a2 2 0 0 1-1.11 1.79l-1.78.9A2 2 0 0 0 5 15.24V16a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-.76a2 2 0 0 0-1.11-1.79l-1.78-.9A2 2 0 0 1 15 10.76V7a1 1 0 0 1 1-1 2 2 0 0 0 0-4H8a2 2 0 0 0 0 4 1 1 0 0 1 1 1z"/>',
    "save": '<path d="M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v11a2 2 0 0 1-2 2z"/><polyline points="17 21 17 13 7 13 7 21"/><polyline points="7 3 7 8 15 8"/>',
    "zoom-in": '<circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/><line x1="11" y1="8" x2="11" y2="14"/><line x1="8" y1="11" x2="14" y2="11"/>',
    "zoom-out": '<circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/><line x1="8" y1="11" x2="14" y2="11"/>',
    "maximize": '<polyline points="15 3 21 3 21 9"/><polyline points="9 21 3 21 3 15"/><line x1="21" y1="3" x2="14" y2="10"/><line x1="3" y1="21" x2="10" y2="14"/>',
    "fit": '<path d="M8 3H5a2 2 0 0 0-2 2v3"/><path d="M21 8V5a2 2 0 0 0-2-2h-3"/><path d="M3 16v3a2 2 0 0 0 2 2h3"/><path d="M16 21h3a2 2 0 0 0 2-2v-3"/>',
    "split": '<rect x="3" y="3" width="18" height="18" rx="2"/><line x1="12" y1="3" x2="12" y2="21"/>',
    "pose": '<circle cx="12" cy="4" r="2"/><path d="M12 6v6"/><path d="M6 9l6 1 6-1"/><path d="M12 12l-4 8"/><path d="M12 12l4 8"/>',
    "brush": '<path d="m9.06 11.9 8.07-8.06a2.85 2.85 0 1 1 4.03 4.03l-8.06 8.08"/><path d="M7.07 14.94c-1.66 0-3 1.35-3 3.02 0 1.33-2.5 1.52-2 2.02 1.08 1.1 2.49 2.02 4 2.02 2.2 0 4-1.8 4-4.04a3.01 3.01 0 0 0-3-3.02z"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
    "refresh": '<polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/>',
    "undo": '<path d="M3 7v6h6"/><path d="M21 17a9 9 0 0 0-9-9 9 9 0 0 0-6 2.3L3 13"/>',
    "check": '<polyline points="20 6 9 17 4 12"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
    "x-circle": '<circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/>',
    "flask": '<path d="M10 2v7.527a2 2 0 0 1-.211.896L4.72 20.55a1 1 0 0 0 .9 1.45h12.76a1 1 0 0 0 .9-1.45l-5.069-10.127A2 2 0 0 1 14 9.527V2"/><path d="M8.5 2h7"/><path d="M7 16h10"/>',
    "sidebar": '<rect x="3" y="3" width="18" height="18" rx="2"/><line x1="9" y1="3" x2="9" y2="21"/>',
    "swap": '<polyline points="17 1 21 5 17 9"/><path d="M3 11V9a4 4 0 0 1 4-4h14"/><polyline points="7 23 3 19 7 15"/><path d="M21 13v2a4 4 0 0 1-4 4H3"/>',
    "trash": '<polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/>',
    "camera": '<path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3z"/><circle cx="12" cy="13" r="3"/>',
}


def svg_icon(name: str, color: str | None = None, size: int = 15) -> QIcon:
    """Create a crisp HiDPI QIcon from inline Lucide-style SVG path data."""
    col = color or COLORS["text-primary"]
    body = _SVG_PATHS.get(name, _SVG_PATHS["check"])
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{col}" stroke-width="1.75" '
        f'stroke-linecap="round" stroke-linejoin="round">{body}</svg>'
    ).encode("utf-8")
    renderer = QSvgRenderer(QByteArray(svg))
    pix = QPixmap(size * 2, size * 2)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    renderer.render(painter)
    painter.end()
    pix.setDevicePixelRatio(2.0)
    return QIcon(pix)


_FONTS_LOADED = False


def install_offline_fonts():
    """Ensure crisp Vietnamese-capable system fonts are registered (works in both Windows & offscreen Qt)."""
    global _FONTS_LOADED
    if _FONTS_LOADED:
        return
    _FONTS_LOADED = True
    win_fonts = Path("C:/Windows/Fonts")
    for fname in ("segoeui.ttf", "segoeuib.ttf", "seguisb.ttf", "consola.ttf", "consolab.ttf"):
        fp = win_fonts / fname
        if fp.is_file():
            QFontDatabase.addApplicationFont(str(fp))


def build_dark_palette(c: dict[str, str] | None = None) -> QPalette:
    """Global dark graphite QPalette so QScrollArea viewports, menus, and dialogs never flash white."""
    c = c or COLORS
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor(c["bg-chrome"]))
    pal.setColor(QPalette.ColorRole.WindowText, QColor(c["text-primary"]))
    pal.setColor(QPalette.ColorRole.Base, QColor(c["bg-elevated"]))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor(c["bg-panel"]))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor(c["bg-elevated"]))
    pal.setColor(QPalette.ColorRole.ToolTipText, QColor(c["text-primary"]))
    pal.setColor(QPalette.ColorRole.Text, QColor(c["text-primary"]))
    pal.setColor(QPalette.ColorRole.Button, QColor(c["bg-elevated"]))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor(c["text-primary"]))
    pal.setColor(QPalette.ColorRole.BrightText, QColor(c["text-primary"]))
    pal.setColor(QPalette.ColorRole.Highlight, QColor(c["accent-primary"]))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor(c["text-primary"]))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, QColor(c["text-muted"]))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(c["text-muted"]))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor(c["text-muted"]))
    return pal


def ui_font(size: int = 12, bold: bool = False) -> QFont:
    install_offline_fonts()
    f = QFont("Segoe UI")
    f.setFamilies(["Segoe UI", "Inter", "Segoe UI Variable Text", "sans-serif"])
    f.setPixelSize(size)
    f.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
    return f


def mono_font(size: int = 11, bold: bool = False) -> QFont:
    install_offline_fonts()
    f = QFont("Consolas")
    f.setFamilies(["Consolas", "Cascadia Mono", "JetBrains Mono", "monospace"])
    f.setPixelSize(size)
    f.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
    return f


def np_to_qimage(arr: np.ndarray) -> QImage:
    """Safely convert RGB/RGBA/Grayscale NumPy uint8 array to an owned QImage."""
    a = np.ascontiguousarray(arr)
    if a.ndim == 2:
        h, w = a.shape
        return QImage(a.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
    h, w, ch = a.shape
    if ch == 4:
        return QImage(a.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
    return QImage(a.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()


def np_to_qpixmap(arr: np.ndarray) -> QPixmap:
    return QPixmap.fromImage(np_to_qimage(arr))


def build_qss(c: dict[str, str] | None = None) -> str:
    """Build precision dark graphite QSS stylesheet strictly from semantic tokens."""
    c = c or COLORS
    return f"""
    QMainWindow, QDialog {{
        background-color: {c['bg-chrome']};
        color: {c['text-primary']};
        font-family: "Segoe UI", "Inter", sans-serif;
        font-size: 12px;
    }}
    QWidget {{
        color: {c['text-primary']};
        font-family: "Segoe UI", "Inter", sans-serif;
        font-size: 12px;
    }}
    QWidget#ScrollBody {{
        background-color: {c['bg-chrome']};
    }}
    QScrollArea, QScrollArea > QWidget, QScrollArea > QWidget > QWidget {{
        background-color: {c['bg-chrome']};
        border: none;
    }}
    QFrame#TopBar {{
        background-color: {c['bg-chrome']};
        border-bottom: 1px solid {c['border-hairline']};
    }}
    QFrame#LeftRail {{
        background-color: {c['bg-chrome']};
        border-right: 1px solid {c['border-hairline']};
    }}
    QFrame#RightInspector {{
        background-color: {c['bg-chrome']};
        border-left: 1px solid {c['border-hairline']};
    }}
    QFrame#StageHeader, QFrame#TelemetryBar {{
        background-color: {c['bg-chrome']};
        border-bottom: 1px solid {c['border-hairline']};
    }}
    QFrame#TelemetryBar {{
        border-bottom: none;
        border-top: 1px solid {c['border-hairline']};
    }}
    QFrame#FilmstripBar {{
        background-color: {c['bg-panel']};
        border-top: 1px solid {c['border-hairline']};
    }}
    QFrame#InspectorFooter {{
        background-color: {c['bg-chrome']};
        border-top: 1px solid {c['border-hairline']};
    }}
    QFrame#PanelCard {{
        background-color: {c['bg-panel']};
        border: 1px solid {c['border-hairline']};
        border-radius: 8px;
    }}
    QFrame#DropCard {{
        background-color: {c['bg-panel']};
        border: 1px solid {c['border-hairline']};
        border-radius: 8px;
    }}
    QFrame#DropCard[dragActive="true"] {{
        border: 1px solid {c['accent-highlight']};
        background-color: {c['bg-elevated']};
    }}
    QFrame#SectionDivider {{
        background-color: {c['border-hairline']};
        max-height: 1px;
        min-height: 1px;
    }}
    QFrame#SegmentedTrack {{
        background-color: {c['bg-canvas']};
        border: 1px solid {c['border-hairline']};
        border-radius: 6px;
    }}
    QPushButton#SegItem {{
        background-color: transparent;
        color: {c['text-secondary']};
        border: 1px solid transparent;
        border-radius: 5px;
        padding: 4px 8px;
        font-size: 11px;
        font-weight: 500;
    }}
    QPushButton#SegItem:hover {{
        color: {c['text-primary']};
        background-color: rgba(255, 255, 255, 0.04);
    }}
    QPushButton#SegItem[active="true"] {{
        background-color: {c['bg-elevated']};
        color: {c['text-primary']};
        border: 1px solid {c['accent-highlight']};
        font-weight: 600;
    }}
    QPushButton#SegItem:disabled {{
        color: {c['text-muted']};
    }}
    QPushButton#NavTab {{
        background-color: transparent;
        color: {c['text-secondary']};
        border: none;
        border-bottom: 2px solid transparent;
        padding: 10px 12px;
        font-size: 12px;
        font-weight: 500;
    }}
    QPushButton#NavTab:hover {{
        color: {c['text-primary']};
    }}
    QPushButton#NavTab[active="true"] {{
        color: {c['text-primary']};
        border-bottom: 2px solid {c['accent-highlight']};
        font-weight: 600;
    }}
    QPushButton {{
        background-color: {c['bg-elevated']};
        color: {c['text-primary']};
        border: 1px solid {c['border-hairline']};
        border-radius: 6px;
        padding: 5px 10px;
        font-weight: 500;
    }}
    QPushButton:hover {{
        background-color: #2A303C;
        border-color: {c['border-strong']};
    }}
    QPushButton:pressed {{
        background-color: {c['bg-panel']};
    }}
    QPushButton:focus {{
        border: 1px solid {c['accent-highlight']};
    }}
    QPushButton:disabled {{
        background-color: {c['bg-panel']};
        color: {c['text-muted']};
        border-color: {c['border-hairline']};
    }}
    QPushButton#PrimaryCTA {{
        background-color: {c['accent-primary']};
        color: {c['text-primary']};
        border: 1px solid {c['accent-hover']};
        border-radius: 6px;
        padding: 8px 14px;
        font-size: 13px;
        font-weight: 600;
        min-height: 20px;
    }}
    QPushButton#PrimaryCTA:hover {{
        background-color: {c['accent-hover']};
    }}
    QPushButton#PrimaryCTA:pressed {{
        background-color: {c['accent-active']};
    }}
    QPushButton#PrimaryCTA:disabled {{
        background-color: {c['bg-elevated']};
        color: {c['text-muted']};
        border-color: {c['border-hairline']};
    }}
    QPushButton#DangerBtn {{
        background-color: rgba(239, 68, 68, 0.16);
        color: #FCA5A5;
        border: 1px solid rgba(239, 68, 68, 0.45);
        border-radius: 6px;
        padding: 6px 12px;
        font-weight: 600;
    }}
    QPushButton#DangerBtn:hover {{
        background-color: rgba(239, 68, 68, 0.28);
        color: {c['text-primary']};
    }}
    QPushButton#GhostBtn {{
        background-color: transparent;
        color: {c['text-secondary']};
        border: 1px solid transparent;
        border-radius: 5px;
        padding: 4px 7px;
        font-size: 11px;
    }}
    QPushButton#GhostBtn:hover {{
        background-color: {c['bg-elevated']};
        color: {c['text-primary']};
        border-color: {c['border-hairline']};
    }}
    QPushButton#MiniChip {{
        background-color: {c['bg-elevated']};
        color: {c['text-secondary']};
        border: 1px solid {c['border-hairline']};
        border-radius: 4px;
        padding: 3px 6px;
        font-size: 11px;
    }}
    QPushButton#MiniChip:hover {{
        color: {c['text-primary']};
        border-color: {c['border-strong']};
    }}
    QPushButton#MiniChip[edited="true"] {{
        border-color: {c['status-ok']};
        color: #86EFAC;
    }}
    QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{
        background-color: {c['bg-elevated']};
        color: {c['text-primary']};
        border: 1px solid {c['border-hairline']};
        border-radius: 6px;
        padding: 4px 8px;
        min-height: 20px;
    }}
    QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLineEdit:hover {{
        border-color: {c['border-strong']};
    }}
    QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{
        border-color: {c['accent-highlight']};
    }}
    QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
        background-color: {c['bg-panel']};
        color: {c['text-muted']};
        border-color: {c['border-hairline']};
    }}
    QComboBox::drop-down {{
        border: none;
        width: 20px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {c['bg-panel']};
        color: {c['text-primary']};
        border: 1px solid {c['border-strong']};
        selection-background-color: {c['accent-primary']};
        selection-color: {c['text-primary']};
        outline: 0;
        padding: 3px;
    }}
    QLabel#SectionTitle {{
        color: {c['text-primary']};
        font-size: 13px;
        font-weight: 600;
        padding-top: 2px;
    }}
    QLabel#FieldLabel {{
        color: {c['text-secondary']};
        font-size: 11.5px;
    }}
    QLabel#HintLabel {{
        color: {c['text-muted']};
        font-size: 11px;
    }}
    QLabel#MonoMetric {{
        font-family: "Consolas", "Cascadia Mono", "JetBrains Mono", monospace;
        font-size: 11px;
        color: {c['text-secondary']};
    }}
    QLabel#PillBadge {{
        background-color: {c['bg-elevated']};
        border: 1px solid {c['border-hairline']};
        border-radius: 4px;
        padding: 2px 7px;
        font-family: "Consolas", "Cascadia Mono", "JetBrains Mono", monospace;
        font-size: 11px;
        color: {c['text-secondary']};
    }}
    QLabel#StatusOk {{
        background-color: rgba(34, 197, 94, 0.14);
        border: 1px solid rgba(34, 197, 94, 0.40);
        border-radius: 4px;
        padding: 2px 7px;
        color: #86EFAC;
        font-size: 11px;
        font-weight: 600;
    }}
    QLabel#StatusWarn {{
        background-color: rgba(245, 158, 11, 0.14);
        border: 1px solid rgba(245, 158, 11, 0.45);
        border-radius: 6px;
        padding: 6px 10px;
        color: #FCD34D;
        font-size: 12px;
    }}
    QLabel#StatusErr {{
        background-color: rgba(239, 68, 68, 0.14);
        border: 1px solid rgba(239, 68, 68, 0.45);
        border-radius: 6px;
        padding: 6px 10px;
        color: #FCA5A5;
        font-size: 12px;
    }}
    QProgressBar {{
        background-color: {c['bg-canvas']};
        border: 1px solid {c['border-hairline']};
        border-radius: 4px;
        height: 6px;
        text-align: center;
    }}
    QProgressBar::chunk {{
        background-color: {c['accent-highlight']};
        border-radius: 3px;
    }}
    QScrollArea {{
        border: none;
        background-color: transparent;
    }}
    QScrollBar:vertical {{
        background: transparent;
        width: 8px;
        margin: 2px;
    }}
    QScrollBar::handle:vertical {{
        background: {c['border-strong']};
        border-radius: 4px;
        min-height: 24px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {c['text-muted']};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
    }}
    QScrollBar:horizontal {{
        background: transparent;
        height: 8px;
        margin: 2px;
    }}
    QScrollBar::handle:horizontal {{
        background: {c['border-strong']};
        border-radius: 4px;
        min-width: 24px;
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
        width: 0px;
    }}
    QSlider::groove:horizontal {{
        height: 4px;
        background: {c['bg-canvas']};
        border-radius: 2px;
    }}
    QSlider::handle:horizontal {{
        background: {c['accent-highlight']};
        width: 12px;
        height: 12px;
        margin: -4px 0;
        border-radius: 6px;
    }}
    QPlainTextEdit {{
        background-color: {c['bg-panel']};
        color: {c['text-primary']};
        border: 1px solid {c['border-hairline']};
        border-radius: 6px;
        font-family: "Consolas", "Cascadia Mono", "JetBrains Mono", monospace;
        font-size: 11px;
        padding: 6px;
    }}
    QToolTip {{
        background-color: {c['bg-elevated']};
        color: {c['text-primary']};
        border: 1px solid {c['border-strong']};
        padding: 4px 8px;
        font-size: 11px;
    }}
    """
