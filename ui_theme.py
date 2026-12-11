"""Look & feel for DocClean: light/dark themes, stylesheet and line icons."""
from __future__ import annotations

import sys

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer

THEMES = {
    "light": {
        "bg": "#f4f5f8", "surface": "#ffffff", "surface2": "#eef0f5", "border": "#e0e3ea",
        "text": "#1b2030", "muted": "#697186", "accent": "#4f46e5", "accent_hover": "#4338ca",
        "accent_soft": "#e9e8fd", "on_accent": "#ffffff", "canvas": "#e6e9ef",
        "warn": "#d97706", "ok": "#16a34a", "danger": "#dc2626",
    },
    "dark": {
        "bg": "#14161b", "surface": "#1c1f26", "surface2": "#252933", "border": "#2f3441",
        "text": "#e7e9f0", "muted": "#9299ab", "accent": "#7c74ff", "accent_hover": "#948dff",
        "accent_soft": "#2a2850", "on_accent": "#ffffff", "canvas": "#0f1115",
        "warn": "#f59e0b", "ok": "#22c55e", "danger": "#f87171",
    },
}

# 24x24 line icons (stroke uses the theme's text colour)
ICONS = {
    "add": '<rect x="3" y="3" width="18" height="18" rx="4"/><path d="M12 8v8M8 12h8"/>',
    "trash": '<path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/>',
    "clear": '<path d="M18 6L6 18M6 6l12 12"/>',
    "rot_l": '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/>',
    "rot_r": '<path d="M21 12a9 9 0 1 1-3-6.7L21 8"/><path d="M21 3v5h-5"/>',
    "scan": '<path d="M3 7V5a2 2 0 0 1 2-2h2M17 3h2a2 2 0 0 1 2 2v2M21 17v2a2 2 0 0 1-2 2h-2M7 21H5a2 2 0 0 1-2-2v-2"/><path d="M7 12h10"/>',
    "expand": '<path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/>',
    "download": '<path d="M12 3v12M7 10l5 5 5-5"/><path d="M5 21h14"/>',
    "folder": '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
    "pdf": '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5M9 13h6M9 17h6"/>',
    "idcard": '<rect x="3" y="5" width="18" height="14" rx="2"/><circle cx="9" cy="11" r="2"/><path d="M6 16c.6-1.5 1.8-2 3-2s2.4.5 3 2M14 10h4M14 14h4"/>',
    "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
    "moon": '<path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/>',
    "auto": '<circle cx="12" cy="12" r="9"/><path d="M12 3v18"/><path d="M12 3a9 9 0 0 1 0 18z" fill="currentColor"/>',
    "more": '<circle cx="5" cy="12" r="1.3"/><circle cx="12" cy="12" r="1.3"/><circle cx="19" cy="12" r="1.3"/>',
    "photos": '<rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="9" cy="9" r="2"/><path d="M21 15l-5-5L5 21"/>',
    "magic": '<path d="M15 4V2M15 16v-2M8 9h2M20 9h2M17.8 11.8L19 13M17.8 6.2L19 5M12.2 6.2L11 5"/><path d="M3 21l9-9"/>',
    "layers": '<path d="M12 3l9 5-9 5-9-5z"/><path d="M3 13l9 5 9-5"/>',
    "compare": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M12 2v20"/>',
    "image": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 16l5-5 4 4 3-3 6 6"/>',
}


def icon(name: str, color: str, size: int = 20) -> QIcon:
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
           f'stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" '
           f'color="{color}">{ICONS[name]}</svg>')
    renderer = QSvgRenderer(QByteArray(svg.encode()))
    ic = QIcon()
    for scale in (1, 2):
        pm = QPixmap(size * scale, size * scale)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        renderer.render(p, QRectF(0, 0, size * scale, size * scale))
        p.end()
        pm.setDevicePixelRatio(scale)
        ic.addPixmap(pm)
    return ic


def system_is_dark() -> bool:
    try:
        return QGuiApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark
    except Exception:
        return False


def resolve(mode: str) -> str:
    """mode: 'system' | 'light' | 'dark' -> concrete theme name."""
    if mode == "system":
        return "dark" if system_is_dark() else "light"
    return mode


def palette(t: dict) -> QPalette:
    p = QPalette()
    c = QColor
    p.setColor(QPalette.Window, c(t["bg"]))
    p.setColor(QPalette.WindowText, c(t["text"]))
    p.setColor(QPalette.Base, c(t["surface"]))
    p.setColor(QPalette.AlternateBase, c(t["surface2"]))
    p.setColor(QPalette.Text, c(t["text"]))
    p.setColor(QPalette.Button, c(t["surface"]))
    p.setColor(QPalette.ButtonText, c(t["text"]))
    p.setColor(QPalette.Highlight, c(t["accent"]))
    p.setColor(QPalette.HighlightedText, c(t["on_accent"]))
    p.setColor(QPalette.ToolTipBase, c(t["surface2"]))
    p.setColor(QPalette.ToolTipText, c(t["text"]))
    p.setColor(QPalette.PlaceholderText, c(t["muted"]))
    p.setColor(QPalette.Disabled, QPalette.Text, c(t["muted"]))
    p.setColor(QPalette.Disabled, QPalette.ButtonText, c(t["muted"]))
    return p


def stylesheet(t: dict) -> str:
    font = '"Segoe UI Variable Text", "Segoe UI", "SF Pro Text", "Helvetica Neue", Arial'
    return f"""
* {{ font-family: {font}; font-size: 13px; color: {t['text']}; }}
QMainWindow, QDialog, #root {{ background: {t['bg']}; }}
QToolTip {{ background: {t['surface2']}; color: {t['text']}; border: 1px solid {t['border']};
            border-radius: 6px; padding: 5px 8px; }}

/* top bar */
#topbar {{ background: {t['surface']}; border-bottom: 1px solid {t['border']}; }}
#brand {{ font-size: 16px; font-weight: 700; }}
#brandSub {{ color: {t['muted']}; font-size: 12px; }}

/* cards / panels */
#card, #sidebar, #inspector {{ background: {t['surface']}; border: 1px solid {t['border']};
                               border-radius: 12px; }}
#cardTitle {{ font-weight: 650; font-size: 13px; }}
#hint, #muted {{ color: {t['muted']}; font-size: 12px; }}
#section {{ color: {t['muted']}; font-size: 11px; font-weight: 700; letter-spacing: 0.6px;
            padding-top: 6px; }}

/* buttons */
QPushButton, QToolButton {{ background: {t['surface2']}; border: 1px solid {t['border']};
    border-radius: 8px; padding: 7px 12px; }}
QPushButton:hover, QToolButton:hover {{ border-color: {t['accent']}; }}
QPushButton:pressed, QToolButton:pressed {{ background: {t['accent_soft']}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {t['muted']}; background: {t['surface']}; }}
QPushButton[kind="primary"] {{ background: {t['accent']}; color: {t['on_accent']}; border: none;
    font-weight: 600; }}
QPushButton[kind="primary"]:hover {{ background: {t['accent_hover']}; }}
QPushButton[kind="ghost"], QToolButton[kind="ghost"] {{ background: transparent; border: 1px solid transparent; }}
QPushButton[kind="ghost"]:hover, QToolButton[kind="ghost"]:hover {{ background: {t['surface2']};
    border-color: {t['border']}; }}
QPushButton[kind="seg"] {{ background: {t['surface2']}; border-radius: 8px; padding: 8px 6px; }}
QPushButton[kind="seg"]:checked {{ background: {t['accent_soft']}; border: 1px solid {t['accent']};
    color: {t['accent']}; font-weight: 600; }}
QPushButton[kind="tab"] {{ background: transparent; border: none; border-radius: 7px; padding: 5px 12px;
    color: {t['muted']}; }}
QPushButton[kind="tab"]:checked {{ background: {t['surface']}; color: {t['text']}; font-weight: 600; }}
#tabs {{ background: {t['surface2']}; border-radius: 9px; }}
QToolButton::menu-indicator, QPushButton::menu-indicator {{ image: none; width: 0; }}

/* inputs */
QComboBox {{ background: {t['surface2']}; border: 1px solid {t['border']}; border-radius: 8px;
    padding: 6px 10px; }}
QComboBox:hover {{ border-color: {t['accent']}; }}
QComboBox::drop-down {{ border: none; width: 22px; subcontrol-origin: padding; subcontrol-position: center right; }}
QComboBox QAbstractItemView {{ background: {t['surface']}; border: 1px solid {t['border']};
    selection-background-color: {t['accent_soft']}; selection-color: {t['text']}; outline: 0; }}
QSlider::groove:horizontal {{ height: 4px; background: {t['surface2']}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {t['accent']}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {t['surface']}; border: 2px solid {t['accent']};
    width: 14px; height: 14px; margin: -7px 0; border-radius: 9px; }}

/* page list */
QListWidget {{ background: transparent; border: none; outline: 0; }}
QListWidget::item {{ border-radius: 10px; padding: 6px; margin: 2px 0; }}
QListWidget::item:hover {{ background: {t['surface2']}; }}
QListWidget::item:selected {{ background: {t['accent_soft']}; color: {t['text']}; }}

/* welcome */
#dropzone {{ background: {t['surface']}; border: 2px dashed {t['border']}; border-radius: 20px; }}
#dropzone[hover="true"] {{ border-color: {t['accent']}; background: {t['accent_soft']}; }}
#heroTitle {{ font-size: 24px; font-weight: 700; }}
#heroSub {{ color: {t['muted']}; font-size: 14px; }}
#feature {{ background: {t['surface2']}; border-radius: 12px; }}
#featureTitle {{ font-weight: 650; }}

QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {t['border']}; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {t['border']}; border-radius: 4px; min-width: 30px; }}
QSplitter::handle {{ background: transparent; width: 8px; }}
QStatusBar {{ background: {t['surface']}; border-top: 1px solid {t['border']}; color: {t['muted']}; padding-left: 10px; }}
QStatusBar::item {{ border: none; }}
QMenu {{ background: {t['surface']}; border: 1px solid {t['border']}; border-radius: 10px; padding: 6px; }}
QMenu::item {{ padding: 7px 22px 7px 12px; border-radius: 6px; }}
QMenu::item:selected {{ background: {t['accent_soft']}; }}
QMenu::separator {{ height: 1px; background: {t['border']}; margin: 5px 8px; }}
QProgressDialog, QMessageBox {{ background: {t['surface']}; }}
QProgressBar {{ background: {t['surface2']}; border: none; border-radius: 5px; height: 10px; text-align: center; }}
QProgressBar::chunk {{ background: {t['accent']}; border-radius: 5px; }}
"""


def set_dark_titlebar(widget, dark: bool) -> None:
    """Match the Windows title bar to the theme (Windows 10 20H1+ / 11)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        hwnd = int(widget.winId())
        value = ctypes.c_int(1 if dark else 0)
        for attr in (20, 19):  # DWMWA_USE_IMMERSIVE_DARK_MODE (new, old)
            if ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(value), ctypes.sizeof(value)) == 0:
                break
    except Exception:
        pass
