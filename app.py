"""DocClean – desktop app that removes the background from photos of
documents and makes them sharp and readable."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import cv2
import numpy as np
from PySide6.QtCore import (QObject, QPointF, QRectF, QRunnable, QSettings, QSize, QStandardPaths, Qt,
                            QThreadPool, QTimer, QUrl, Signal)
from PySide6.QtGui import (QAction, QBrush, QColor, QDesktopServices, QFont, QIcon, QImage, QKeySequence,
                           QPainter, QPainterPath, QPen, QPixmap, QPolygonF, QShortcut)
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog, QFileDialog, QFrame, QGraphicsEllipseItem,
    QGraphicsPixmapItem, QGraphicsPolygonItem, QGraphicsScene, QGraphicsView, QGridLayout, QHBoxLayout,
    QLabel, QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox, QProgressDialog, QPushButton,
    QScrollArea, QSizePolicy, QSlider, QSplitter, QStackedWidget, QStatusBar, QToolButton, QVBoxLayout,
    QWidget,
)

import engine
import ui_theme

APP_NAME = "DocClean"
APP_VERSION = "1.2.0"
REPO_URL = "https://github.com/SabeehurRehman/docclean"
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
PREVIEW_MAX = 1400
STYLE_LABELS = ["Color", "Gray", "B&&W", "Original"]  # same order as engine.MODES
STYLE_TIPS = ["Clean white paper, colours kept – best for ID cards and forms",
              "Clean greyscale", "Pure black & white – best for plain text pages",
              "Crop and straighten only, no enhancement"]


def resource_path(name: str) -> str:
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, name)


def to_qimage(img: np.ndarray) -> QImage:
    if img.ndim == 2:
        h, w = img.shape
        return QImage(img.data, w, h, w, QImage.Format_Grayscale8).copy()
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


def render_page(page, mode, sharp, max_side=None, rotation=None):
    """Clean one page, optionally on a downscaled copy for fast previews."""
    img, corners = page.img, page.corners
    if max_side:
        h, w = img.shape[:2]
        f = min(1.0, max_side / max(h, w))
        if f < 1:
            img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            corners = corners * f
    return engine.process(img, corners, mode, sharp, page.rotation if rotation is None else rotation,
                          upscale=not max_side)


def run_in_background(parent, func, items, label, title=APP_NAME):
    """Run func(item) for every item on all CPU cores while the window stays
    responsive, with a progress dialog. Returns the results in order
    (None where it failed or was cancelled) and a list of error messages."""
    items = list(items)
    if not items:
        return [], []
    workers = max(1, min(len(items), (os.cpu_count() or 2)))
    results, errors = [None] * len(items), []
    dlg = QProgressDialog(label, "Cancel", 0, len(items), parent)
    dlg.setWindowTitle(title)
    dlg.setWindowModality(Qt.WindowModal)
    dlg.setMinimumDuration(400)
    dlg.setMinimumWidth(380)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(func, it): i for i, it in enumerate(items)}
        pending = set(futures)
        done_count = 0
        while pending:
            finished, pending = wait(pending, timeout=0.03, return_when=FIRST_COMPLETED)
            for fu in finished:
                i = futures[fu]
                try:
                    results[i] = fu.result()
                except Exception as e:  # keep going with the other pages
                    errors.append(f"{getattr(items[i], 'name', items[i])}: {e}")
                done_count += 1
            dlg.setValue(done_count)
            QApplication.processEvents()
            if dlg.wasCanceled():
                for fu in pending:
                    fu.cancel()
                break
    dlg.setValue(len(items))
    return results, errors


# ---------------------------------------------------------------- data
class Page:
    def __init__(self, path: str):
        self.path = path
        self.name = os.path.basename(path)
        self._img = None
        self.corners = None
        self.found = False
        self.rotation = 0
        self._full = (None, None)  # (settings key, full-resolution result)
        self._lock = threading.Lock()

    @property
    def img(self) -> np.ndarray:
        if self._img is None:
            self._img = engine.load_image(self.path)
        return self._img

    def key(self, mode, sharp):
        return (mode, round(sharp, 2), self.rotation, np.round(self.corners, 1).tobytes())

    def render_full(self, mode, sharp) -> np.ndarray:
        """Full-quality result, reused if nothing changed since it was made
        (it's usually prepared in the background while the user looks at the preview)."""
        k = self.key(mode, sharp)
        with self._lock:
            if self._full[0] == k:
                return self._full[1]
        out = engine.process(self.img, self.corners, mode, sharp, self.rotation)
        with self._lock:
            self._full = (k, out)
        return out

    def has_full(self, mode, sharp) -> bool:
        return self._full[0] == self.key(mode, sharp)

    def ensure_corners(self):
        if self.corners is None:
            self.corners, self.found = engine.detect_document(self.img)
            try:
                self.rotation = engine.suggest_rotation(self.img, self.corners)
            except Exception:
                self.rotation = 0

    def thumb_source(self) -> np.ndarray:
        """Small straightened crop for the page list (safe to make on a worker thread)."""
        k = (self.rotation, np.round(self.corners, 1).tobytes())
        cached = getattr(self, "_thumb", None)
        if cached is None or cached[0] != k:
            cached = (k, render_page(self, engine.MODES[3], 0, max_side=360))
            self._thumb = cached
        return cached[1]

    def thumbnail(self, t: dict, size: int = 64) -> QIcon:
        """Straightened crop + a small status badge."""
        small = self.thumb_source()
        h, w = small.shape[:2]
        f = (size - 6) / max(h, w)
        small = cv2.resize(small, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
        pm = QPixmap(size * 2, size * 2)
        pm.setDevicePixelRatio(2)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        qi = to_qimage(small)
        x, y = (size - qi.width()) / 2, (size - qi.height()) / 2
        path = QPainterPath()
        path.addRoundedRect(QRectF(x, y, qi.width(), qi.height()), 4, 4)
        p.setClipPath(path)
        p.drawImage(QPointF(x, y), qi)
        p.setClipping(False)
        p.setPen(QPen(QColor(t["border"]), 1))
        p.drawPath(path)
        col = QColor(t["ok"] if self.found else t["warn"])
        p.setPen(QPen(QColor(t["surface"]), 2))
        p.setBrush(col)
        p.drawEllipse(QPointF(size - 9, size - 9), 7, 7)
        p.setPen(QPen(QColor("white"), 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        cx, cy = size - 9, size - 9
        if self.found:
            p.drawPolyline(QPolygonF([QPointF(cx - 3, cy), QPointF(cx - 1, cy + 2.2), QPointF(cx + 3.2, cy - 2.4)]))
        else:
            p.drawLine(QPointF(cx, cy - 3.5), QPointF(cx, cy + 0.8))
            p.drawPoint(QPointF(cx, cy + 3))
        p.end()
        return QIcon(pm)


# ---------------------------------------------------------------- worker
class WorkerSignals(QObject):
    done = Signal(int, object)
    failed = Signal(int, str)


class PreviewJob(QRunnable):
    def __init__(self, token, page, mode, sharp):
        super().__init__()
        self.token, self.page, self.mode, self.sharp = token, page, mode, sharp
        self.signals = WorkerSignals()

    def run(self):
        try:
            after = render_page(self.page, self.mode, self.sharp, PREVIEW_MAX)
            before = render_page(self.page, engine.MODES[3], 0, PREVIEW_MAX)
            result = (self.signals.done, (self.token, (after, before)))
        except Exception:
            result = (self.signals.failed, (self.token, traceback.format_exc()))
        try:
            result[0].emit(*result[1])
        except RuntimeError:
            pass  # window/page closed while we were working


class PrerenderJob(QRunnable):
    """Prepares the full-quality version in the background so Save is instant."""

    def __init__(self, page, mode, sharp):
        super().__init__()
        self.page, self.mode, self.sharp = page, mode, sharp

    def run(self):
        try:
            self.page.render_full(self.mode, self.sharp)
        except Exception:
            pass


class WarmupJob(QRunnable):
    """Loads the AI model while the user is still choosing photos."""

    def run(self):
        try:
            engine._get_net()
        except Exception:
            pass


# ---------------------------------------------------------------- views
class FitView(QGraphicsView):
    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setFrameShape(QGraphicsView.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.pix = QGraphicsPixmapItem()
        self.pix.setTransformationMode(Qt.SmoothTransformation)
        self.scene().addItem(self.pix)
        self.placeholder = self.scene().addText("")
        self.set_theme(ui_theme.THEMES["light"])

    def set_theme(self, t):
        self.setBackgroundBrush(QColor(t["canvas"]))
        self.placeholder.setDefaultTextColor(QColor(t["muted"]))

    def set_message(self, text):
        self.pix.setPixmap(QPixmap())
        self.placeholder.setPlainText(text)
        self.scene().setSceneRect(self.placeholder.boundingRect().adjusted(-40, -40, 40, 40))
        self.fit()

    def set_image(self, qimg: QImage):
        self.placeholder.setPlainText("")
        self.pix.setPixmap(QPixmap.fromImage(qimg))
        r = QRectF(self.pix.pixmap().rect())
        m = 0.03 * max(r.width(), r.height())
        self.scene().setSceneRect(r.adjusted(-m, -m, m, m))
        self.fit()

    def fit(self):
        r = self.scene().sceneRect()
        if r.width() > 0:
            self.fitInView(r, Qt.KeepAspectRatio)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.fit()


class Handle(QGraphicsEllipseItem):
    def __init__(self, editor, idx):
        super().__init__(-1, -1, 2, 2)
        self.editor, self.idx = editor, idx
        self.setFlag(QGraphicsEllipseItem.ItemIsMovable)
        self.setFlag(QGraphicsEllipseItem.ItemSendsGeometryChanges)
        self.setCursor(Qt.SizeAllCursor)
        self.setZValue(10)

    def itemChange(self, change, value):
        if change == QGraphicsEllipseItem.ItemPositionChange:
            r = self.editor.pix.boundingRect()
            value = QPointF(min(max(value.x(), 0), r.width() - 1), min(max(value.y(), 0), r.height() - 1))
        if change == QGraphicsEllipseItem.ItemPositionHasChanged:
            self.editor.update_polygon()
        return super().itemChange(change, value)

    def mouseReleaseEvent(self, e):
        super().mouseReleaseEvent(e)
        self.editor.corners_edited()


class CornerEditor(FitView):
    """Shows the original photo with 4 draggable corners around the page."""
    changed = Signal(object)

    def __init__(self):
        self.poly = QGraphicsPolygonItem()
        self.handles = []
        super().__init__()
        self.poly.setZValue(5)
        self.scene().addItem(self.poly)
        self.handles = [Handle(self, i) for i in range(4)]
        for h in self.handles:
            self.scene().addItem(h)
        self.set_theme(ui_theme.THEMES["light"])
        self.show_handles(False)

    def set_theme(self, t):
        super().set_theme(t)
        acc = QColor(t["accent"])
        self.poly.setPen(QPen(acc, 0))
        fill = QColor(acc)
        fill.setAlpha(45)
        self.poly.setBrush(QBrush(fill))
        for h in self.handles:
            c = QColor(acc)
            c.setAlpha(200)
            h.setBrush(QBrush(c))
            h.setPen(QPen(QColor("white"), 0))

    def show_handles(self, on):
        self.poly.setVisible(on)
        for h in self.handles:
            h.setVisible(on)

    def load(self, qimg, corners):
        self.set_image(qimg)
        size = max(qimg.width(), qimg.height()) / 40
        for h, (x, y) in zip(self.handles, corners):
            h.setRect(-size / 2, -size / 2, size, size)
            h.setPos(float(x), float(y))
        self.show_handles(True)
        self.update_polygon()

    def clear(self, text=""):
        self.show_handles(False)
        self.set_message(text)

    def update_polygon(self):
        self.poly.setPolygon(QPolygonF([h.pos() for h in self.handles]))

    def corners(self):
        return np.array([[h.pos().x(), h.pos().y()] for h in self.handles], np.float32)

    def corners_edited(self):
        self.changed.emit(self.corners())


class CompareView(QWidget):
    """Before/after slider: drag the divider to compare the photo with the result."""

    def __init__(self):
        super().__init__()
        self.before = self.after = None
        self.split = 0.5
        self.t = ui_theme.THEMES["light"]
        self.setMouseTracking(True)
        self.setCursor(Qt.SizeHorCursor)
        self.setMinimumSize(200, 200)

    def set_theme(self, t):
        self.t = t
        self.update()

    def set_images(self, before: QImage, after: QImage):
        self.before, self.after = QPixmap.fromImage(before), QPixmap.fromImage(after)
        self.update()

    def clear(self):
        self.before = self.after = None
        self.update()

    def _rect(self) -> QRectF:
        area = QRectF(self.rect()).adjusted(18, 18, -18, -18)
        if self.after is None or self.after.width() == 0:
            return area
        aw, ah = self.after.width(), self.after.height()
        f = min(area.width() / aw, area.height() / ah)
        w, h = aw * f, ah * f
        return QRectF(area.center().x() - w / 2, area.center().y() - h / 2, w, h)

    def _pill(self, p, text, x, y, align_right=False):
        f = QFont(self.font())
        f.setPointSizeF(max(8.0, f.pointSizeF() - 1))
        f.setBold(True)
        p.setFont(f)
        fm = p.fontMetrics()
        w, h = fm.horizontalAdvance(text) + 16, fm.height() + 6
        r = QRectF(x - w if align_right else x, y, w, h)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 150))
        p.drawRoundedRect(r, h / 2, h / 2)
        p.setPen(QColor("white"))
        p.drawText(r, Qt.AlignCenter, text)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor(self.t["canvas"]))
        if self.after is None:
            p.setPen(QColor(self.t["muted"]))
            p.drawText(self.rect(), Qt.AlignCenter, "Processing…")
            return
        r = self._rect()
        p.drawPixmap(r, self.after, QRectF(self.after.rect()))
        x = r.left() + r.width() * self.split
        p.save()
        p.setClipRect(QRectF(r.left(), r.top(), x - r.left(), r.height()))
        p.drawPixmap(r, self.before, QRectF(self.before.rect()))
        p.restore()
        p.setPen(QPen(QColor("white"), 2))
        p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
        cy = r.center().y()
        p.setBrush(QColor(self.t["accent"]))
        p.setPen(QPen(QColor("white"), 2))
        p.drawEllipse(QPointF(x, cy), 15, 15)
        p.setPen(QPen(QColor("white"), 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        for d in (-1, 1):
            p.drawPolyline(QPolygonF([QPointF(x + d * 3, cy - 5), QPointF(x + d * 8, cy), QPointF(x + d * 3, cy + 5)]))
        self._pill(p, "BEFORE", r.left() + 10, r.top() + 10)
        self._pill(p, "AFTER", r.right() - 10, r.top() + 10, align_right=True)

    def _drag(self, e):
        r = self._rect()
        if r.width() > 0:
            self.split = min(1.0, max(0.0, (e.position().x() - r.left()) / r.width()))
            self.update()

    def mousePressEvent(self, e):
        self._drag(e)

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.LeftButton:
            self._drag(e)


class DropZone(QFrame):
    """Welcome screen shown before any photos are added."""
    clicked = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("dropzone")
        self.setCursor(Qt.PointingHandCursor)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(40, 40, 40, 40)
        lay.setSpacing(10)
        lay.addStretch(2)
        self.icon = QLabel()
        self.icon.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.icon)
        title = QLabel("Drop photos of documents here")
        title.setObjectName("heroTitle")
        title.setAlignment(Qt.AlignCenter)
        lay.addWidget(title)
        sub = QLabel("ID cards, receipts, forms, letters – JPG, PNG, TIFF or a whole folder")
        sub.setObjectName("heroSub")
        sub.setAlignment(Qt.AlignCenter)
        sub.setWordWrap(True)
        lay.addWidget(sub)
        lay.addSpacing(10)
        self.button = QPushButton("  Choose photos")
        self.button.setProperty("kind", "primary")
        self.button.setMinimumHeight(40)
        self.button.setCursor(Qt.PointingHandCursor)
        self.button.clicked.connect(self.clicked)
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(self.button)
        row.addStretch()
        lay.addLayout(row)
        lay.addStretch(1)
        feats = QHBoxLayout()
        feats.setSpacing(12)
        self.feature_icons = []
        for name, head, body in (
                ("magic", "Removes the background", "Finds the page – even on busy fabric – and crops it out."),
                ("layers", "Sharp & readable", "Straightens, removes shadows and sharpens the text."),
                ("idcard", "Ready to share", "Save PNG, PDF, or an ID card front + back on one A4 page.")):
            f = QFrame()
            f.setObjectName("feature")
            fl = QVBoxLayout(f)
            fl.setContentsMargins(14, 12, 14, 12)
            ic = QLabel()
            self.feature_icons.append((ic, name))
            fl.addWidget(ic)
            h = QLabel(head)
            h.setObjectName("featureTitle")
            fl.addWidget(h)
            b = QLabel(body)
            b.setObjectName("muted")
            b.setWordWrap(True)
            fl.addWidget(b)
            f.setMaximumWidth(260)
            feats.addWidget(f)
        wrap = QHBoxLayout()
        wrap.addStretch()
        wrap.addLayout(feats)
        wrap.addStretch()
        lay.addLayout(wrap)
        lay.addStretch(1)
        privacy = QLabel("🔒  Everything runs on this computer – your photos are never uploaded.")
        privacy.setObjectName("muted")
        privacy.setAlignment(Qt.AlignCenter)
        lay.addWidget(privacy)

    def set_theme(self, t):
        self.icon.setPixmap(ui_theme.icon("photos", t["accent"], 64).pixmap(64, 64))
        for lab, name in self.feature_icons:
            lab.setPixmap(ui_theme.icon(name, t["accent"], 22).pixmap(22, 22))
        self.button.setIcon(ui_theme.icon("add", t["on_accent"], 18))

    def set_hover(self, on):
        self.setProperty("hover", "true" if on else "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.clicked.emit()


def card(title_widget, body, hint=None):
    box = QFrame()
    box.setObjectName("card")
    lay = QVBoxLayout(box)
    lay.setContentsMargins(12, 10, 12, 12)
    lay.setSpacing(8)
    head = QHBoxLayout()
    head.addWidget(title_widget)
    if hint:
        h = QLabel(hint)
        h.setObjectName("hint")
        head.addWidget(h)
    head.addStretch()
    lay.addLayout(head)
    lay.addWidget(body, 1)
    return box, head


# ---------------------------------------------------------------- ID card sheet dialog
class IdSheetDialog(QDialog):
    def __init__(self, win: "MainWindow"):
        super().__init__(win)
        self.win = win
        self.setWindowTitle("ID card sheet – front & back on one A4 page")
        self.resize(760, 560)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(18, 18, 18, 18)
        lay.setSpacing(18)
        left = QVBoxLayout()
        left.setSpacing(6)
        names = [f"{i + 1}. {p.name}" for i, p in enumerate(win.pages)]
        cur = max(0, win.list.currentRow())

        def label(text):
            l = QLabel(text)
            l.setObjectName("section")
            return l

        left.addWidget(label("FRONT"))
        self.front = QComboBox()
        self.front.addItems(names)
        self.front.setCurrentIndex(cur)
        left.addWidget(self.front)
        left.addWidget(label("BACK"))
        self.back = QComboBox()
        self.back.addItems(["(no back side)"] + names)
        self.back.setCurrentIndex(cur + 2 if cur + 1 < len(names) else 0)
        left.addWidget(self.back)
        left.addWidget(label("SIZE"))
        self.size = QComboBox()
        self.size.addItems(["Actual card size (85.6 × 54 mm)", "Large – 2× (easier to read)"])
        left.addWidget(self.size)
        note = QLabel("Print at “Actual size / 100%” so the card comes out the real size.")
        note.setObjectName("muted")
        note.setWordWrap(True)
        left.addSpacing(6)
        left.addWidget(note)
        left.addStretch()
        save_pdf = QPushButton("Save PDF…")
        save_pdf.setProperty("kind", "primary")
        save_png = QPushButton("Save PNG…")
        cancel = QPushButton("Cancel")
        cancel.setProperty("kind", "ghost")
        save_pdf.clicked.connect(lambda: self.save("pdf"))
        save_png.clicked.connect(lambda: self.save("png"))
        cancel.clicked.connect(self.reject)
        for b in (save_pdf, save_png, cancel):
            b.setMinimumHeight(36)
            left.addWidget(b)
        lw = QWidget()
        lw.setLayout(left)
        lw.setFixedWidth(280)
        lay.addWidget(lw)
        self.preview = QLabel()
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(340, 480)
        self.preview.setStyleSheet(f"background:{win.t['canvas']}; border-radius:12px;")
        lay.addWidget(self.preview, 1)
        self._cache = {}
        for c in (self.front, self.back, self.size):
            c.currentIndexChanged.connect(self.update_preview)
        QTimer.singleShot(0, self.update_preview)

    def _choice(self):
        f = self.win.pages[self.front.currentIndex()]
        bi = self.back.currentIndex() - 1
        b = self.win.pages[bi] if bi >= 0 else None
        return f, b, (1.0 if self.size.currentIndex() == 0 else 2.0)

    def _quick(self, page):
        key = (id(page), page.rotation)
        if key not in self._cache:
            mode, sharp = self.win.settings()
            self._cache[key] = render_page(page, mode, sharp, 900)
        return self._cache[key]

    def update_preview(self):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            f, b, scale = self._choice()
            sheet = engine.make_id_sheet(self._quick(f), self._quick(b) if b else None, dpi=60, scale=scale)
            pm = QPixmap.fromImage(to_qimage(sheet))
            self.preview.setPixmap(pm.scaled(self.preview.size() * 0.94, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        finally:
            QApplication.restoreOverrideCursor()

    def save(self, kind):
        f, b, scale = self._choice()
        name = os.path.splitext(f.name)[0] + "_id_sheet." + kind
        flt = "PDF (*.pdf)" if kind == "pdf" else "PNG (*.png)"
        path = self.win.target_path(name, flt, "Save ID card sheet")
        if not path:
            return

        def build(_):
            front = self.win.render_full(f)
            back = self.win.render_full(b) if b else None
            sheet = engine.make_id_sheet(front, back, dpi=300, scale=scale)
            if kind == "pdf":
                engine.save_pdf(path, [sheet], dpi=300)
            else:
                engine.save_image(path, sheet)

        _, errors = run_in_background(self, build, [0], "Building the ID card sheet…")
        if errors:
            QMessageBox.critical(self, APP_NAME, "Could not save:\n" + errors[0])
            return
        self.win.saved(path)
        self.accept()


# ---------------------------------------------------------------- main window
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} – Document Background Remover & Enhancer")
        self.setAcceptDrops(True)
        self.settings_store = QSettings(APP_NAME, APP_NAME)
        self.pages: list[Page] = []
        self.pool = QThreadPool.globalInstance()
        self.token = 0
        self.jobs = set()
        self.last_dir = self.settings_store.value("last_dir", os.path.expanduser("~"))
        self.theme_mode = self.settings_store.value("theme", "system")
        self.t = ui_theme.THEMES[ui_theme.resolve(self.theme_mode)]
        self.icon_targets = []  # (widget, icon name, colour key)

        root = QWidget()
        root.setObjectName("root")
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self.build_topbar())
        self.stack = QStackedWidget()
        outer.addWidget(self.stack, 1)
        self.setCentralWidget(root)

        # welcome
        welcome = QWidget()
        wl = QVBoxLayout(welcome)
        wl.setContentsMargins(28, 24, 28, 24)
        self.drop = DropZone()
        self.drop.clicked.connect(self.add_images)
        wl.addWidget(self.drop)
        self.stack.addWidget(welcome)

        # workspace
        self.stack.addWidget(self.build_workspace())
        self.setStatusBar(QStatusBar())

        self.sharp_timer = QTimer(self, singleShot=True, interval=250, timeout=self.refresh)
        for key, fn in (("Ctrl+O", self.add_images), ("Delete", self.remove_selected),
                        ("Ctrl+L", lambda: self.rotate(-90)), ("Ctrl+R", lambda: self.rotate(90)),
                        ("Ctrl+S", self.export_current), ("Ctrl+Shift+S", self.export_all),
                        ("Ctrl+P", self.export_pdf), ("Ctrl+I", self.id_sheet)):
            QShortcut(QKeySequence(key), self, activated=fn)

        style_idx = int(self.settings_store.value("style", 0))
        self.style_group.button(min(max(style_idx, 0), 3)).setChecked(True)
        self.sharp.setValue(int(self.settings_store.value("sharp", 10)))
        st = self.settings_store
        self.set_save_dir(st.value("save_dir", self.default_save_dir()))
        self.fmt.setCurrentIndex(min(2, max(0, int(st.value("fmt", 0)))))
        self.ask_each.setChecked(str(st.value("ask_each", "false")).lower() == "true")
        self.fmt.currentIndexChanged.connect(lambda i: self.settings_store.setValue("fmt", i))
        self.ask_each.toggled.connect(lambda on: self.settings_store.setValue("ask_each", "true" if on else "false"))
        self.last_saved = None
        self.btn_show_saved = QPushButton("Show in folder")
        self.btn_show_saved.setProperty("kind", "ghost")
        self.btn_show_saved.setCursor(Qt.PointingHandCursor)
        self.btn_show_saved.clicked.connect(lambda: self.reveal(self.last_saved))
        self.btn_show_saved.hide()
        self.statusBar().addPermanentWidget(self.btn_show_saved)
        self.pool.start(WarmupJob())
        geo = self.settings_store.value("geometry")
        if geo is None or not self.restoreGeometry(geo):
            self.resize(1420, 880)
        self.update_enabled()
        self.apply_theme()
        try:
            QApplication.styleHints().colorSchemeChanged.connect(
                lambda *_: self.theme_mode == "system" and self.apply_theme())
        except Exception:
            pass
        self.status("Ready – add some photos to get started")

    # ---- layout
    def build_topbar(self):
        bar = QFrame()
        bar.setObjectName("topbar")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(16, 10, 12, 10)
        lay.setSpacing(6)
        self.logo = QLabel()
        icon_path = resource_path("icon.png")
        if os.path.exists(icon_path):
            self.logo.setPixmap(QPixmap(icon_path).scaled(30, 30, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        lay.addWidget(self.logo)
        names = QVBoxLayout()
        names.setSpacing(0)
        b = QLabel(APP_NAME)
        b.setObjectName("brand")
        s = QLabel("Clean, sharp documents from phone photos")
        s.setObjectName("brandSub")
        names.addWidget(b)
        names.addWidget(s)
        lay.addLayout(names)
        lay.addSpacing(18)
        self.btn_add = self.tool_button("Add photos", "add", self.add_images, "Add photos of documents (Ctrl+O)",
                                        kind="primary", icon_color="on_accent")
        lay.addWidget(self.btn_add)
        self.btn_remove = self.tool_button("Remove", "trash", self.remove_selected, "Remove the selected page (Del)")
        lay.addWidget(self.btn_remove)
        self.btn_clear = self.tool_button("Clear all", "clear", self.clear_all, "Remove all pages")
        lay.addWidget(self.btn_clear)
        lay.addStretch()
        self.btn_theme = QToolButton()
        self.btn_theme.setProperty("kind", "ghost")
        self.btn_theme.setToolTip("Appearance")
        self.btn_theme.setPopupMode(QToolButton.InstantPopup)
        self.btn_theme.setIconSize(QSize(20, 20))
        m = QMenu(self.btn_theme)
        for mode, label in (("system", "Match Windows"), ("light", "Light"), ("dark", "Dark")):
            a = m.addAction(label, lambda mo=mode: self.set_theme_mode(mo))
            a.setCheckable(True)
            a.setData(mode)
        self.theme_menu = m
        self.btn_theme.setMenu(m)
        lay.addWidget(self.btn_theme)
        self.btn_more = QToolButton()
        self.btn_more.setProperty("kind", "ghost")
        self.btn_more.setPopupMode(QToolButton.InstantPopup)
        self.btn_more.setIconSize(QSize(20, 20))
        mm = QMenu(self.btn_more)
        mm.addAction("Check for updates / website", lambda: QDesktopServices.openUrl(QUrl(REPO_URL + "/releases/latest")))
        mm.addAction("About DocClean", self.about)
        self.btn_more.setMenu(mm)
        self.icon_targets += [(self.btn_more, "more", "text")]
        lay.addWidget(self.btn_more)
        return bar

    def tool_button(self, text, icon_name, slot, tip, kind=None, icon_color="text"):
        b = QPushButton(" " + text)
        b.setToolTip(tip)
        b.setCursor(Qt.PointingHandCursor)
        if kind:
            b.setProperty("kind", kind)
        b.setIconSize(QSize(18, 18))
        b.clicked.connect(slot)
        self.icon_targets.append((b, icon_name, icon_color))
        return b

    def build_workspace(self):
        ws = QWidget()
        lay = QHBoxLayout(ws)
        lay.setContentsMargins(12, 12, 12, 12)
        split = QSplitter()
        split.setChildrenCollapsible(False)

        # pages sidebar
        side = QFrame()
        side.setObjectName("sidebar")
        sl = QVBoxLayout(side)
        sl.setContentsMargins(10, 10, 10, 10)
        self.pages_title = QLabel("Pages")
        self.pages_title.setObjectName("cardTitle")
        sl.addWidget(self.pages_title)
        self.list = QListWidget()
        self.list.setIconSize(QSize(64, 64))
        self.list.setSpacing(1)
        self.list.setTextElideMode(Qt.ElideMiddle)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.currentRowChanged.connect(self.show_page)
        sl.addWidget(self.list, 1)
        side.setMinimumWidth(190)
        split.addWidget(side)

        # viewers
        viewers = QSplitter()
        viewers.setChildrenCollapsible(False)
        self.editor = CornerEditor()
        self.editor.changed.connect(self.on_corners_changed)
        t1 = QLabel("Original")
        t1.setObjectName("cardTitle")
        c1, _ = card(t1, self.editor, "drag the corners to adjust the crop")
        viewers.addWidget(c1)

        self.result = FitView()
        self.compare = CompareView()
        self.result_stack = QStackedWidget()
        self.result_stack.addWidget(self.result)
        self.result_stack.addWidget(self.compare)
        t2 = QLabel("Result")
        t2.setObjectName("cardTitle")
        c2, head = card(t2, self.result_stack)
        tabs = QFrame()
        tabs.setObjectName("tabs")
        tl = QHBoxLayout(tabs)
        tl.setContentsMargins(3, 3, 3, 3)
        tl.setSpacing(2)
        self.view_group = QButtonGroup(self)
        for i, (txt, ic) in enumerate((("Result", "image"), ("Before / after", "compare"))):
            btn = QPushButton(" " + txt)
            btn.setProperty("kind", "tab")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setIconSize(QSize(16, 16))
            self.icon_targets.append((btn, ic, "text"))
            self.view_group.addButton(btn, i)
            tl.addWidget(btn)
        self.view_group.button(0).setChecked(True)
        self.view_group.idClicked.connect(self.result_stack.setCurrentIndex)
        head.addWidget(tabs)
        viewers.addWidget(c2)
        split.addWidget(viewers)

        # inspector
        split.addWidget(self.build_inspector())
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setStretchFactor(2, 0)
        split.setSizes([220, 900, 290])
        lay.addWidget(split)
        return ws

    def build_inspector(self):
        insp = QFrame()
        insp.setObjectName("inspector")
        insp.setMinimumWidth(270)
        insp.setMaximumWidth(340)
        outer = QVBoxLayout(insp)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(14, 12, 14, 14)
        lay.setSpacing(8)
        scroll.setWidget(body)
        outer.addWidget(scroll)

        def section(text):
            l = QLabel(text.upper())
            l.setObjectName("section")
            lay.addWidget(l)

        section("Style")
        grid = QGridLayout()
        grid.setSpacing(6)
        self.style_group = QButtonGroup(self)
        for i, (lab, tip) in enumerate(zip(STYLE_LABELS, STYLE_TIPS)):
            b = QPushButton(lab)
            b.setProperty("kind", "seg")
            b.setCheckable(True)
            b.setToolTip(tip)
            b.setCursor(Qt.PointingHandCursor)
            self.style_group.addButton(b, i)
            grid.addWidget(b, i // 2, i % 2)
        self.style_group.idClicked.connect(lambda _: (self.refresh(), self.refresh_thumbs_later()))
        lay.addLayout(grid)

        row = QHBoxLayout()
        sl = QLabel("SHARPNESS")
        sl.setObjectName("section")
        row.addWidget(sl)
        row.addStretch()
        self.sharp_lbl = QLabel("100%")
        self.sharp_lbl.setObjectName("muted")
        row.addWidget(self.sharp_lbl)
        lay.addSpacing(4)
        lay.addLayout(row)
        self.sharp = QSlider(Qt.Horizontal)
        self.sharp.setRange(0, 20)
        self.sharp.valueChanged.connect(lambda v: (self.sharp_lbl.setText(f"{v * 10}%"), self.sharp_timer.start()))
        lay.addWidget(self.sharp)

        lay.addSpacing(4)
        section("Page")
        g2 = QGridLayout()
        g2.setSpacing(6)
        self.btn_rl = self.tool_button("Left", "rot_l", lambda: self.rotate(-90), "Rotate this page left (Ctrl+L)")
        self.btn_rr = self.tool_button("Right", "rot_r", lambda: self.rotate(90), "Rotate this page right (Ctrl+R)")
        g2.addWidget(self.btn_rl, 0, 0)
        g2.addWidget(self.btn_rr, 0, 1)
        self.btn_rall = QPushButton(" All pages ▾")
        self.btn_rall.setToolTip("Rotate every page at once")
        rm = QMenu(self.btn_rall)
        rm.addAction("Rotate all left", lambda: self.rotate_all(-90))
        rm.addAction("Rotate all right", lambda: self.rotate_all(90))
        rm.addAction("Rotate all 180°", lambda: self.rotate_all(180))
        self.btn_rall.setMenu(rm)
        g2.addWidget(self.btn_rall, 1, 0, 1, 2)
        self.btn_detect = self.tool_button("Auto-detect", "scan", self.redetect, "Find the page edges again")
        self.btn_whole = self.tool_button("Whole photo", "expand", self.whole_image, "Don't crop – keep the whole photo")
        g2.addWidget(self.btn_detect, 2, 0)
        g2.addWidget(self.btn_whole, 2, 1)
        lay.addLayout(g2)

        lay.addSpacing(4)
        section("Save")
        # where files go
        loc = QFrame()
        loc.setObjectName("feature")
        ll = QVBoxLayout(loc)
        ll.setContentsMargins(10, 8, 10, 10)
        ll.setSpacing(6)
        cap = QLabel("Save to")
        cap.setObjectName("muted")
        ll.addWidget(cap)
        self.save_dir_lbl = QLabel()
        self.save_dir_lbl.setObjectName("featureTitle")
        self.save_dir_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
        ll.addWidget(self.save_dir_lbl)
        r = QHBoxLayout()
        r.setSpacing(6)
        self.btn_change_dir = self.tool_button("Change…", "folder", self.choose_save_dir,
                                               "Choose the folder where cleaned files are saved")
        self.btn_open_dir = QPushButton("Open")
        self.btn_open_dir.setToolTip("Open the save folder")
        self.btn_open_dir.clicked.connect(lambda: self.reveal(self.save_dir))
        r.addWidget(self.btn_change_dir, 1)
        r.addWidget(self.btn_open_dir)
        ll.addLayout(r)
        fr = QHBoxLayout()
        fl = QLabel("Format")
        fl.setObjectName("muted")
        fr.addWidget(fl)
        self.fmt = QComboBox()
        self.fmt.addItems(["PNG – best quality", "JPG – smaller file", "PDF"])
        self.fmt.setToolTip("File type for “Save this page” and “Save all pages”")
        fr.addWidget(self.fmt, 1)
        ll.addLayout(fr)
        self.ask_each = QCheckBox("Ask where to save each time")
        self.ask_each.setToolTip("Show a Save dialog for every save instead of using the folder above")
        ll.addWidget(self.ask_each)
        lay.addWidget(loc)
        lay.addSpacing(2)

        self.btn_page = self.tool_button("Save this page", "download", self.export_current,
                                         "Save the current page (Ctrl+S)", kind="primary", icon_color="on_accent")
        self.btn_all = self.tool_button("Save all pages", "folder", self.export_all,
                                        "Save every page as a separate file (Ctrl+Shift+S)")
        self.btn_pdf = self.tool_button("Save all as one PDF", "pdf", self.export_pdf,
                                        "Combine every page into one PDF (Ctrl+P)")
        self.btn_idsheet = self.tool_button("ID card sheet (A4)", "idcard", self.id_sheet,
                                            "Front and back of an ID card on one printable A4 page (Ctrl+I)")
        for b in (self.btn_page, self.btn_all, self.btn_pdf, self.btn_idsheet):
            b.setMinimumHeight(36)
            b.setStyleSheet("text-align: left; padding-left: 12px;")
            lay.addWidget(b)
        lay.addStretch()
        return insp

    # ---- save location
    def default_save_dir(self):
        base = QStandardPaths.writableLocation(QStandardPaths.PicturesLocation) or os.path.expanduser("~")
        return os.path.join(base, "DocClean")

    def set_save_dir(self, path):
        self.save_dir = path
        self.settings_store.setValue("save_dir", path)
        shown = path.replace(os.path.expanduser("~"), "~", 1)
        self.save_dir_lbl.setText(self.save_dir_lbl.fontMetrics().elidedText(shown, Qt.ElideMiddle, 230))
        self.save_dir_lbl.setToolTip(path)

    def choose_save_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Where should cleaned files be saved?", self.save_dir)
        if d:
            self.set_save_dir(d)
            self.status(f"Cleaned files will be saved to {d}")

    def ensure_save_dir(self):
        try:
            os.makedirs(self.save_dir, exist_ok=True)
            return True
        except OSError as e:
            QMessageBox.warning(self, APP_NAME, f"Can't use the save folder:\n{self.save_dir}\n\n{e}\n\nPlease choose another folder.")
            self.choose_save_dir()
            return os.path.isdir(self.save_dir)

    @staticmethod
    def unique_path(folder, name):
        """folder/name, adding (2), (3)… instead of overwriting an existing file."""
        base, ext = os.path.splitext(name)
        path, n = os.path.join(folder, name), 2
        while os.path.exists(path):
            path = os.path.join(folder, f"{base} ({n}){ext}")
            n += 1
        return path

    def fmt_ext(self):
        return [".png", ".jpg", ".pdf"][self.fmt.currentIndex()]

    def target_path(self, suggested_name, filters, title="Save"):
        """Where to write: the save folder, or a dialog if the user wants to choose each time."""
        if self.ask_each.isChecked():
            start = os.path.join(self.save_dir if os.path.isdir(self.save_dir) else self.last_dir, suggested_name)
            path, _ = QFileDialog.getSaveFileName(self, title, start, filters)
            if path:
                ext = os.path.splitext(suggested_name)[1]
                if not os.path.splitext(path)[1]:
                    path += ext
                self.set_save_dir(os.path.dirname(path))
            return path or None
        if not self.ensure_save_dir():
            return None
        return self.unique_path(self.save_dir, suggested_name)

    def reveal(self, path):
        """Open the folder in Explorer, selecting the file if one is given."""
        if not path:
            return
        if sys.platform == "win32":
            if os.path.isfile(path):
                subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
            else:
                os.makedirs(path, exist_ok=True)
                os.startfile(path)  # noqa: S606 – opens Explorer
        else:
            target = path if os.path.isdir(path) else os.path.dirname(path)
            os.makedirs(target, exist_ok=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(target))

    # ---- theme
    def set_theme_mode(self, mode):
        self.theme_mode = mode
        self.settings_store.setValue("theme", mode)
        self.apply_theme()

    def apply_theme(self):
        name = ui_theme.resolve(self.theme_mode)
        t = self.t = ui_theme.THEMES[name]
        app = QApplication.instance()
        app.setPalette(ui_theme.palette(t))
        app.setStyleSheet(ui_theme.stylesheet(t))
        for w, ic, col in self.icon_targets:
            w.setIcon(ui_theme.icon(ic, t[col]))
        self.btn_theme.setIcon(ui_theme.icon({"system": "auto", "light": "sun", "dark": "moon"}[self.theme_mode], t["text"]))
        for a in self.theme_menu.actions():
            a.setChecked(a.data() == self.theme_mode)
        for v in (self.editor, self.result, self.compare, self.drop):
            v.set_theme(t)
        ui_theme.set_dark_titlebar(self, name == "dark")
        self.refresh_thumbs()

    # ---- helpers
    def status(self, text):
        self.statusBar().showMessage(text)

    def saved(self, path, count=1):
        self.last_saved = path
        where = os.path.dirname(path) if os.path.isfile(path) else path
        self.status(f"Saved {count} file(s) to {where}" if count > 1 else f"Saved  {path}")
        self.btn_show_saved.show()

    def current(self) -> Page | None:
        r = self.list.currentRow()
        return self.pages[r] if 0 <= r < len(self.pages) else None

    def settings(self):
        return engine.MODES[max(0, self.style_group.checkedId())], self.sharp.value() / 10.0

    def update_enabled(self):
        has = bool(self.pages)
        self.stack.setCurrentIndex(1 if has else 0)
        for b in (self.btn_remove, self.btn_clear):
            b.setEnabled(has)
        self.pages_title.setText(f"Pages  ·  {len(self.pages)}")

    def list_item_text(self, page):
        name = self.list.fontMetrics().elidedText(page.name, Qt.ElideMiddle, max(80, self.list.viewport().width() - 96))
        return f"{name}\n{'Auto-detected' if page.found else 'Check the corners'}"

    def refresh_thumb(self, i):
        if 0 <= i < len(self.pages):
            p = self.pages[i]
            item = self.list.item(i)
            item.setIcon(p.thumbnail(self.t))
            item.setText(self.list_item_text(p))
            item.setToolTip(p.name if p.found else
                            "Page edges not found automatically – drag the blue corners onto the page.")

    def refresh_thumbs(self):
        for i in range(len(self.pages)):
            self.refresh_thumb(i)

    def refresh_thumbs_later(self):
        pass  # thumbnails show the straightened crop, which doesn't depend on style

    def closeEvent(self, e):
        s = self.settings_store
        s.setValue("geometry", self.saveGeometry())
        s.setValue("style", self.style_group.checkedId())
        s.setValue("sharp", self.sharp.value())
        s.setValue("last_dir", self.last_dir)
        super().closeEvent(e)

    def about(self):
        QMessageBox.about(self, f"About {APP_NAME}",
                          f"<h3>{APP_NAME} {APP_VERSION}</h3>"
                          "<p>Removes the background from photos of documents and makes them sharp and readable.</p>"
                          "<p>Everything runs offline on this computer.</p>"
                          f'<p><a href="{REPO_URL}">{REPO_URL}</a></p>')

    # ---- drag & drop
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
            self.drop.set_hover(True)

    def dragLeaveEvent(self, e):
        self.drop.set_hover(False)

    def dropEvent(self, e):
        self.drop.set_hover(False)
        paths = []
        for u in e.mimeData().urls():
            p = u.toLocalFile()
            if os.path.isdir(p):
                paths += [os.path.join(p, f) for f in sorted(os.listdir(p))]
            else:
                paths.append(p)
        self.add_paths(paths)

    # ---- page management
    def add_images(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Add document photos", self.last_dir,
            "Images (*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp);;All files (*)")
        self.add_paths(paths)

    def add_paths(self, paths):
        paths = [p for p in paths if p.lower().endswith(IMAGE_EXTS)]
        if not paths:
            return
        self.last_dir = os.path.dirname(paths[0])
        first_new = len(self.pages)

        def prepare(path):  # runs on a worker thread, several photos at once
            page = Page(path)
            page.ensure_corners()
            page.thumb_source()
            return page

        t0 = time.perf_counter()
        label = "Finding the page in your photo…" if len(paths) == 1 else f"Finding the pages in {len(paths)} photos…"
        pages, errors = run_in_background(self, prepare, paths, label)
        for page in pages:
            if page is None:
                continue
            self.pages.append(page)
            self.list.addItem(QListWidgetItem())
            self.refresh_thumb(len(self.pages) - 1)
        if errors:
            QMessageBox.warning(self, APP_NAME, "Could not open:\n" + "\n".join(os.path.basename(e) for e in errors))
        self.update_enabled()
        if len(self.pages) > first_new:
            self.list.setCurrentRow(first_new)
        added = self.pages[first_new:]
        unsure = sum(1 for p in added if not p.found)
        msg = f"Added {len(added)} photo(s) in {time.perf_counter() - t0:.1f} s"
        if unsure:
            msg += f" – {unsure} need their corners checked (orange badge)"
        self.status(msg)

    def remove_selected(self):
        r = self.list.currentRow()
        if r < 0:
            return
        self.pages.pop(r)
        self.list.takeItem(r)
        self.update_enabled()
        if not self.pages:
            self.show_page(-1)

    def clear_all(self):
        if len(self.pages) > 3 and QMessageBox.question(
                self, APP_NAME, f"Remove all {len(self.pages)} pages?") != QMessageBox.Yes:
            return
        self.pages.clear()
        self.list.clear()
        self.update_enabled()
        self.show_page(-1)

    # ---- preview
    def show_page(self, row):
        page = self.current()
        if page is None:
            self.editor.clear()
            self.result.set_message("")
            self.compare.clear()
            return
        self.editor.load(to_qimage(page.img), page.corners)
        if not page.found:
            self.status("Couldn't find the page edges automatically – drag the blue corners onto the page corners.")
        self.refresh()

    def on_corners_changed(self, corners):
        page = self.current()
        if page is not None:
            page.corners = corners
            page.found = True
            self.refresh_thumb(self.list.currentRow())
            self.refresh()

    def refresh(self):
        page = self.current()
        if page is None:
            return
        self.token += 1
        mode, sharp = self.settings()
        job = PreviewJob(self.token, page, mode, sharp)
        job.setAutoDelete(False)
        self.jobs.add(job)  # keep alive until it reports back
        job.signals.done.connect(lambda t, imgs, j=job: (self.jobs.discard(j), self.on_preview(t, imgs)))
        job.signals.failed.connect(lambda t, err, j=job: (self.jobs.discard(j),
                                   self.status("Processing error: " + err.splitlines()[-1])))
        self.status("Processing…")
        self.pool.start(job)

    def on_preview(self, token, imgs):
        if token != self.token:
            return  # a newer request is pending
        after, before = imgs
        qa = to_qimage(after)
        self.result.set_image(qa)
        self.compare.set_images(to_qimage(before), qa)
        self.status("Preview ready – drag the slider in “Before / after” to compare")
        # Get the full-quality version ready now, so Save is instant.
        page = self.current()
        if page is not None:
            mode, sharp = self.settings()
            if not page.has_full(mode, sharp):
                self.pool.start(PrerenderJob(page, mode, sharp))

    def rotate(self, deg):
        page = self.current()
        if page:
            page.rotation = (page.rotation + deg) % 360
            self.refresh_thumb(self.list.currentRow())
            self.refresh()

    def rotate_all(self, deg):
        for page in self.pages:
            page.rotation = (page.rotation + deg) % 360
        self.refresh_thumbs()
        self.refresh()

    def redetect(self):
        page = self.current()
        if page:
            page.corners, page.found = engine.detect_document(page.img)
            self.refresh_thumb(self.list.currentRow())
            self.show_page(self.list.currentRow())

    def whole_image(self):
        page = self.current()
        if page:
            page.corners = engine.full_frame(page.img)
            page.found = True
            self.refresh_thumb(self.list.currentRow())
            self.show_page(self.list.currentRow())

    # ---- export
    def render_full(self, page):
        mode, sharp = self.settings()
        return page.render_full(mode, sharp)

    def id_sheet(self):
        if not self.pages:
            return
        IdSheetDialog(self).exec()

    @staticmethod
    def write(path, img):
        if path.lower().endswith(".pdf"):
            engine.save_pdf(path, [img])
        else:
            engine.save_image(path, img)

    def export_current(self):
        page = self.current()
        if not page:
            return
        ext = self.fmt_ext()
        flt = {".png": "PNG (*.png)", ".jpg": "JPEG (*.jpg)", ".pdf": "PDF (*.pdf)"}[ext]
        path = self.target_path(os.path.splitext(page.name)[0] + "_clean" + ext, flt, "Save page")
        if not path:
            return
        t0 = time.perf_counter()
        _, errors = run_in_background(self, lambda p: self.write(path, self.render_full(p)), [page], "Saving…")
        if errors:
            QMessageBox.critical(self, APP_NAME, "Could not save:\n" + errors[0])
            return
        self.saved(path)
        self.status(f"Saved in {time.perf_counter() - t0:.1f} s  →  {path}")

    def export_all(self):
        if not self.pages:
            return
        if self.ask_each.isChecked():
            folder = QFileDialog.getExistingDirectory(self, "Choose a folder for the cleaned pages", self.save_dir)
            if not folder:
                return
            self.set_save_dir(folder)
        elif not self.ensure_save_dir():
            return
        folder, ext = self.save_dir, self.fmt_ext()
        # pick every file name up front so parallel saves never clash
        taken, jobs = set(), []
        for page in self.pages:
            path = self.unique_path(folder, os.path.splitext(page.name)[0] + "_clean" + ext)
            base, e = os.path.splitext(path)
            n = 2
            while path in taken:
                path = f"{base} ({n}){e}"
                n += 1
            taken.add(path)
            jobs.append((page, path))
        t0 = time.perf_counter()
        results, errors = run_in_background(
            self, lambda job: (self.write(job[1], self.render_full(job[0])), job[1])[1], jobs,
            f"Cleaning and saving {len(jobs)} pages…")
        saved = [r for r in results if r]
        if errors:
            QMessageBox.warning(self, APP_NAME, "Some pages could not be saved:\n" + "\n".join(errors))
        if saved:
            self.saved(saved[0], len(saved))
            self.status(f"Saved {len(saved)} page(s) in {time.perf_counter() - t0:.1f} s  →  {folder}")

    def export_pdf(self):
        if not self.pages:
            return
        path = self.target_path("documents.pdf", "PDF (*.pdf)", "Save PDF")
        if not path:
            return
        t0 = time.perf_counter()
        outs, errors = run_in_background(self, self.render_full, self.pages,
                                         f"Cleaning {len(self.pages)} pages for the PDF…")
        if errors or any(o is None for o in outs):
            if errors:
                QMessageBox.warning(self, APP_NAME, "Could not build the PDF:\n" + "\n".join(errors))
            return
        _, errors = run_in_background(self, lambda _: engine.save_pdf(path, outs), [0], "Writing PDF…")
        if errors:
            QMessageBox.critical(self, APP_NAME, "Could not save:\n" + errors[0])
            return
        self.saved(path)
        self.status(f"Saved {len(outs)}-page PDF in {time.perf_counter() - t0:.1f} s  →  {path}")

def selftest(out_dir: str) -> int:
    """Headless check used by the Windows build: model loads, a synthetic
    skewed document is detected, cleaned and saved as PNG, PDF and an ID sheet,
    and the full window (including the new views) can be built."""
    os.makedirs(out_dir, exist_ok=True)
    log = open(os.path.join(out_dir, "selftest.log"), "w", encoding="utf-8")
    try:
        log.write(f"version={APP_VERSION}\n")
        assert engine._get_net() is not None, "AI model missing from build"
        page = np.full((1400, 1000, 3), 245, np.uint8)
        for i in range(25):
            cv2.putText(page, f"Line {i:02d} The quick brown fox 12.50", (60, 80 + 45 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2)
        bg = np.full((2000, 1600, 3), (40, 70, 110), np.uint8)
        src = np.float32([[0, 0], [999, 0], [999, 1399], [0, 1399]])
        dst = np.float32([[300, 250], [1250, 330], [1330, 1700], [200, 1600]])
        M = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(page, M, (1600, 2000))
        mask = cv2.warpPerspective(np.full((1400, 1000), 255, np.uint8), M, (1600, 2000))
        bg[mask > 0] = warped[mask > 0]
        corners, found = engine.detect_document(bg)
        err = float(np.abs(engine.order_corners(corners) - dst).max())
        log.write(f"found={found} max_corner_error_px={err:.1f}\n")
        assert found and err < 40, "document not detected"
        outs = [engine.process(bg, corners, m) for m in engine.MODES]
        engine.save_image(os.path.join(out_dir, "selftest.png"), outs[0])
        engine.save_pdf(os.path.join(out_dir, "selftest.pdf"), outs)
        sheet = engine.make_id_sheet(outs[0], outs[1], dpi=300)
        assert sheet.shape[:2] == (3508, 2480), f"ID sheet size {sheet.shape}"
        engine.save_pdf(os.path.join(out_dir, "selftest_idsheet.pdf"), [sheet], dpi=300)
        # speed of the cleanup itself (full quality, every style)
        for m in engine.MODES[:3]:
            t0 = time.perf_counter()
            for _ in range(3):
                engine.process(bg, corners, m)
            log.write(f"process[{m}] {(time.perf_counter() - t0) / 3:.3f}s per page\n")

        app = QApplication.instance() or QApplication(sys.argv[:1])
        w = MainWindow()
        w.settings_store = QSettings(os.path.join(out_dir, "settings.ini"), QSettings.IniFormat)  # don't touch user prefs
        for mode in ("light", "dark", "system"):
            w.theme_mode = mode
            w.apply_theme()
        # real add + save flow, saving into out_dir without dialogs
        photos = []
        for i in range(4):
            p = os.path.join(out_dir, f"photo{i}.jpg")
            engine.save_image(p, bg)
            photos.append(p)
        t0 = time.perf_counter()
        w.add_paths(photos)
        log.write(f"add 4 photos {time.perf_counter() - t0:.2f}s\n")
        assert len(w.pages) == 4 and all(p.found for p in w.pages), "photos not added"
        w.ask_each.setChecked(False)
        w.set_save_dir(os.path.join(out_dir, "saved"))
        for idx, label in ((0, "png"), (1, "jpg")):
            w.fmt.setCurrentIndex(idx)
            t0 = time.perf_counter()
            w.export_current()
            log.write(f"save page as {label} {time.perf_counter() - t0:.2f}s\n")
        t0 = time.perf_counter()
        w.export_all()
        log.write(f"save all 4 pages {time.perf_counter() - t0:.2f}s\n")
        t0 = time.perf_counter()
        w.export_pdf()
        log.write(f"save 4-page PDF {time.perf_counter() - t0:.2f}s\n")
        files = sorted(os.listdir(os.path.join(out_dir, "saved")))
        log.write(f"saved files: {files}\n")
        assert "documents.pdf" in files and len(files) >= 7, "saving failed"
        w.compare.set_images(to_qimage(outs[3]), to_qimage(outs[0]))
        w.resize(1300, 820)
        w.grab().save(os.path.join(out_dir, "selftest_window.png"))
        log.write("OK\n")
        return 0
    except Exception:
        log.write(traceback.format_exc())
        return 1
    finally:
        log.close()


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--selftest":
        sys.exit(selftest(sys.argv[2] if len(sys.argv) > 2 else "selftest-out"))
    if sys.platform == "win32":
        try:  # show our own icon in the Windows taskbar
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("docclean.app")
        except Exception:
            pass
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setStyle("Fusion")
    icon = resource_path("icon.ico")
    if os.path.exists(icon):
        app.setWindowIcon(QIcon(icon))
    w = MainWindow()
    w.show()
    if len(sys.argv) > 1:
        w.add_paths(sys.argv[1:])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
