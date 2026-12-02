"""Retro desktop theme in the style of the Atari GEM 3D look (TOS 4 era).

Grey bevelled 3D controls with black outlines, a white menu bar that
inverts the selected item, a green desktop, and panels framed as windows
with a striped title bar. Original drawing code; no Atari artwork or fonts.
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPalette, QPen
from PySide6.QtWidgets import QFrame, QProxyStyle, QStyle, QVBoxLayout, QWidget

FACE = QColor(192, 192, 192)      # 3D object face
LIGHT = QColor(255, 255, 255)     # bevel highlight
SHADOW = QColor(128, 128, 128)    # bevel shadow
INK = QColor(0, 0, 0)
PRESSED = QColor(168, 168, 168)
DESKTOP = QColor(0, 136, 72)      # green desktop

FONT_FAMILIES = ["Atari ST 8x16 System Font", "Consolas", "Lucida Console", "Courier New"]


def _bevel(p: QPainter, r: QRect, sunken: bool, fill: QColor) -> None:
    """Black outline, then a 2px light/dark bevel inside it."""
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
    p.fillRect(r, fill)
    p.setPen(QPen(INK, 1))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRect(r.adjusted(0, 0, -1, -1))
    tl, br = (SHADOW, LIGHT) if sunken else (LIGHT, SHADOW)
    inner = r.adjusted(1, 1, -2, -2)
    for i in range(2):
        a = inner.adjusted(i, i, -i, -i)
        p.setPen(tl)
        p.drawLine(a.topLeft(), a.topRight())
        p.drawLine(a.topLeft(), a.bottomLeft())
        p.setPen(br)
        p.drawLine(a.bottomLeft(), a.bottomRight())
        p.drawLine(a.topRight(), a.bottomRight())
    p.restore()


class GemStyle(QProxyStyle):
    def __init__(self):
        super().__init__("Fusion")

    def drawPrimitive(self, element, option, painter, widget=None):
        PE = QStyle.PrimitiveElement
        st = option.state
        if element in (PE.PE_PanelButtonCommand, PE.PE_PanelButtonBevel, PE.PE_PanelButtonTool):
            sunken = bool(st & (QStyle.StateFlag.State_Sunken | QStyle.StateFlag.State_On))
            r = option.rect
            if element == PE.PE_PanelButtonCommand and getattr(option, "features", 0) & \
                    option.ButtonFeature.DefaultButton:
                # default button: extra black ring, as on GEM dialogs
                painter.save()
                painter.setPen(QPen(INK, 1))
                painter.drawRect(r.adjusted(0, 0, -1, -1))
                painter.restore()
                r = r.adjusted(2, 2, -2, -2)
            _bevel(painter, r, sunken, PRESSED if sunken else FACE)
            return
        if element == PE.PE_FrameFocusRect:
            return
        if element in (PE.PE_PanelLineEdit, PE.PE_FrameLineEdit):
            painter.save()
            painter.fillRect(option.rect, LIGHT)
            painter.setPen(QPen(INK, 1))
            painter.drawRect(option.rect.adjusted(0, 0, -1, -1))
            painter.restore()
            return
        if element == PE.PE_IndicatorCheckBox:
            r = option.rect
            _bevel(painter, r, True, LIGHT)
            if st & QStyle.StateFlag.State_On:
                painter.save()
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                painter.setPen(QPen(INK, 2))
                x, y, w, h = r.x(), r.y(), r.width(), r.height()
                painter.drawLine(x + w * 0.25, y + h * 0.52, x + w * 0.44, y + h * 0.72)
                painter.drawLine(x + w * 0.44, y + h * 0.72, x + w * 0.78, y + h * 0.28)
                painter.restore()
            return
        super().drawPrimitive(element, option, painter, widget)

    def pixelMetric(self, metric, option=None, widget=None):
        PM = QStyle.PixelMetric
        if metric in (PM.PM_IndicatorWidth, PM.PM_IndicatorHeight):
            return 16
        if metric == PM.PM_ButtonShiftHorizontal or metric == PM.PM_ButtonShiftVertical:
            return 1
        return super().pixelMetric(metric, option, widget)


STYLESHEET = """
QMenuBar { background: white; color: black; border-bottom: 1px solid black; }
QMenuBar::item { padding: 3px 10px; background: transparent; }
QMenuBar::item:selected, QMenuBar::item:pressed { background: black; color: white; }
QMenu { background: white; color: black; border: 1px solid black; }
QMenu::item { padding: 4px 22px 4px 14px; }
QMenu::item:selected { background: black; color: white; }
QMenu::item:disabled { color: #808080; }
QMenu::separator { height: 1px; background: #808080; margin: 3px 0; }
QStatusBar { background: #c0c0c0; border-top: 1px solid black; color: black; }
QToolTip { background: white; color: black; border: 1px solid black; padding: 2px; }
QMessageBox, QDialog, QProgressDialog { background: #c0c0c0; }
QSlider { min-height: 20px; }
QSlider::groove:horizontal { height: 8px; background: #a0a0a0; border: 1px solid black; }
QSlider::handle:horizontal {
    width: 14px; margin: -5px 0; background: #c0c0c0;
    border: 1px solid black; border-top-color: black;
}
QSlider::handle:horizontal:hover { background: #d8d8d8; }
QProgressBar { background: white; border: 1px solid black; text-align: center; color: black; }
QProgressBar::chunk { background: #404040; }
"""


def apply(app) -> None:
    app.setStyle(GemStyle())
    pal = QPalette()
    for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
        pal.setColor(group, QPalette.ColorRole.Window, FACE)
        pal.setColor(group, QPalette.ColorRole.WindowText, INK)
        pal.setColor(group, QPalette.ColorRole.Button, FACE)
        pal.setColor(group, QPalette.ColorRole.ButtonText, INK)
        pal.setColor(group, QPalette.ColorRole.Base, LIGHT)
        pal.setColor(group, QPalette.ColorRole.AlternateBase, QColor(232, 232, 232))
        pal.setColor(group, QPalette.ColorRole.Text, INK)
        pal.setColor(group, QPalette.ColorRole.Highlight, INK)
        pal.setColor(group, QPalette.ColorRole.HighlightedText, LIGHT)
        pal.setColor(group, QPalette.ColorRole.Light, LIGHT)
        pal.setColor(group, QPalette.ColorRole.Midlight, QColor(224, 224, 224))
        pal.setColor(group, QPalette.ColorRole.Mid, QColor(160, 160, 160))
        pal.setColor(group, QPalette.ColorRole.Dark, SHADOW)
        pal.setColor(group, QPalette.ColorRole.Shadow, INK)
        pal.setColor(group, QPalette.ColorRole.ToolTipBase, LIGHT)
        pal.setColor(group, QPalette.ColorRole.ToolTipText, INK)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Window, FACE)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Button, FACE)
    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.ButtonText, QPalette.ColorRole.Text):
        pal.setColor(QPalette.ColorGroup.Disabled, role, SHADOW)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Light, FACE)
    app.setPalette(pal)
    font = QFont()
    font.setFamilies(FONT_FAMILIES)
    font.setPointSize(10)
    font.setStyleHint(QFont.StyleHint.TypeWriter)
    app.setFont(font)
    app.setStyleSheet(STYLESHEET)


class GemTitle(QWidget):
    """Striped title bar with the title in a centred box."""

    def __init__(self, title: str = ""):
        super().__init__()
        self._title = title
        self.setFixedHeight(22)

    def setTitle(self, title: str) -> None:
        self._title = title
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        r = self.rect()
        _bevel(p, r, False, FACE)
        p.setPen(QPen(QColor(72, 72, 72), 1))
        for y in range(r.top() + 5, r.bottom() - 3, 2):
            p.drawLine(r.left() + 5, y, r.right() - 5, y)
        font = QFont(self.font())
        font.setBold(True)
        p.setFont(font)
        fm = p.fontMetrics()
        text = fm.elidedText(self._title, Qt.TextElideMode.ElideMiddle, max(10, r.width() - 40))
        tw = fm.horizontalAdvance(text) + 16
        box = QRectF((r.width() - tw) / 2, 3, tw, r.height() - 6)
        p.fillRect(box, FACE)
        p.setPen(INK)
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)


class GemWindow(QFrame):
    """A panel drawn as a GEM-style window: black frame, striped title, grey body."""

    def __init__(self, title: str, content: QWidget):
        super().__init__()
        self.setObjectName("gemWindow")
        self.setStyleSheet("#gemWindow { background: #c0c0c0; border: 1px solid black; }")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(1, 1, 1, 1)
        lay.setSpacing(0)
        self.title = GemTitle(title)
        lay.addWidget(self.title)
        body = QWidget()
        bl = QVBoxLayout(body)
        bl.setContentsMargins(6, 6, 6, 6)
        bl.addWidget(content)
        lay.addWidget(body, 1)


class Desktop(QWidget):
    """Green desktop background behind the windows."""

    def paintEvent(self, _):
        QPainter(self).fillRect(self.rect(), DESKTOP)


def logo_path(s: float) -> QPainterPath:
    """The AVC roundel as one vector path, s x s pixels."""
    c = s / 2
    ring = QPainterPath()
    ring.setFillRule(Qt.FillRule.OddEvenFill)
    r_out, r_in = s * 0.47, s * 0.47 - max(3.0, s * 0.05)
    ring.addEllipse(QPointF(c, c), r_out, r_out)
    ring.addEllipse(QPointF(c, c), r_in, r_in)

    def centred_text(text: str, px: float, weight, baseline: float, spacing: float = 0.0,
                     families=("Arial Black", "Segoe UI Black", "Arial", "Helvetica"),
                     max_width: float = 0.0):
        f = QFont()
        f.setFamilies(list(families))
        f.setPixelSize(max(1, round(px)))
        f.setWeight(weight)
        if spacing:
            f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, spacing)
        w = QFontMetricsF(f).horizontalAdvance(text)
        if max_width and w > max_width:  # shrink to fit inside the ring
            f.setPixelSize(max(1, int(f.pixelSize() * max_width / w)))
            w = QFontMetricsF(f).horizontalAdvance(text)
        p = QPainterPath()
        p.addText(QPointF(c - w / 2, baseline), f, text)
        return p

    text = QPainterPath()
    text.addPath(centred_text("AVC", s * 0.30, QFont.Weight.Black, s * 0.58))
    text.addPath(centred_text("TECHNOLOGY LTD", s * 0.085, QFont.Weight.Bold, s * 0.72, 0.0,
                              ("Arial", "Segoe UI", "Helvetica"), max_width=s * 0.66))
    # centre the two lines, as one block, vertically in the ring
    text.translate(0, c - text.boundingRect().center().y())
    path = QPainterPath(ring)
    path.addPath(text)
    return path



class EmbossedLogo(QWidget):
    """The AVC Technology Ltd roundel, pressed into the grey panel.

    Drawn as vector shapes (ring, "AVC", "TECHNOLOGY LTD") with a light edge
    on the top-left and a shadow on the bottom-right, like the 3D controls.
    """

    def __init__(self, size: int = 112):
        super().__init__()
        self.setFixedSize(size, size)
        self.setToolTip("AVC Technology Ltd")

    def _path(self) -> QPainterPath:
        return logo_path(float(self.width()))

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        path = self._path()
        # pressed-in emboss: shadow top-left, highlight bottom-right, face on top
        for (dx, dy), colour in (((-1, -1), SHADOW), ((1, 1), LIGHT), ((0, 0), QColor(176, 176, 176))):
            p.save()
            p.translate(dx, dy)
            p.setBrush(colour)
            p.drawPath(path)
            p.restore()


def watermark_bgra(frame_w: int, frame_h: int, opacity: float = 0.6):
    """The logo as a BGRA image sized for a frame (about 14% of its height).

    White roundel with a soft dark edge so it shows on light and dark footage.
    Needs a running QGuiApplication (fonts); call it on the UI thread.
    """
    import numpy as np
    from PySide6.QtGui import QImage

    size = int(max(48, min(frame_w, frame_h) * 0.14))
    img = QImage(size, size, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    path = logo_path(float(size) - 2)
    p.translate(1, 1)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(QColor(0, 0, 0, 150), max(1.5, size / 40)))
    p.drawPath(path)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(255, 255, 255))
    p.drawPath(path)
    p.end()
    ptr = img.constBits()
    arr = np.frombuffer(ptr, np.uint8).reshape(size, img.bytesPerLine() // 4, 4)[:, :size].copy()
    arr[:, :, 3] = (arr[:, :, 3].astype(np.float32) * opacity).astype(np.uint8)
    return arr  # B, G, R, A (Format_ARGB32 on little-endian)
