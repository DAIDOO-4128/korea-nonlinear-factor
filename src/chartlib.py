"""LegacyCanvas(fin_canvas.py) 위에 얹는 얇은 축/패널 헬퍼."""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 같은 폴더의 fin_canvas.py
from fin_canvas import LEGACY_PALETTE as P  # noqa: E402
from fin_canvas import LegacyCanvas  # noqa: E402, F401


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    span = hi - lo
    raw = span / max(n, 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = min((1, 2, 2.5, 5, 10), key=lambda m: abs(m * mag - raw)) * mag
    start = math.floor(lo / step) * step
    out, v = [], start
    while v <= hi + step * 1e-6:
        if v >= lo - step * 1e-6:
            out.append(round(v, 10))
        v += step
    return out


class Panel:
    def __init__(self, c, box, xlim, ylim):
        self.c = c
        self.x0, self.y0, self.x1, self.y1 = box
        self.xlim, self.ylim = xlim, ylim

    def X(self, v):
        return self.x0 + (v - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * (self.x1 - self.x0)

    def Y(self, v):
        return self.y1 - (v - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * (self.y1 - self.y0)

    def title(self, text, size=14.5):
        self.c.text(self.x0, self.y0 - 30, text, size=size, bold=True, color=P["ink"], anchor="la")

    def yaxis(self, ticks=None, fmt="{:.1f}", size=12.5, n=5, zero_line=True):
        ticks = ticks if ticks is not None else nice_ticks(*self.ylim, n=n)
        for t in ticks:
            y = self.Y(t)
            self.c.line([(self.x0, y), (self.x1, y)], color=P["grid"], width=1.0)
            self.c.text(self.x0 - 8, y, "0" if abs(t) < 1e-9 else fmt.format(t), size=size, color=P["charcoal"], anchor="rm")
        if zero_line and self.ylim[0] < 0 < self.ylim[1]:
            self.c.line([(self.x0, self.Y(0)), (self.x1, self.Y(0))], color=P["axis"], width=1.4)

    def xaxis(self, ticks, size=12.5, at_bottom=True):
        y = self.y1
        self.c.line([(self.x0, y), (self.x1, y)], color=P["axis"], width=1.4 if at_bottom else 1.0)
        for v, lbl in ticks:
            x = self.X(v)
            self.c.line([(x, y), (x, y + 4)], color=P["axis"], width=1.2)
            self.c.text(x, y + 8, lbl, size=size, color=P["charcoal"], anchor="ma")

    def xlabel(self, text, size=12):
        self.c.text((self.x0 + self.x1) / 2, self.y1 + 30, text, size=size, color=P["sub"], anchor="ma")

    def line(self, xs, ys, color, width=2.4, dashed=None, alpha=255):
        pts = [(self.X(x), self.Y(y)) for x, y in zip(xs, ys) if y == y]
        self.c.line(pts, color=color, width=width, dashed=dashed, alpha=alpha)

    def dots(self, xs, ys, color, r=3.2):
        for x, y in zip(xs, ys):
            if y == y:
                self.c.circle(self.X(x), self.Y(y), r=r, fill=color)

    def bars(self, xs, ys, half_w, color, offset=0.0):
        for x, y in zip(xs, ys):
            if y == y:
                cx = self.X(x) + offset
                self.c.rect(cx - half_w, self.Y(0), cx + half_w, self.Y(y), fill=color)

    def band(self, xa, xb, color, alpha=255):
        self.c.rect(self.X(xa), self.y0, self.X(xb), self.y1, fill=color, fill_alpha=alpha)

    def end_label(self, x, y, text, color, size=12.5, dx=6, bold=True):
        self.c.text(self.X(x) + dx, self.Y(y), text, size=size, color=color, bold=bold, anchor="lm")


def grid(box, nrows, ncols, hgap=70, vgap=78, top_pad=34):
    """box 안을 nrows x ncols 패널로 분할 (각 패널 위에 소제목 공간 top_pad)."""
    x0, y0, x1, y1 = box
    pw = (x1 - x0 - hgap * (ncols - 1)) / ncols
    ph = (y1 - y0 - vgap * (nrows - 1) - top_pad * nrows) / nrows
    out = []
    for r in range(nrows):
        for c in range(ncols):
            px = x0 + c * (pw + hgap)
            py = y0 + top_pad + r * (ph + vgap + top_pad)
            out.append((px, py, px + pw, py + ph))
    return out


def scatter(c, panel, xs, ys, color, r=2.2, alpha=120):
    """점 여러 개를 한 레이어에 그려 한 번만 합성한다(산포도용)."""
    from fin_canvas import hex_rgba
    from PIL import Image, ImageDraw

    layer = Image.new("RGBA", (c.W, c.H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer, "RGBA")
    col = hex_rgba(color, alpha)
    sr = c.S(r)
    x0, x1 = panel.x0, panel.x1
    y0, y1 = panel.y0, panel.y1
    for x, y in zip(xs, ys):
        if x != x or y != y:
            continue
        px, py = panel.X(x), panel.Y(y)
        if px < x0 or px > x1 or py < y0 or py > y1:
            continue
        sx, sy = c.S(px), c.S(py)
        d.ellipse((sx - sr, sy - sr, sx + sr, sy + sr), fill=col)
    c.base = Image.alpha_composite(c.base, layer)
    c.draw = ImageDraw.Draw(c.base, "RGBA")
