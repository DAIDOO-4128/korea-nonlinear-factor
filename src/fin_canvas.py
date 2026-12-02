#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fin_canvas.py — 3x Supersampled Legacy Institutional Equity Research Chart Engine
Designed after Goldman Sachs GIR / Morgan Stanley / CFA Research Challenge print exhibits.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont

FONT_DIR = Path(r"C:\Windows\Fonts")
if (FONT_DIR / "malgun.ttf").exists():
    FONT_KR_REG = str(FONT_DIR / "malgun.ttf")
    FONT_KR_BOLD = str(FONT_DIR / "malgunbd.ttf")
    FONT_EN_REG = str(FONT_DIR / "arial.ttf")
    FONT_EN_BOLD = str(FONT_DIR / "arialbd.ttf")
else:  # 리눅스·Colab: `apt-get install -y fonts-nanum` 후 사용
    _NANUM = Path("/usr/share/fonts/truetype/nanum")
    FONT_KR_REG = FONT_EN_REG = str(_NANUM / "NanumGothic.ttf")
    FONT_KR_BOLD = FONT_EN_BOLD = str(_NANUM / "NanumGothicBold.ttf")


def hex_rgba(hex_str: str, alpha: int = 255) -> tuple[int, int, int, int]:
    h = hex_str.lstrip("#")
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha)


LEGACY_PALETTE = {
    "bg": "#FFFFFF",
    "ink": "#18191B",
    "charcoal": "#2E3033",
    "sub": "#595959",
    "muted": "#7F7F7F",
    "grid": "#E4E4E4",
    "axis": "#3A3B3C",
    "rule_heavy": "#1E1E1E",
    "rule_light": "#CCCCCC",
    "zone": "#F2F2F3",
    "crimson": "#C8102E",
    "crimson_soft": "#F9E3E7",
    "orange": "#E86C1F",
    "peach": "#F4B88A",
    "peach_soft": "#FDEEE3",
    "navy": "#1F4E79",
    "steel": "#6A89A7",
    "gray_dark": "#4A4B4D",
    "gray_mid": "#8C8D90",
    "gray_light": "#C9CACD",
}


class LegacyCanvas:
    """Sharp 90-degree institutional research figure canvas (3x SSAA)."""

    def __init__(self, width: int = 1400, height: int = 840, scale: int = 3) -> None:
        self.w = width
        self.h = height
        self.s = scale
        self.W = width * scale
        self.H = height * scale
        self.p = LEGACY_PALETTE
        self.base = Image.new("RGBA", (self.W, self.H), hex_rgba(self.p["bg"]))
        self.draw = ImageDraw.Draw(self.base, "RGBA")
        self._font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}

    def S(self, val: float) -> int:
        return int(round(val * self.s))

    def _clean(self, text: str) -> str:
        return (
            text.replace("\u2212", "-")
            .replace("━", "—")
            .replace("┅", "--")
            .replace("▨", "■")
        )

    def _has_korean(self, text: str) -> bool:
        for ch in text:
            code = ord(ch)
            if (0xAC00 <= code <= 0xD7A3) or (0x3130 <= code <= 0x318F) or code > 0x2500:
                return True
        return False

    def font(self, size: float, bold: bool = False, text: str = "가") -> ImageFont.FreeTypeFont:
        # Use Arial for pure ASCII numbers/labels (exact CFA/Excel crisp tabular look) and Malgun Gothic when Korean is present
        use_kr = self._has_korean(text)
        if use_kr:
            path = FONT_KR_BOLD if bold else FONT_KR_REG
        else:
            path = FONT_EN_BOLD if bold else FONT_EN_REG
        px = max(8, int(round(size * self.s)))
        key = (path, px)
        if key not in self._font_cache:
            self._font_cache[key] = ImageFont.truetype(path, px)
        return self._font_cache[key]

    def text_size(self, text: str, size: float, bold: bool = False) -> tuple[float, float]:
        text = self._clean(text)
        f = self.font(size, bold=bold, text=text)
        bbox = self.draw.multiline_textbbox((0, 0), text, font=f, spacing=self.S(4))
        return (bbox[2] - bbox[0]) / self.s, (bbox[3] - bbox[1]) / self.s

    def text(
        self,
        x: float,
        y: float,
        text: str,
        size: float = 14,
        color: str | None = None,
        alpha: int = 255,
        bold: bool = False,
        anchor: str = "la",
        align: str = "center",
        bg_halo: str | None = None,
        pad: float = 3.0,
    ) -> None:
        text = self._clean(text)
        f = self.font(size, bold=bold, text=text)
        c = hex_rgba(color or self.p["ink"], alpha)

        if bg_halo:
            tw, th = self.text_size(text, size=size, bold=bold)
            if anchor.startswith("m"):
                bx = x - tw / 2
            elif anchor.startswith("r"):
                bx = x - tw
            else:
                bx = x
            if len(anchor) > 1 and anchor[1] == "m":
                by = y - th / 2
            elif len(anchor) > 1 and anchor[1] in ("b", "d"):
                by = y - th
            else:
                by = y
            self.rect(bx - pad, by - pad + 1, bx + tw + pad, by + th + pad + 1, fill=bg_halo, fill_alpha=235)

        if "\n" in text:
            tw, th = self.text_size(text, size=size, bold=bold)
            ox = x - tw / 2 if anchor.startswith("m") else (x - tw if anchor.startswith("r") else x)
            oy = y - th / 2 if (len(anchor) > 1 and anchor[1] == "m") else (y - th if (len(anchor) > 1 and anchor[1] in ("b", "d")) else y)
            self.draw.multiline_text((self.S(ox), self.S(oy)), text, font=f, fill=c, align=align, spacing=self.S(4))
        else:
            self.draw.text((self.S(x), self.S(y)), text, font=f, fill=c, anchor=anchor)

    def rect(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        fill: str | None = None,
        fill_alpha: int = 255,
        outline: str | None = None,
        outline_alpha: int = 255,
        width: float = 1.0,
    ) -> None:
        xa, xb = sorted((self.S(x0), self.S(x1)))
        ya, yb = sorted((self.S(y0), self.S(y1)))
        need_comp = fill_alpha < 255 or (outline is not None and outline_alpha < 255)
        if need_comp:
            layer = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
            target = ImageDraw.Draw(layer, "RGBA")
        else:
            layer = None
            target = self.draw

        fcol = hex_rgba(fill, fill_alpha) if fill else None
        ocol = hex_rgba(outline, outline_alpha) if outline else None
        w = self.S(width) if ocol else 0
        target.rectangle((xa, ya, xb, yb), fill=fcol, outline=ocol, width=w)
        if layer is not None:
            self.base = Image.alpha_composite(self.base, layer)
            self.draw = ImageDraw.Draw(self.base, "RGBA")

    def poly(
        self,
        pts: Sequence[tuple[float, float]],
        fill: str | None = None,
        fill_alpha: int = 255,
        outline: str | None = None,
        outline_alpha: int = 255,
        width: float = 1.2,
    ) -> None:
        spts = [(self.S(px), self.S(py)) for px, py in pts]
        layer = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer, "RGBA")
        fcol = hex_rgba(fill, fill_alpha) if fill else None
        ocol = hex_rgba(outline, outline_alpha) if outline else None
        ld.polygon(spts, fill=fcol, outline=ocol, width=self.S(width) if ocol else 0)
        self.base = Image.alpha_composite(self.base, layer)
        self.draw = ImageDraw.Draw(self.base, "RGBA")

    def line(
        self,
        pts: Sequence[tuple[float, float]],
        color: str,
        width: float = 2.0,
        alpha: int = 255,
        dashed: tuple[float, float] | None = None,
    ) -> None:
        if len(pts) < 2:
            return
        col = hex_rgba(color, alpha)
        w = max(1, self.S(width))
        layer = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0)) if alpha < 255 else None
        ctx = ImageDraw.Draw(layer, "RGBA") if layer is not None else self.draw

        if not dashed:
            spts = [(self.S(x), self.S(y)) for x, y in pts]
            ctx.line(spts, fill=col, width=w, joint="curve")
        else:
            dash_len, gap_len = dashed
            cycle = dash_len + gap_len
            carry = 0.0
            for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
                dist = math.hypot(x1 - x0, y1 - y0)
                if dist == 0:
                    continue
                ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
                pos = 0.0
                while pos < dist:
                    phase = (carry + pos) % cycle
                    rem = cycle - phase
                    step = min(dist - pos, rem)
                    if phase < dash_len:
                        dend = min(step, dash_len - phase)
                        ctx.line(
                            [
                                (self.S(x0 + ux * pos), self.S(y0 + uy * pos)),
                                (self.S(x0 + ux * (pos + dend)), self.S(y0 + uy * (pos + dend))),
                            ],
                            fill=col,
                            width=w,
                        )
                    pos += step if step > 1e-6 else 1e-3
                carry = (carry + dist) % cycle

        if layer is not None:
            self.base = Image.alpha_composite(self.base, layer)
            self.draw = ImageDraw.Draw(self.base, "RGBA")

    def circle(
        self,
        cx: float,
        cy: float,
        r: float,
        fill: str | None = None,
        fill_alpha: int = 255,
        outline: str | None = None,
        outline_alpha: int = 255,
        width: float = 1.8,
    ) -> None:
        sx, sy, sr = self.S(cx), self.S(cy), self.S(r)
        need_comp = fill_alpha < 255 or (outline is not None and outline_alpha < 255)
        layer = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0)) if need_comp else None
        ctx = ImageDraw.Draw(layer, "RGBA") if layer is not None else self.draw
        fcol = hex_rgba(fill, fill_alpha) if fill else None
        ocol = hex_rgba(outline, outline_alpha) if outline else None
        ctx.ellipse((sx - sr, sy - sr, sx + sr, sy + sr), fill=fcol, outline=ocol, width=self.S(width) if ocol else 0)
        if layer is not None:
            self.base = Image.alpha_composite(self.base, layer)
            self.draw = ImageDraw.Draw(self.base, "RGBA")

    def arrow_v(self, x: float, y_from: float, y_to: float, color: str, width: float = 2.0, dashed: tuple[float, float] | None = None) -> None:
        self.line([(x, y_from), (x, y_to)], color=color, width=width, dashed=dashed)
        sign = 1 if y_to > y_from else -1
        ah = 7.0
        aw = 5.0
        self.poly([(x, y_to), (x - aw, y_to - sign * ah), (x + aw, y_to - sign * ah)], fill=color)

    def legend_row(
        self,
        x: float,
        y: float,
        items: Sequence[tuple[str, str, str]],
        size: float = 13.5,
        gap: float = 26.0,
    ) -> None:
        """
        Draws classic unboxed flat institutional legend row.
        items: list of (kind, color, label) where kind in ('bar', 'line', 'dot', 'dash', 'band')
        """
        cx = x
        for kind, col, label in items:
            if kind == "bar":
                self.rect(cx, y - 6, cx + 18, y + 6, fill=col)
                cx += 25
            elif kind == "band":
                self.rect(cx, y - 6, cx + 18, y + 6, fill=col, outline=self.p["gray_mid"], width=0.8)
                cx += 25
            elif kind == "line":
                self.line([(cx, y), (cx + 24, y)], color=col, width=3.0)
                self.circle(cx + 12, y, r=4.2, fill=col)
                cx += 31
            elif kind == "dash":
                self.line([(cx, y), (cx + 24, y)], color=col, width=2.4, dashed=(6, 4))
                cx += 31
            elif kind == "dot":
                self.circle(cx + 7, y, r=5.5, fill=col)
                cx += 21
            self.text(cx, y, label, size=size, color=self.p["charcoal"], bold=False, anchor="lm")
            tw, _ = self.text_size(label, size=size, bold=False)
            cx += tw + gap

    def exhibit_frame(
        self,
        fig_num: str,
        title: str,
        subtitle: str,
        note: str,
        source: str,
    ) -> tuple[float, float, float, float]:
        """
        Authentic Goldman Sachs / Morgan Stanley / CFA RC Exhibit Frame:
        - Heavy 2.2px top rule + crimson index accent segment
        - Bold Action Title (`Figure N: ...`) + crisp subtitle/unit
        - Hairline divider below header & above source block
        """
        left, right = 48.0, float(self.w - 48)
        # Top institutional rule: 90px crimson anchor + dark charcoal across width
        self.rect(left, 28, left + 92, 31.5, fill=self.p["crimson"])
        self.rect(left + 92, 28, right, 30.5, fill=self.p["rule_heavy"])

        # Figure number + Action title
        fig_prefix = f"{fig_num}  "
        self.text(left, 44, fig_prefix, size=20.5, color=self.p["crimson"], bold=True, anchor="la")
        pw, _ = self.text_size(fig_prefix, size=20.5, bold=True)
        self.text(left + pw, 44, title, size=20.5, color=self.p["ink"], bold=True, anchor="la")

        self.text(left, 76, subtitle, size=13.5, color=self.p["sub"], bold=False, anchor="la")
        self.line([(left, 104), (right, 104)], color=self.p["rule_light"], width=1.0)

        # Bottom footnote & source rules
        foot_y = float(self.h - 62)
        self.line([(left, foot_y), (right, foot_y)], color=self.p["rule_light"], width=1.0)
        self.text(left, foot_y + 10, f"주: {note}", size=11.5, color=self.p["sub"], anchor="la")
        self.text(left, foot_y + 30, f"자료: {source}", size=11.5, color=self.p["muted"], anchor="la")

        return (96.0, 152.0, right - 24.0, foot_y - 46.0)

    def x_axis(self, x0: float, x1: float, y: float, ticks: Sequence[tuple[float, str, bool]] | None = None) -> None:
        self.line([(x0, y), (x1, y)], color=self.p["axis"], width=1.6)
        if ticks:
            for tx, lbl, is_bold in ticks:
                self.line([(tx, y), (tx, y + 5)], color=self.p["axis"], width=1.3)
                if "\n" in lbl:
                    self.text(tx, y + 10, lbl, size=13, color=self.p["ink"] if is_bold else self.p["charcoal"], bold=is_bold, anchor="ma")
                else:
                    self.text(tx, y + 11, lbl, size=13, color=self.p["ink"] if is_bold else self.p["charcoal"], bold=is_bold, anchor="ma")

    def save(self, out_path: str | Path) -> Path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        final = self.base.resize((self.w, self.h), Image.Resampling.LANCZOS).convert("RGB")
        final.save(p, format="PNG", optimize=True)
        return p
