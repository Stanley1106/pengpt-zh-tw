"""Page -> SVG / PNG. SVG is built by hand (no dependency); PNG goes through matplotlib."""
from __future__ import annotations

import io

import numpy as np

from .layout import Page


def to_svg(page: Page, px_per_unit: float = 300, stroke_width: float = 2.2, margin: float = 0.1,
           color: str = "#111") -> str:
    x0, y0, x1, y1 = page.bounds()
    x0, y0, x1, y1 = x0 - margin, y0 - margin, x1 + margin, y1 + margin
    w, h = (x1 - x0) * px_per_unit, (y1 - y0) * px_per_unit
    paths = []
    for s in page.strokes:
        q = (np.asarray(s) - [x0, y0]) * px_per_unit
        if len(q) == 1:
            q = np.vstack([q, q + 0.01])
        paths.append("M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in q))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.0f}" height="{h:.0f}" viewBox="0 0 {w:.0f} {h:.0f}">'
            f'<rect width="100%" height="100%" fill="white"/>'
            f'<path d="{" ".join(paths)}" fill="none" stroke="{color}" stroke-width="{stroke_width}" '
            f'stroke-linecap="round" stroke-linejoin="round"/></svg>')


def to_png(page: Page, dpi: int = 150, linewidth: float = 1.1, margin: float = 0.1) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x0, y0, x1, y1 = page.bounds()
    w, h = x1 - x0 + 2 * margin, y1 - y0 + 2 * margin
    fig = plt.figure(figsize=(w * 3.2, h * 3.2), dpi=dpi)
    ax = fig.add_axes((0, 0, 1, 1))
    for s in page.strokes:
        s = np.asarray(s)
        ax.plot(s[:, 0], -s[:, 1], color="k", lw=linewidth, solid_capstyle="round")
    ax.set_xlim(x0 - margin, x1 + margin); ax.set_ylim(-(y1 + margin), -(y0 - margin))
    ax.set_aspect("equal"); ax.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    return buf.getvalue()
