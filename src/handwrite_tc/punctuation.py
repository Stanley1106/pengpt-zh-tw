"""Hand-drawn punctuation templates. The model writes only hanzi, so punctuation is drawn from these strokes with a
little random variation. Coordinates are in a character cell: x from the left edge, y from the top (0) to the
baseline (1), both in units of the line's character height; WIDTH is how far the pen advances.

Placement follows Taiwan's MOE standard (重訂標點符號手冊): in horizontal text 。，、；： take a full character cell
and sit in its centre, unlike mainland China's bottom-left corner."""
from __future__ import annotations

import numpy as np

ALIASES = {",": "，", ".": "。", "!": "！", "?": "？", ":": "：", ";": "；", "(": "（", ")": "）",
           "‧": "・", "…": "⋯"}


def _arc(cx, cy, rx, ry, a0, a1, n=12):
    t = np.linspace(np.radians(a0), np.radians(a1), n)
    return list(zip(cx + rx * np.cos(t), cy + ry * np.sin(t)))


def _dot(x, y):
    return [(x, y), (x + 0.02, y + 0.03)]


TEMPLATES: dict[str, tuple[float, list[list[tuple[float, float]]]]] = {
    # one full cell, centred (Taiwan); a small mark in the middle of it
    "，": (1.0, [[(0.47, 0.42), (0.51, 0.46), (0.50, 0.53), (0.44, 0.60)]]),
    "。": (1.0, [_arc(0.48, 0.50, 0.065, 0.06, -100, 250, 12)]),
    "、": (1.0, [[(0.44, 0.42), (0.49, 0.48), (0.54, 0.56)]]),
    "：": (1.0, [_dot(0.48, 0.32), _dot(0.48, 0.66)]),
    "；": (1.0, [_dot(0.48, 0.30), [(0.48, 0.58), (0.51, 0.63), (0.50, 0.69), (0.44, 0.76)]]),
    "！": (1.0, [[(0.49, 0.10), (0.48, 0.40), (0.47, 0.66)], _dot(0.47, 0.84)]),
    "？": (1.0, [[(0.32, 0.24), (0.40, 0.10), (0.54, 0.07), (0.66, 0.16), (0.64, 0.32), (0.51, 0.45), (0.49, 0.64)],
                _dot(0.48, 0.84)]),
    "「": (1.0, [[(0.80, 0.10), (0.42, 0.10), (0.42, 0.58)]]),
    "」": (1.0, [[(0.58, 0.42), (0.58, 0.90), (0.20, 0.90)]]),
    "『": (1.0, [[(0.84, 0.04), (0.38, 0.04), (0.38, 0.62)], [(0.76, 0.14), (0.48, 0.14), (0.48, 0.56)]]),
    "』": (1.0, [[(0.62, 0.38), (0.62, 0.96), (0.16, 0.96)], [(0.52, 0.44), (0.52, 0.86), (0.24, 0.86)]]),
    "（": (1.0, [_arc(0.80, 0.50, 0.26, 0.50, 235, 125)]),
    "）": (1.0, [_arc(0.20, 0.50, 0.26, 0.50, -55, 55)]),
    "・": (0.5, [_dot(0.24, 0.48)]),
    "⋯": (1.0, [_dot(0.18, 0.50), _dot(0.48, 0.50), _dot(0.78, 0.50)]),
    "—": (1.0, [[(0.05, 0.52), (0.95, 0.50)]]),
    "～": (1.0, [[(0.10, 0.55), (0.28, 0.43), (0.48, 0.53), (0.68, 0.61), (0.86, 0.47)]]),
}

# punctuation that must not start a line (it stays at the end of the previous one)
NO_LINE_START = set("，。、！？：；」』）⋯")


def canonical(c: str) -> str:
    return ALIASES.get(c, c)


def is_punctuation(c: str) -> bool:
    return canonical(c) in TEMPLATES


def draw(c: str, em: float, rng: np.random.Generator) -> tuple[list[np.ndarray], float]:
    """strokes of punctuation mark c in a frame whose baseline is y=0 (y down) and left edge x=0, plus its advance"""
    width, strokes = TEMPLATES[canonical(c)]
    a = rng.normal(0, 0.06)                                 # slight rotation, size and position wobble
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    s = em * np.exp(rng.normal(0, 0.06))
    shift = rng.normal(0, 0.02, 2)
    out = []
    for st in strokes:
        p = np.asarray(st, float) + shift
        centre = p.mean(0)
        p = (p - centre) @ rot.T + centre + rng.normal(0, 0.006, p.shape)
        out.append(np.c_[p[:, 0] * s, (p[:, 1] - 1) * s])
    return out, width * em
