"""Page -> PNG that looks written with a pen on plain or ruled paper.

PenGPT gives each stroke's path but not its timing, so pen speed is estimated the sigma-lognormal way (Plamondon's
kinematic theory, as used for rendering by Berio et al.): a stroke is cut at its curvature peaks, where a real pen
slows down, and each piece gets a bell-shaped speed that peaks early. Slow means more pressure, and a Chinese stroke
also presses down as the pen lands. Ink goes down as discs whose size and darkness follow pressure, over a paper
height field: a ballpoint lays down more ink the longer it stays and touches the paper where tooth, pressure and
dwell reach (after Stapleton's Wet Ink), and graphite catches on the peaks where pressure beats the valleys, so the
lightly pressed rim of the lead leaves a grainy edge.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from .layout import LayoutParams, Page

PENS = ("plain", "ballpoint", "pencil")
PAPERS = ("plain", "lined")
INK_RGB = {"plain": (17, 17, 17), "ballpoint": (22, 34, 95), "pencil": (62, 64, 72)}
PAPER_RGB = (250, 248, 241)
RULE_RGB = (170, 195, 225)
SUPERSAMPLE = 2
GRAIN = 1 / 420        # size of one paper-grain unit, in model units


def resample(s: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """points every `step` along the stroke, and their arc length"""
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(s, axis=0).T))]
    if d[-1] < 1e-9:
        return s[:1], np.zeros(1)
    t = np.linspace(0, d[-1], max(2, int(d[-1] / step) + 1))
    return np.c_[np.interp(t, d, s[:, 0]), np.interp(t, d, s[:, 1])], t


def speed(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    """relative pen speed in [0, 1] along an evenly resampled stroke"""
    n = len(p)
    if n < 3:
        return np.full(n, 0.3)
    step = t[1] - t[0]
    q = gaussian_filter1d(p, 0.005 / step, axis=0, mode="nearest")
    d = np.gradient(q, axis=0)
    curvature = np.abs(gaussian_filter1d(np.gradient(np.unwrap(np.arctan2(d[:, 1], d[:, 0]))), 2)) / step
    w = max(1, int(0.012 / step))
    cuts = [0]
    for i in range(1, n - 1):
        near = curvature[max(0, i - w):i + w + 1]
        if curvature[i] == near.max() and curvature[i] > 38 and i - cuts[-1] > w:
            cuts.append(i)
    cuts.append(n - 1)
    v = np.zeros(n)
    for a, b in zip(cuts[:-1], cuts[1:]):
        length = t[b] - t[a]
        u = (t[a:b + 1] - t[a]) / max(length, 1e-9)
        bell = u ** 0.6 * (1 - u)                                  # skewed like a lognormal: peaks early
        bell /= bell.max() + 1e-9
        top = np.clip(length / 0.12, 0.35, 1.0)                    # longer movements reach higher speed
        v[a:b + 1] = np.maximum(v[a:b + 1], top * bell)
    return np.clip(v, 0.05, 1)


def pressure(p: np.ndarray, t: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """pressure in [0, 1] and speed along a stroke"""
    v = speed(p, t)
    pr = rng.uniform(0.85, 1.0) * (1 - 0.55 * v) + 0.25 * np.exp(-t / 0.012)   # slow is heavy; press on landing
    return np.clip(pr, 0, 1), v


def stamp(layer: np.ndarray, x: float, y: float, r: float, a: float, soft: bool = False) -> None:
    """max-composite a disc of radius r (px) and opacity a into layer"""
    x0, y0 = max(int(x - r - 2), 0), max(int(y - r - 2), 0)
    x1, y1 = min(int(x + r + 3), layer.shape[1]), min(int(y + r + 3), layer.shape[0])
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.hypot(xx - x, yy - y)
    m = np.exp(-0.5 * (d / max(r * 0.6, 0.5)) ** 2) if soft else np.clip(r + 0.7 - d, 0, 1)
    np.maximum(layer[y0:y1, x0:x1], a * m, out=layer[y0:y1, x0:x1])


def paper_height(h: int, w: int, g: float, rng: np.random.Generator) -> np.ndarray:
    """paper tooth as a height field in [0, 1]: fine grain, bumps, and fibres along x; g = pixels per grain unit"""
    def noise(sigma):
        n = gaussian_filter(rng.normal(0, 1, (h, w)), sigma)
        return n / (n.std() + 1e-9)
    z = noise(0.8 * g) + 0.7 * noise(2.2 * g) + 0.5 * noise((0.8 * g, 5.0 * g))
    z = (z - z.min()) / (np.ptp(z) + 1e-9)
    return np.clip((z - 0.5) * 1.6 + 0.5, 0, 1)


def to_png(page: Page, pen: str = "ballpoint", paper: str = "plain", px_per_unit: float = 300, margin: float = 0.2,
           line_height: float = LayoutParams.line_height, seed: int = 0) -> bytes:
    """`line_height` places the rules of lined paper on the baselines; give the one the page was laid out with"""
    if pen not in PENS:
        raise ValueError(f"pen must be one of {PENS}")
    if paper not in PAPERS:
        raise ValueError(f"paper must be one of {PAPERS}")
    rng = np.random.default_rng(seed)
    S = px_per_unit * SUPERSAMPLE                                  # drawing pixels per model unit
    g = S * GRAIN                                                  # drawing pixels per grain unit
    x0, y0, x1, y1 = page.bounds()
    lo = np.array([x0 - margin, y0 - margin])
    W, H = int((x1 - x0 + 2 * margin) * S), int((y1 - y0 + 2 * margin) * S)
    tooth = paper_height(H, W, g, rng) if pen != "plain" else None
    ink = np.zeros((H, W))
    if pen == "pencil":                                            # graphite feels grain finer than the paper's bumps
        fine = gaussian_filter(rng.normal(0, 1, (H, W)), 0.3 * g)
        grit = 0.6 * tooth + 0.4 * np.clip(fine / (fine.std() + 1e-9) * 0.2 + 0.5, 0, 1)
    lead = 1.75                                                    # pencil tip radius, grain units; dulls as it writes
    for s in page.strokes:
        p, t = resample(np.asarray(s, float)[:, :2] - lo, 1 / S)
        pr, v = pressure(p, t, rng)
        q = p * S
        pad = int(8 * g) + 3
        bx0, by0 = np.maximum(np.floor(q.min(0)).astype(int) - pad, 0)
        bx1, by1 = min(int(q[:, 0].max()) + pad, W), min(int(q[:, 1].max()) + pad, H)
        q = q - [bx0, by0]
        win = (slice(by0, by1), slice(bx0, bx1))
        layer = np.zeros((by1 - by0, bx1 - bx0))
        n = len(q)
        if pen == "ballpoint":
            dwell = 0.13 / (v + 0.08)                                  # time the ball spends here: 1 at the slowest
            bearing = 2 * pr - 1                                       # easing off starves more than pressing floods
            amount = (1 - np.exp(-3 * (dwell + 0.35))) * np.maximum(0.15, 1 + 0.3 * np.minimum(bearing, 0.5 * bearing))
            press, stay = np.zeros_like(layer), np.zeros_like(layer)
            for i in range(n):
                stamp(layer, *q[i], 1.9 * g * (0.8 + 0.4 * pr[i]), 0.95 * min(amount[i], 1))
                stamp(press, *q[i], 2.2 * g, pr[i])
                stamp(stay, *q[i], 2.2 * g, dwell[i])
            stamp(layer, *q[0], 2.6 * g, 1.0)                     # ink blob where the ball lands
            reach = np.clip((tooth[win] + 0.5 * press + 0.25 * stay - 0.42) / 0.36, 0, 1)
            layer *= 1 - 0.25 * (1 - reach * reach * (3 - 2 * reach))   # fast and light: the ball misses some valleys
        elif pen == "pencil":
            press = np.zeros_like(layer)
            for i in range(n):
                stamp(layer, *q[i], 1.3 * lead * g, 1.0)
                stamp(press, *q[i], 1.5 * lead * g, pr[i], soft=True)  # a cone of lead: the rim presses lightly
            lead = min(lead + 0.003, 2.3)
            layer *= np.clip((grit[win] + 0.6 * press - 0.45) / 0.3, 0, 1) * (0.35 + 0.65 * press)   # peaks catch first
            layer = 0.85 * (1 - np.exp(-2.0 * layer))                   # graphite saturates short of black
        else:
            for i in range(n):
                stamp(layer, *q[i], 2.0 * g, 1.0)
        ink[win] = 1 - (1 - ink[win]) * (1 - layer)               # overlapping strokes get darker
    if pen == "pencil":
        ink = gaussian_filter(ink, 0.25 * g)
    elif pen == "ballpoint":
        ink = np.clip(ink * (1 + 0.06 * gaussian_filter(rng.normal(0, 1, ink.shape), 0.7 * g)), 0, 1)

    bg = np.ones((H, W, 3)) * np.array(PAPER_RGB) / 255
    bg *= 1 - 0.02 * np.clip(gaussian_filter(rng.normal(0, 1, (H, W)), 1.5 * g), -2, 2)[..., None]
    if paper == "lined":
        thick = max(2, round(2 * g))
        for k in range(int(np.ceil(lo[1] / line_height)), int((lo[1] + H / S) / line_height) + 1):
            y = int((k * line_height + 0.02 - lo[1]) * S)      # baselines sit at multiples of line_height
            if 0 <= y < H - thick:
                bg[y:y + thick] = 0.55 * bg[y:y + thick] + 0.45 * np.array(RULE_RGB) / 255
    a = ink[..., None]
    img = bg * (1 - a) + np.array(INK_RGB[pen]) / 255 * a
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    buf = io.BytesIO()
    im.resize((W // SUPERSAMPLE, H // SUPERSAMPLE), Image.LANCZOS).save(buf, format="PNG", optimize=True)
    return buf.getvalue()
