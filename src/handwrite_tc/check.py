"""Spot a badly written character (a missing or stray component) by comparing it with its skeleton.

Both are scaled to a unit box; the measure is the larger of the two one-way mean nearest-point distances, so a
skeleton part far from any ink and ink far from the skeleton both count. A character is bad when it strays further
than 99% of real STUST characters do (LIMIT). Pure numpy.
"""
import numpy as np

SPACING = 0.02          # point spacing, in unit-box units
LIMIT = 0.097           # 99th percentile over 20,000 STUST characters against the MOE-first skeletons


def _unit(strokes):
    strokes = [np.asarray(s, float)[:, :2] for s in strokes if len(s)]
    p = np.concatenate(strokes)
    lo, hi = p.min(0), p.max(0)
    return [(s - (lo + hi) / 2) / max((hi - lo).max(), 1e-6) for s in strokes]


def _points(strokes, spacing):
    out = []
    for s in strokes:
        if len(s) < 2:
            out.append(s)
            continue
        L = np.r_[0, np.cumsum(np.hypot(*np.diff(s, axis=0).T))]
        t = np.linspace(0, L[-1], max(2, int(np.ceil(L[-1] / spacing)) + 1))
        out.append(np.c_[np.interp(t, L, s[:, 0]), np.interp(t, L, s[:, 1])])
    return np.concatenate(out)


def stray(ink, skeleton, spacing=SPACING):
    """how far a character (list of strokes, each (n, >=2)) is from its skeleton, in unit-box units"""
    a, b = _points(_unit(ink), spacing), _points(_unit(skeleton), spacing)
    d = np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1))
    return float(max(d.min(1).mean(), d.min(0).mean()))


def is_bad(ink, skeleton, limit=LIMIT):
    return not any(len(s) for s in ink) or stray(ink, skeleton) > limit
