import io

import numpy as np
import pytest
from PIL import Image

from handwrite_tc import ink
from handwrite_tc.layout import Page


def page():
    return Page(strokes=[np.array([[0, 0], [0.2, 0]], float),
                         np.array([[0.1, -0.1], [0.1, 0.05], [0.2, 0.05]], float)], lines=1)


def gray(png):
    return np.asarray(Image.open(io.BytesIO(png)).convert("L"), float)


def test_pen_slows_at_corners_and_ends():
    p, t = ink.resample(np.array([[0, 0], [0.2, 0], [0.2, 0.2]], float), 1 / 600)
    v = ink.speed(p, t)
    corner = len(p) // 2
    assert v[corner] < 0.3 and v[0] < 0.3 and v[-1] < 0.3
    assert v[corner // 2] > 0.6


@pytest.mark.parametrize("pen", ink.PENS)
def test_every_pen_draws(pen):
    img = gray(ink.to_png(page(), pen=pen, px_per_unit=200))
    assert abs(img.shape[0] - 110) <= 1 and abs(img.shape[1] - 120) <= 1   # (0.15 + 2 * 0.2) x (0.2 + 2 * 0.2) units
    assert img.min() < 160                      # some ink
    assert np.median(img) > 230                 # mostly paper


def test_pencil_is_lighter_than_ballpoint():
    ball = gray(ink.to_png(page(), pen="ballpoint", px_per_unit=200))
    pencil = gray(ink.to_png(page(), pen="pencil", px_per_unit=200))
    assert np.percentile(pencil, 1) > np.percentile(ball, 1)


def test_lined_paper_rules_the_baseline():
    plain = gray(ink.to_png(page(), pen="plain", px_per_unit=200))
    lined = gray(ink.to_png(page(), pen="plain", paper="lined", px_per_unit=200))
    rows = np.where((plain - lined).mean(1) > 10)[0]
    baseline = int((0 + 0.02 - (-0.1 - 0.2)) * 200)          # y = 0, 0.2 units of margin above the top at -0.1
    assert len(rows) and np.abs(rows - baseline).min() <= 2


def test_unknown_pen_or_paper():
    with pytest.raises(ValueError):
        ink.to_png(page(), pen="brush")
    with pytest.raises(ValueError):
        ink.to_png(page(), paper="grid")
