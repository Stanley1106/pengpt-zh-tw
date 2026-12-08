import numpy as np
import pytest

from handwrite_tc import punctuation
from handwrite_tc.layout import Item, LayoutParams, SizeTable, ink_size, layout, target_size
from handwrite_tc.render import to_svg

SIZES = SizeTable(chars={"口": 0.13, "鬱": 0.31, "門": 0.22}, median=0.22)


def box(size, x=0.0):
    """a square character outline of the given size"""
    s = size
    return [np.array([[x, 0], [x + s, 0], [x + s, s], [x, s], [x, 0]], float)]


def sizes_of(page, n_strokes_each=1):
    return [ink_size([s]) for s in page.strokes[::n_strokes_each]]


def test_pull_moves_model_size_towards_natural_size():
    p = LayoutParams(size_jitter=0)
    rng = np.random.default_rng(0)
    big = target_size(0.44, 0.22, p, rng)          # model wrote it twice its natural size
    assert 0.22 < big <= 0.22 * p.clamp[1] + 1e-9
    assert target_size(0.22, 0.22, p, rng) == pytest.approx(0.22)


def test_clamp_bounds_outliers():
    p = LayoutParams(size_jitter=0, pull=0.0)       # keep the model's size entirely, so only the clamp acts
    rng = np.random.default_rng(0)
    assert target_size(1.0, 0.22, p, rng) == pytest.approx(0.22 * p.clamp[1])
    assert target_size(0.01, 0.22, p, rng) == pytest.approx(0.22 * p.clamp[0])


def test_natural_size_differences_survive_layout():
    # the model wrote both at the same size; with full pull they come out in their natural ratio
    page = layout([Item("口", box(0.3)), Item("鬱", box(0.3))], SIZES, LayoutParams(pull=1, size_jitter=0))
    small, large = sizes_of(page)
    assert large / small == pytest.approx(0.31 / 0.13, rel=1e-6)
    # with the default partial pull, the small character still comes out clearly smaller
    small, large = sizes_of(layout([Item("口", box(0.3)), Item("鬱", box(0.3))], SIZES, LayoutParams(size_jitter=0)))
    assert large / small > 1.5


def test_wraps_at_line_width():
    p = LayoutParams(line_width=1.0, size_jitter=0, baseline_jitter=0)
    page = layout([Item("門", box(0.22)) for _ in range(10)], SIZES, p)
    assert page.lines > 1
    assert max(s[:, 0].max() for s in page.strokes) <= p.line_width + 0.3


def test_line_break_and_skipped_characters():
    page = layout([Item("門", box(0.22)), Item("\n"), Item("A"), Item("門", box(0.22))], SIZES)
    assert page.lines == 2 and page.skipped == "A"


def test_closing_punctuation_never_starts_a_line():
    p = LayoutParams(line_width=0.5, size_jitter=0, baseline_jitter=0)
    page = layout([Item("門", box(0.22)), Item("門", box(0.22)), Item("。")], SIZES, p)
    assert page.lines == 1                       # 。 stays at the end of the first line, even if it overflows


def test_punctuation_aliases_and_determinism():
    assert punctuation.is_punctuation(",") and punctuation.canonical(",") == "，"
    a, _ = punctuation.draw("？", 0.22, np.random.default_rng(1))
    b, _ = punctuation.draw("？", 0.22, np.random.default_rng(1))
    assert all(np.allclose(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize("mark", "。，、：；")
def test_punctuation_sits_in_the_middle_of_a_full_cell(mark):
    # Taiwan's MOE standard: these marks take one character cell and sit in its centre
    em = 0.22
    strokes, advance = punctuation.draw(mark, em, np.random.default_rng(0))
    p = np.concatenate(strokes)
    assert advance == pytest.approx(em)
    assert p[:, 0].mean() == pytest.approx(em / 2, abs=0.15 * em)       # horizontally centred
    assert p[:, 1].mean() == pytest.approx(-em / 2, abs=0.15 * em)      # vertically centred (baseline at 0)
    assert np.ptp(p, axis=0).max() < 0.5 * em                          # a small mark (； is the tallest)


def test_same_seed_same_page():
    items = [Item("門", box(0.3)), Item("，"), Item("口", box(0.1))]
    a, b = layout(items, SIZES, LayoutParams(seed=3)), layout(items, SIZES, LayoutParams(seed=3))
    assert all(np.allclose(x, y) for x, y in zip(a.strokes, b.strokes))


def test_svg_has_one_path_per_stroke():
    page = layout([Item("門", box(0.22)), Item("。")], SIZES)
    svg = to_svg(page)
    assert svg.startswith("<svg") and svg.count("M") == len(page.strokes)


def word(width):
    """a Latin word's ink: capitals 1 high standing on y=0"""
    return [np.array([[0, 0], [0, -1], [width, -1], [width, 0]], float)]


def latin(text, width=1.0):
    return Item(text, word(width), latin=True)


STILL = LayoutParams(size_jitter=0, baseline_jitter=0, pull=1)


def extents(page):
    return [(s[:, 0].min(), s[:, 0].max(), s[:, 1].min(), s[:, 1].max()) for s in page.strokes]


def test_latin_capitals_are_centred_on_the_line():
    p = STILL
    (x0, x1, y0, y1), = extents(layout([latin("AI")], SIZES, p))
    assert y1 - y0 == pytest.approx(p.latin_cap * p.em)
    assert (y0 + y1) / 2 == pytest.approx(-p.em / 2)


def test_gaps_around_latin_words():
    p = STILL
    hanzi, ai, agent, hanzi2 = extents(layout([Item("門", box(0.22)), latin("AI"), Item(" "), latin("agent", 2),
                                               Item(" "), Item("口", box(0.13))], SIZES, p))
    assert ai[0] - hanzi[1] == pytest.approx(p.latin_gap)         # a space beside a Latin word adds nothing
    assert agent[0] - ai[1] == pytest.approx(p.latin_space * p.em)
    assert hanzi2[0] - agent[1] == pytest.approx(p.latin_gap)


def test_latin_without_ink_is_skipped():
    page = layout([Item("AI", None, latin=True), Item("門", box(0.22))], SIZES)
    assert page.skipped == "AI" and len(page.strokes) == 1
