import numpy as np

from handwrite_tc.check import is_bad, stray

# a skeleton like 二 over 口: two strokes on top, a box below
SKELETON = [np.array([[0.2, 0.0], [0.8, 0.0]]), np.array([[0.0, 0.3], [1.0, 0.3]]),
            np.array([[0.2, 0.5], [0.2, 1.0], [0.8, 1.0], [0.8, 0.5], [0.2, 0.5]])]


def test_same_shape_at_any_size_and_place_is_fine():
    ink = [s * 0.3 + [5.0, -2.0] for s in SKELETON]
    assert stray(ink, SKELETON) < 0.01           # only resampling differs
    assert not is_bad(ink, SKELETON)


def test_small_wobble_is_fine():
    rng = np.random.default_rng(0)
    ink = [s + rng.normal(0, 0.01, s.shape) for s in SKELETON]
    assert not is_bad(ink, SKELETON)


def test_missing_component_is_bad():
    assert is_bad(SKELETON[:2], SKELETON)


def test_stray_component_is_bad():
    assert is_bad(SKELETON + [np.array([[1.5, 0.0], [1.5, 1.0]])], SKELETON)


def test_empty_is_bad():
    assert is_bad([], SKELETON)
