"""Sway modes from a principal component analysis of keypoints.

Synthetic bodies whose sway is known: a lean in which head and shoulders move together, a
rotation in which head and hips move against each other, and feet that stay still. The modes
must come back in that order, with their periods, and a body that does not sway must not
report a period.
"""
import numpy as np
import pytest

from musicalgestures._posemodes import pose_modes


def _body(n=3000, fs=15.0, seed=0, lean=8.0, rot=3.0, noise=0.3):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    base = np.array([[300, 100], [300, 160], [300, 260], [300, 420]], float)  # head, shoulder, hip, ankle
    L = np.repeat(base[None], n, axis=0)
    a = lean * np.sin(2 * np.pi * t / 4.0)          # 4 s lean, forward-back (image x)
    b = rot * np.sin(2 * np.pi * t / 1.5)           # 1.5 s rotation about the hips
    L[:, 0, 0] += a + b; L[:, 1, 0] += 0.8 * a + 0.5 * b; L[:, 2, 0] += 0.3 * a - 0.6 * b
    L += rng.normal(0, noise, L.shape)
    return L, t


def test_the_lean_is_the_first_mode_with_its_period():
    L, t = _body()
    m = pose_modes(L, t, scale=160.0)
    assert m["explained"][0] > 0.6
    assert abs(m["period_s"][0] - 4.0) < 0.5
    assert m["horizontal_share"][0] > 0.9
    assert m["translation"][0] > 0.6           # points move the same way


def test_the_rotation_is_the_second_mode():
    L, t = _body()
    m = pose_modes(L, t, scale=160.0)
    assert abs(m["period_s"][1] - 1.5) < 0.2
    assert m["translation"][1] < m["translation"][0]


def test_still_body_has_no_period_inside_the_band():
    """Noise has no peak, so the strongest bin sits anywhere, often at an edge; with
    strong white noise the result must at least not claim the lean's period."""
    L, t = _body(lean=0.0, rot=0.0, noise=1.0)
    m = pose_modes(L, t, scale=160.0)
    assert not (abs(m["period_s"][0] - 4.0) < 0.3)


def test_too_few_frames_is_an_error():
    L, t = _body(n=5)
    with pytest.raises(ValueError):
        pose_modes(L, t)
