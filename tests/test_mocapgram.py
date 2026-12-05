"""Mocapgrams from pose keypoints: position as colour, one row per keypoint."""
import numpy as np
import pytest

from musicalgestures._mocapgram import hue_key, pose_mocapgram


def _world(n=400, fs=20.0):
    t = np.arange(n) / fs
    W = np.zeros((n, 3, 3))
    W[:, 1, 0] = 0.2 * np.sin(2 * np.pi * t / 5)      # keypoint 1 sways along x
    W[:, 2, 1] = -0.3                                  # keypoint 2 sits above the centre (y down)
    W[:, 2, 2] = np.linspace(0, 0.5, n)                # and moves away from the camera
    W += 1e-4 * np.random.default_rng(0).normal(size=W.shape)
    return W, t


def test_the_classic_variant_puts_x_in_red():
    pytest.importorskip("micromotion")
    W, t = _world()
    g = pose_mocapgram(W, t, points=[1], variant="rgb", bin_s=0.5, scale=0.2)
    red, green = g["image"][0, :, 0], g["image"][0, :, 1]
    assert np.nanstd(red) > 0.2 and np.nanstd(green) < 0.05


def test_the_depth_variant_darkens_with_distance_and_colours_by_direction():
    W, t = _world()
    g = pose_mocapgram(W, t, variant="depth", bin_s=0.5, centre_points=[0])
    row = g["image"][2]
    import matplotlib.colors as mc
    hsv = mc.rgb_to_hsv(np.clip(row, 0, 1))
    assert hsv[0, 2] > hsv[-1, 2] + 0.3            # further from the camera: darker
    assert abs(np.median(hsv[:, 0]) - 0.25) < 0.05  # above the centre: the hue of 90 degrees


def test_an_unknown_variant_is_an_error():
    W, t = _world()
    with pytest.raises(ValueError):
        pose_mocapgram(W, t, variant="speed")


def test_the_colour_key_is_white_at_the_centre():
    k = hue_key(33)
    assert np.allclose(k[16, 16], 1.0, atol=0.05)
