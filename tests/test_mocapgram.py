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


def test_marker_heights_are_body_relative_and_keep_gaps():
    from musicalgestures._mocapgram import marker_heights
    n = 100
    t = np.arange(n) / 10.0
    xy = np.zeros((n, 4, 2)); sc = np.ones((n, 4))
    xy[:, 0, 1] = 400      # hip
    xy[:, 1, 1] = 200      # shoulder: one torso above the hip (image y points down)
    xy[:, 2, 1] = 100 + 50 * np.sin(t)    # a hand moving up and down above the shoulder
    xy[:, 3, 1] = 600      # a foot, hidden half the time
    sc[::2, 3] = 0.0
    h = marker_heights(xy, sc, t, {"hip": [0], "shoulder": [1], "hand": [2], "foot": [3]},
                       ref=[0], torso=([1], [0]))
    assert np.allclose(h["heights"]["shoulder"], 1.0)
    assert np.allclose(h["heights"]["foot"][1::2], -1.0) and np.isnan(h["heights"]["foot"][0])
    assert h["missing_pct"]["foot"] == 50.0
    assert h["heights"]["hand"].max() > 1.6


def test_marker_velocity_reads_a_known_motion_and_keeps_gaps():
    from musicalgestures._mocapgram import marker_velocity
    fs, n = 15.0, 600
    t = np.arange(n) / fs
    xy = np.zeros((n, 3, 2)); sc = np.ones((n, 3))
    xy[:, 0, 1], xy[:, 1, 1] = 400, 200                      # hip and shoulder: torso 200 px
    xy[:, 2, 0] = 100 * np.sin(2 * np.pi * 1.0 * t)          # a hand at 1 Hz, 0.5 torso amplitude
    sc[300:330, 2] = 0                                       # 2 s hidden
    v = marker_velocity(xy, sc, t, {"hand": [2]}, torso=([1], [0]))
    s = v["speed"]["hand"]
    assert np.isnan(s[300:330]).all()
    peak = np.nanpercentile(s[50:250], 99)                  # 2 pi f A = 3.14 torso lengths per second
    assert abs(peak - np.pi) < 0.4
    assert np.nanmax(v["vx"]["hand"]) > 2.5 and np.nanmin(v["vx"]["hand"]) < -2.5


def test_marker_velocity_refuses_a_band_above_nyquist():
    from musicalgestures._mocapgram import marker_velocity
    with pytest.raises(ValueError):
        marker_velocity(np.zeros((50, 1, 2)), np.ones((50, 1)), np.arange(50) / 8.0, {"a": [0]}, hi=5.0)


def test_the_classic_columns_span_the_whole_recording():
    pytest.importorskip("micromotion")
    W, t = _world(n=600, fs=15.0)
    g = pose_mocapgram(W, t, points=[1], variant="rgb", bin_s=0.25, scale=0.2)
    col = g["times"][1] - g["times"][0]
    assert abs(g["times"][-1] + col / 2 - (t[-1] + 1 / 15.0)) < col


def test_points_placed_outside_the_frame_are_gaps():
    from musicalgestures._mocapgram import marker_heights
    n = 50
    t = np.arange(n) / 10.0
    xy = np.zeros((n, 3, 2)); sc = np.ones((n, 3))
    xy[:, 0, 1], xy[:, 1, 1] = 300, 100
    xy[:, 2, 1] = 900            # a foot "seen" below a 720 px frame
    h = marker_heights(xy, sc, t, {"hip": [0], "shoulder": [1], "foot": [2]}, ref=[0], torso=([1], [0]),
                       frame=(1280, 720))
    assert h["missing_pct"]["foot"] == 100.0
