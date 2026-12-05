"""The tip of a thin moving rod (a trombone slide, a bow, a drumstick), found in the pixels.

A pose model gives the hand, and the hand is not the instrument: on the trombone recordings
that motivated this, the hand keypoint jittered by about as much as the distance between two
slide positions. The rod itself is a long thin line, so its tip can be found to a few pixels
when the static scene is removed first. These tests draw rods on synthetic frames, where the
true tip is known, and check that it is found, that a broad moving blob (the player's body) is
not mistaken for it, and that a frame without a rod returns nothing rather than a boundary.
"""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from musicalgestures._rodtrack import (
    chain_end,
    find_rod,
    rod_mask,
    rod_profile,
    track_rod_tip,
)


def _scene(h=240, w=320, seed=0):
    rng = np.random.default_rng(seed)
    bg = rng.integers(60, 120, size=(h, w, 3), dtype=np.uint8)
    return cv2.GaussianBlur(bg, (5, 5), 0)


def _draw_rod(frame, anchor, angle, length, thickness=4, colour=(40, 200, 230)):
    a = np.asarray(anchor, float)
    tip = a + length * np.array([np.cos(angle), np.sin(angle)])
    out = frame.copy()
    cv2.line(out, tuple(int(round(v)) for v in a), tuple(int(round(v)) for v in tip),
             colour, thickness)
    return out, tip


def test_chain_end_bridges_a_short_gap_and_stops_at_a_long_one():
    on = np.zeros(200, bool)
    on[10:60] = True          # first stretch
    on[70:120] = True         # after a 10-sample gap: same rod (a hand across it)
    on[170:190] = True        # after a 50-sample gap: something else
    end, cov, start = chain_end(on, gap=20, win=5, min_density=0.6, start_max=50)
    assert start == pytest.approx(10, abs=3)
    assert end == pytest.approx(119, abs=1)
    assert cov == pytest.approx(100, abs=6)


def test_chain_end_finds_nothing_when_nothing_starts_near_the_anchor():
    """A search that finds nothing returns nothing, not its boundary."""
    on = np.zeros(200, bool)
    on[150:190] = True
    end, cov, start = chain_end(on, gap=20, win=5, min_density=0.6, start_max=50)
    assert end == -1 and cov == 0


def test_rod_profile_reads_along_the_ray():
    m = np.zeros((100, 100), bool)
    m[50, 20:80] = True
    p = rod_profile(m, np.array([10.0, 50.0]), 0.0, np.arange(0, 90), band=1)
    assert p[15:65].all() and not p[75:].any()


def test_the_tip_of_a_drawn_rod_is_found_within_a_few_pixels():
    bg = _scene()
    anchor, angle = (280.0, 40.0), np.deg2rad(150)
    frame, tip = _draw_rod(bg, anchor, angle, 200)
    mask = rod_mask(frame, bg, threshold=25, thick=11)
    r = find_rod(mask, np.array(anchor), angle + np.deg2rad(12), search_deg=30,
                 r_min=5, r_max=300, gap=20, win=7, start_max=60, min_coverage=40)
    assert np.hypot(*(r["tip"] - tip)) < 4.0   # the round cap of the drawn line
    assert abs(np.rad2deg(r["angle"] - angle)) < 1.0


def test_a_broad_moving_blob_is_not_taken_for_the_rod():
    """The player's body moves too, but it is broad; the rod is thin."""
    bg = _scene()
    anchor, angle = (280.0, 40.0), np.deg2rad(150)
    frame, tip = _draw_rod(bg, anchor, angle, 160)
    cv2.rectangle(frame, (220, 110), (310, 235), (200, 90, 60), -1)  # a body below the rod
    mask = rod_mask(frame, bg, threshold=25, thick=11)
    r = find_rod(mask, np.array(anchor), np.deg2rad(110), search_deg=45,
                 r_min=5, r_max=300, gap=20, win=7, start_max=60, min_coverage=40)
    assert np.hypot(*(r["tip"] - tip)) < 4.0   # the round cap of the drawn line


def test_no_rod_gives_nan_not_a_boundary():
    bg = _scene()
    mask = rod_mask(bg, bg, threshold=25, thick=11)
    r = find_rod(mask, np.array([280.0, 40.0]), np.deg2rad(150), search_deg=30,
                 r_min=5, r_max=300, gap=20, win=7, start_max=60, min_coverage=40)
    assert np.isnan(r["length"]) and np.isnan(r["tip"]).all()


def test_track_rod_tip_follows_a_rod_moving_out_in_a_video(tmp_path):
    """End to end: a rod extends by 2 px per frame; the tracker reads the extension."""
    h, w, n, fps = 240, 320, 40, 20.0
    bg = _scene(h, w, seed=1)
    anchor, angle = np.array([290.0, 30.0]), np.deg2rad(145)
    path = str(tmp_path / "rod.avi")
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    true = []
    for i in range(n):
        frame, tip = _draw_rod(bg, anchor, angle, 120 + 2 * i)
        true.append(120 + 2 * i)
        vw.write(frame)
    vw.release()
    times = np.arange(n) / fps
    anchors = np.repeat(anchor[None, :], n, axis=0)
    hints = anchors + 50 * np.array([np.cos(angle + 0.2), np.sin(angle + 0.2)])
    res = track_rod_tip(path, anchors, times, anchor_size=(w, h), hint=hints, width=w,
                        background=bg, threshold=25, thick=11, gap=20, win=7,
                        start_max=60, min_coverage=40, search_deg=30, progress=False)
    ok = np.isfinite(res["length"])
    assert ok.mean() > 0.9
    err = res["length"][ok] - np.asarray(true)[: len(res["length"])][ok]
    # the drawn line's round cap reaches half its thickness past the endpoint, and the
    # tracker reports the visible end: a constant offset of a few pixels, not an error
    assert np.median(np.abs(err)) < 4.0
    assert np.std(err) < 1.0
    # the extension is read, not just the presence: length grows with the frame index
    assert np.corrcoef(np.arange(len(res["length"]))[ok], res["length"][ok])[0, 1] > 0.99


def test_track_rod_tip_requires_the_coordinate_frame_of_the_anchor():
    """Pose coordinates come at some analysis size; guessing it would scale silently."""
    with pytest.raises(TypeError):
        track_rod_tip("x.mp4", np.zeros((2, 2)), np.zeros(2))  # anchor_size missing
