"""Keypoint trajectories: where chosen points went, coloured by when.

The existing trajectory render draws every marker over the whole video in one colour per
marker, so a path that goes out and comes back reads as one line. This view colours each
path by time, over a still of the scene, and puts each point's horizontal and vertical
position over time beside it, so the order of the motion can be read as well as its extent.
"""
import numpy as np
import pytest

from musicalgestures._trajectories import keypoint_trajectories, resolve_markers


def _landmarks(n=200, k=5, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 25.0
    L = np.zeros((n, k, 3))
    for j in range(k):
        L[:, j, 0] = 100 + 20 * j + 30 * np.sin(2 * np.pi * 0.5 * t + j)
        L[:, j, 1] = 80 + 10 * j + 15 * np.cos(2 * np.pi * 0.5 * t)
        L[:, j, 2] = 0.9
    L[50:60, 2, :2] = np.nan          # a gap in one keypoint
    return L, t


def test_markers_resolve_names_indices_groups_and_extra_tracks():
    L, t = _landmarks()
    names = ["nose", "lwr", "rwr", "lsh", "rsh"]
    extra = np.column_stack([np.linspace(0, 10, len(t)), np.zeros(len(t))])
    tracks = resolve_markers(L, names, ["nose", 2, {"shoulders": ["lsh", "rsh"]},
                                        {"slide tip": extra}])
    assert list(tracks) == ["nose", "rwr", "shoulders", "slide tip"]
    assert np.allclose(tracks["shoulders"][:, 0], (L[:, 3, 0] + L[:, 4, 0]) / 2)
    assert np.allclose(tracks["slide tip"], extra)


def test_names_match_across_backend_spellings():
    L, t = _landmarks()
    tracks = resolve_markers(L, ["Nose", "Left Wrist", "Right Wrist", "a", "b"], ["right_wrist"])
    assert list(tracks) == ["Right Wrist"]


def test_an_unknown_marker_name_is_an_error_not_a_silent_skip():
    L, t = _landmarks()
    with pytest.raises(KeyError):
        resolve_markers(L, ["a", "b", "c", "d", "e"], ["elbow"])


def test_the_figure_is_written_and_carries_the_tracks(tmp_path):
    L, t = _landmarks()
    out = tmp_path / "traj.png"
    fig = keypoint_trajectories(L, t, names=["nose", "lwr", "rwr", "lsh", "rsh"],
                                markers=["nose", "rwr"], size=(320, 240), target_name=str(out))
    assert out.exists() and out.stat().st_size > 1000
    assert set(fig.data["tracks"]) == {"nose", "rwr"}
    assert fig.figure_type == "video.keypoint_trajectories"


def test_a_time_window_keeps_only_its_frames(tmp_path):
    L, t = _landmarks()
    fig = keypoint_trajectories(L, t, markers=[0], size=(320, 240), start=2.0, end=4.0,
                                target_name=str(tmp_path / "w.png"))
    tt = fig.data["time"]
    assert tt.min() >= 2.0 and tt.max() <= 4.0


def test_a_background_image_is_drawn_under_the_paths(tmp_path):
    L, t = _landmarks()
    bg = np.full((240, 320, 3), 200, np.uint8)
    fig = keypoint_trajectories(L, t, markers=[0, 1], background=bg,
                                target_name=str(tmp_path / "b.png"))
    assert fig.data["size"] == (320, 240)


def test_without_a_background_the_frame_size_is_required(tmp_path):
    """Guessing the frame from the data would crop it to the motion and hide the scale."""
    L, t = _landmarks()
    with pytest.raises(ValueError):
        keypoint_trajectories(L, t, markers=[0], target_name=str(tmp_path / "x.png"))
