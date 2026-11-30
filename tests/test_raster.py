"""The activity raster: who or what was active, and when (temporal)."""
import subprocess

import matplotlib.pyplot as plt
import numpy as np
import pytest

from musicalgestures._raster import activity_raster, mask_activity, region_activity

from test_posetimeline import _figure


def _shown(figure):
    return figure.axes[0].images[0].get_array()


def test_one_row_per_column_of_values_labelled():
    values = np.random.default_rng(0).random((200, 3))
    fig = activity_raster(values, times=np.arange(200) / 10, labels=["a", "b", "c"])
    assert _shown(fig).shape == (3, 200)
    assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == ["a", "b", "c"]
    assert fig.axes[0].get_xlabel() == "time (s)"
    plt.close(fig)
    with pytest.raises(ValueError, match="labels"):
        activity_raster(values, labels=["a"])


def test_row_scaling_shows_a_quiet_row_and_shared_scaling_compares_them():
    t = np.linspace(0, 20, 400)
    values = np.column_stack([np.abs(np.sin(t)), 100 * np.abs(np.sin(t))])
    per_row = _shown(activity_raster(values, scale="row"))
    shared = _shown(activity_raster(values, scale="shared"))
    assert per_row[0].max() > 0.95 and per_row[1].max() > 0.95
    assert shared[0].max() < 0.02 and shared[1].max() > 0.95
    plt.close("all")
    with pytest.raises(ValueError, match="scale"):
        activity_raster(values, scale="log")


def test_missing_is_shown_as_missing_and_not_as_zero():
    values = np.ones((100, 2))
    values[::2] = 0.0
    values[40:60, 1] = np.nan
    shown = _shown(activity_raster(values))
    assert np.ma.getmaskarray(shown)[1, 40:60].all()
    assert not np.ma.getmaskarray(shown)[0].any() and not np.ma.getmaskarray(shown)[1, :40].any()
    plt.close("all")


def test_a_long_series_is_pooled_and_a_brief_accent_survives():
    values = np.zeros((50000, 1))
    values[31234] = 5.0
    shown = _shown(activity_raster(values, max_columns=500))
    assert shown.shape == (1, 500)
    assert shown.max() > 0.95, "one frame of activity was averaged away"
    plt.close("all")


def test_regions_from_landmarks_move_where_the_body_moves():
    n = 60
    swing = 60 * np.sin(np.linspace(0, 6 * np.pi, n))
    landmarks = _figure(n, arm_angle_deg=swing)
    landmarks[..., :2] *= 400
    landmarks[30] = np.nan
    values, labels = region_activity(landmarks, fs=30.0)
    assert labels == ["head", "torso", "arms", "hands", "legs"]
    assert values.shape == (n, 5)
    arms, legs = values[:, labels.index("arms")], values[:, labels.index("legs")]
    assert np.nanmean(arms) > 0.5 and np.nanmax(legs) < 1e-6
    assert np.isnan(values[0]).all(), "the first frame has no speed"
    assert np.isnan(values[30]).all() and np.isnan(values[31]).all(), "a gap was bridged"


def test_people_from_masks_separate(tmp_path):
    from test_masks import FPS, H, SECS, W, halves

    path = tmp_path / "two.avi"
    frames = []
    for n in range(FPS * SECS):
        f = np.zeros((H, W, 3), np.uint8)
        x = 10 if n % 2 else 30
        f[30:60, x:x + 20] = 255
        f[30:60, 110:130] = 255
        frames.append(f)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                    f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "ffv1", str(path)],
                   input=np.stack(frames).tobytes(), check=True)
    values, times, labels = mask_activity(path, halves())
    assert labels == ["person 1", "person 2"] and values.shape[1] == 2
    assert np.nanmean(values[:, 0]) > 20 * max(np.nanmean(values[:, 1]), 1e-9)

    import musicalgestures
    mg = musicalgestures.MgVideo(str(path))
    figure = mg.activity_raster(track=halves(), target_name=str(tmp_path / "r.png"))
    assert (tmp_path / "r.png").stat().st_size > 1000
    assert figure.data["labels"] == labels
