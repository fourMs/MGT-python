"""The time-coloured composite: where motion was, and by colour when (spatial)."""
import numpy as np
import pytest

from musicalgestures._spacetime import motion_time_map, time_composite

from _synth import moving_block_video


def _frames():
    """Ten frames. A patch flickers at the left early and at the right late; one pixel
    block in the middle moves strongly early and weakly late."""
    frames = np.zeros((10, 40, 60), np.uint8)
    frames[1, 5:15, 5:15] = 200            # left: changes at t=1 and t=2
    frames[7, 5:15, 45:55] = 200           # right: changes at t=7 and t=8
    frames[3, 20:30, 25:35] = 220          # middle, strong, at t=3 and t=4
    frames[8, 20:30, 25:35] = 60           # middle, weak, at t=8 and t=9
    return frames, np.arange(10, dtype=float)


def test_each_place_carries_the_time_it_moved():
    frames, times = _frames()
    when, strength = motion_time_map(frames, times)
    assert when[10, 10] in (1.0, 2.0)
    assert when[10, 50] in (7.0, 8.0)
    assert np.isnan(when[35, 2]), "a place that never moved must carry no time"
    assert strength[35, 2] == 0 and strength[10, 10] > 0.5


def test_overlapping_moments_combine_as_documented():
    frames, times = _frames()
    strongest, _ = motion_time_map(frames, times, combine="strongest")
    latest, _ = motion_time_map(frames, times, combine="latest")
    assert strongest[25, 30] in (3.0, 4.0), "the strongest motion there was early"
    assert latest[25, 30] == 9.0, "the latest motion there was at the end"
    with pytest.raises(ValueError, match="combine"):
        motion_time_map(frames, times, combine="mean")


def test_motion_below_the_threshold_is_not_motion():
    frames, times = _frames()
    when, _ = motion_time_map(frames, times, threshold=0.5)     # 0.5 of 255 is above 60
    assert when[25, 30] in (3.0, 4.0)
    latest, _ = motion_time_map(frames, times, threshold=0.5, combine="latest")
    assert latest[25, 30] == 4.0, "the weak late motion should have been ignored"


def test_a_mask_keeps_one_part_of_the_frame():
    frames, times = _frames()
    left = np.zeros((40, 60), bool)
    left[:, :20] = True
    when, _ = motion_time_map(frames, times, masks=[left] * 10)
    assert np.isfinite(when[10, 10]) and np.isnan(when[10, 50])


@pytest.fixture(scope="module")
def crossing(tmp_path_factory):
    return moving_block_video(tmp_path_factory.mktemp("timecomp") / "cross.mp4", dx=4,
                              frames=50, noise=0)


def test_on_video_time_runs_along_the_direction_of_travel(crossing):
    result = time_composite(crossing, width=320, threshold=0.1)
    when = result["when"]
    assert result["picture"].shape == (240, 320, 3)
    band = when[110:130]                                 # rows the block passes through
    xs = np.nonzero(np.isfinite(band).any(axis=0))[0]
    assert len(xs) > 100
    column_time = np.array([np.nanmedian(band[:, x]) for x in xs])
    assert np.corrcoef(xs, column_time)[0, 1] > 0.9, "later is not further along"
    assert np.isnan(when[:40]).mean() > 0.95, "the still background was coloured"
    assert 1.9 < result["times"][1] - result["times"][0] <= 2.0


def test_sampling_keeps_a_long_recording_bounded(crossing):
    result = time_composite(crossing, width=160, max_frames=10)
    assert result["frames"] <= 11 and result["fps"] < 25


def test_the_method_writes_a_picture_with_a_colour_bar(crossing, tmp_path):
    import musicalgestures

    mg = musicalgestures.MgVideo(crossing)
    figure = mg.time_composite(width=160, target_name=str(tmp_path / "t.png"))
    assert (tmp_path / "t.png").stat().st_size > 1000
    assert len(figure.figure.axes) == 2, "picture and colour bar"
    assert figure.figure.axes[1].get_xlabel() == "time (s)"
    assert mg.time_composite_figure is figure
    with pytest.raises(ValueError, match="mask_object"):
        from test_masks import halves
        mg.time_composite(mask=halves(), mask_object=5)
