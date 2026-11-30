"""The slit-scan: one line of every frame, side by side (spatial-temporal)."""
import cv2
import numpy as np
import pytest

from musicalgestures._videograms import slitscan

from _synth import moving_block_video

W, H, BLOCK, FRAMES, DX = 320, 240, 48, 40, 4


@pytest.fixture(scope="module")
def crossing(tmp_path_factory):
    return moving_block_video(tmp_path_factory.mktemp("slit") / "cross.mp4", dx=DX,
                              frames=FRAMES, size=(W, H), block=BLOCK)


def _decoded(path):
    capture = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    return np.array(frames)


def test_a_column_slit_keeps_that_column_of_every_frame(crossing):
    strip, info = slitscan(crossing, axis="x", position=100)
    frames = _decoded(crossing)
    assert strip.shape == (H, len(frames), 3), "time must run along the width"
    assert info["position"] == 100 and len(info["times"]) == len(frames)
    expected = frames[:, :, 100].transpose(1, 0, 2)
    assert np.abs(strip.astype(int) - expected.astype(int)).mean() < 3.0


def test_a_row_slit_stacks_time_downwards(crossing):
    strip, info = slitscan(crossing, axis="y", position=120)
    assert strip.shape == (FRAMES, W, 3)
    #: The block crosses the row from left to right, so its trace is a diagonal.
    rows = np.abs(strip.astype(int).mean(axis=2) - np.median(strip.mean(axis=2), axis=0))
    centres = [np.average(np.arange(W), weights=r + 1e-9) for r in rows > 40]
    assert centres[-1] - centres[0] > 100


def test_the_slit_can_be_put_where_the_motion_is(crossing):
    _, info = slitscan(crossing, axis="y", position="motion")
    top = (H - BLOCK) // 2
    assert top <= info["position"] < top + BLOCK, info["position"]
    with pytest.raises(ValueError, match="position"):
        slitscan(crossing, axis="x", position=W)
    with pytest.raises(ValueError, match="axis"):
        slitscan(crossing, axis="t")


def test_a_slit_that_follows_a_point_stays_on_it(crossing):
    x0 = (W - BLOCK) // 2 - DX * FRAMES // 2
    centres = x0 + DX * np.arange(FRAMES) + BLOCK / 2.0
    times = np.arange(FRAMES) / 25.0
    followed, info = slitscan(crossing, axis="x", position=centres, position_times=times)
    fixed, _ = slitscan(crossing, axis="x", position=W // 2)
    rows = slice((H - BLOCK) // 2 + 4, (H + BLOCK) // 2 - 4)
    #: On the block the followed slit shows the same texture column in every frame.
    assert followed[rows].astype(float).std(axis=1).mean() < 0.5 * fixed[rows].astype(float).std(axis=1).mean()
    assert np.allclose(info["position"], centres, atol=1.0)


def test_a_missing_point_leaves_its_column_empty(crossing):
    centres = np.full(FRAMES, 160.0)
    centres[10:15] = np.nan
    strip, _ = slitscan(crossing, axis="x", position=centres,
                        position_times=np.arange(FRAMES) / 25.0)
    assert (strip[:, 10:15] == 0).all() and strip[:, 20].any()


def test_a_long_recording_is_sampled_to_a_bounded_strip(crossing):
    strip, info = slitscan(crossing, axis="x", max_columns=10)
    assert strip.shape[1] <= 11 and info["fps"] < 25


def test_the_method_writes_the_strip_with_a_time_axis(crossing, tmp_path):
    import musicalgestures

    mg = musicalgestures.MgVideo(crossing)
    figure = mg.slitscan(axis="x", position="motion", target_name=str(tmp_path / "s.png"))
    assert (tmp_path / "s.png").stat().st_size > 1000
    assert figure.figure.axes[0].get_xlabel() == "time (s)"
    assert mg.slitscan_figure is figure
