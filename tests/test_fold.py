"""The folded view: a signal cut at its period and stacked, one period per row (temporal)."""
import matplotlib.pyplot as plt
import numpy as np
import pytest

from musicalgestures._fold import estimate_period, fold_signal, folded_view

FS = 50.0


def _pulses(period=0.5, seconds=40.0, fs=FS, width=0.03):
    t = np.arange(int(seconds * fs)) / fs
    phase = (t % period) / period
    return np.exp(-0.5 * ((phase - 0.3) * period / width) ** 2)


def test_what_repeats_lines_up_in_one_column():
    folded = fold_signal(_pulses(0.5), FS, period=0.5)
    matrix = folded["matrix"]
    assert matrix.shape[0] == 80 and folded["period"] == 0.5
    peaks = matrix.argmax(axis=1)
    assert np.ptp(peaks) <= 1, "a signal folded at its own period must stack straight"
    assert abs(folded["phase"][peaks[0]] - 0.15) < 0.03


def test_drift_shows_as_a_slant():
    folded = fold_signal(_pulses(0.5), FS, period=0.51, bins=51)
    peaks = folded["matrix"].argmax(axis=1)[:20].astype(float)
    steps = (np.diff(peaks) + 25) % 51 - 25             # around the wrap at the row's end
    assert (steps <= 0).all() and steps.sum() <= -15, "the peak should walk steadily earlier"


def test_the_period_is_estimated_when_it_is_not_given():
    period = estimate_period(_pulses(0.5), FS)
    assert abs(period - 0.5) < 0.005
    folded = fold_signal(_pulses(0.8, seconds=60), FS)
    assert abs(folded["period"] - 0.8) < 0.01
    assert np.ptp(folded["matrix"].argmax(axis=1)) <= 4


def test_no_period_is_said_and_not_guessed():
    noise = np.random.default_rng(3).normal(size=4000)
    with pytest.raises(ValueError, match="no period"):
        estimate_period(noise, FS)
    with pytest.raises(ValueError, match="no period"):
        fold_signal(noise, FS)
    ramp = np.linspace(0, 1, 4000)                       # energy piles up at the slow edge
    with pytest.raises(ValueError, match="no period"):
        estimate_period(ramp, FS)


def test_a_period_that_does_not_fit_twice_is_refused():
    with pytest.raises(ValueError, match="period"):
        fold_signal(_pulses(0.5, seconds=4), FS, period=3.0)


def test_the_figure_has_one_row_per_period():
    fig = folded_view(_pulses(0.5), FS, period=0.5)
    image = fig.axes[0].images[0].get_array()
    assert image.shape[0] == 80
    assert "0.5" in fig.axes[0].get_title()
    plt.close(fig)


def test_the_method_folds_the_videos_quantity_of_motion(tmp_path):
    """A solid block swinging side to side: its speed, and so the motion, peaks twice a swing."""
    import subprocess

    import musicalgestures

    W, H, fps, swing = 200, 80, 25, 20
    frames = np.zeros((300, H, W), np.uint8)
    for i in range(len(frames)):
        x = int(round(80 + 60 * np.sin(2 * np.pi * i / swing)))
        frames[i, 20:60, x:x + 40] = 255
    path = tmp_path / "swing.avi"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s",
                    f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "ffv1", str(path)],
                   input=frames.tobytes(), check=True)
    mg = musicalgestures.MgVideo(str(path))
    figure = mg.folded(target_name=str(tmp_path / "f.png"))
    assert figure.data["period"] == pytest.approx(swing / 2 / fps, rel=0.02)
    assert (tmp_path / "f.png").stat().st_size > 1000
    assert mg.folded_figure is figure
    with pytest.raises(ValueError, match="fs"):
        mg.folded(signal=np.ones(100))


def test_a_slow_wander_is_not_a_period():
    """A random walk has most of its energy in its slowest bins and no period at all."""
    walk = np.cumsum(np.random.default_rng(5).normal(size=6000))
    with pytest.raises(ValueError, match="no period"):
        estimate_period(walk, FS)
