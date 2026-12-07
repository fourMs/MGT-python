"""Beat-timing deviations are measured against a local grid, and beat_statistics() writes
only where target_name points.

One straight grid over a whole recording reads tempo drift as timing deviation: on the
bundled pianist the deviations ran from +600 to -600 to +800 ms against a 545 ms beat. A
grid predicted from each beat's neighbours follows the drift and leaves the timing.
"""
import os

import numpy as np
import pytest
import soundfile as sf

from musicalgestures._analysis import beat_grid_deviations


def _ritardando(n=60, jitter_ms=15.0, seed=1):
    """Beats slowing from 500 to 700 ms apart, each displaced by a known jitter."""
    ibi = np.linspace(0.5, 0.7, n - 1)
    grid = np.concatenate([[1.0], 1.0 + np.cumsum(ibi)])
    jitter = np.random.default_rng(seed).normal(0, jitter_ms / 1000, n)
    return grid + jitter, jitter


def test_drift_is_not_read_as_deviation():
    times, jitter = _ritardando()
    k = np.arange(len(times))
    global_dev = times - np.polyval(np.polyfit(k, times, 1), k)
    d = beat_grid_deviations(times)
    local_dev = d["deviations_s"]
    assert global_dev.std() > 0.15                      # the straight grid: drift as deviation
    assert local_dev.std() < 0.025                      # the local grid: the 15 ms jitter
    assert np.corrcoef(local_dev, jitter)[0, 1] > 0.8  # neighbours carry jitter too
    assert np.allclose(d["local_period_s"][[0, -1]], [0.5, 0.7], atol=0.03)
    expected_phase = (local_dev / d["local_period_s"]) * 2 * np.pi % (2 * np.pi)
    assert np.allclose(d["beat_phases"], expected_phase)


def test_a_steady_beat_has_no_deviation():
    d = beat_grid_deviations(0.3 + 0.6 * np.arange(20))
    assert np.abs(d["deviations_s"]).max() < 1e-9
    assert np.allclose(d["local_period_s"], 0.6)


def test_too_few_beats():
    with pytest.raises(ValueError):
        beat_grid_deviations(np.array([0.0, 0.5, 1.0]))


def test_beat_statistics_writes_only_its_target(tmp_path):
    import musicalgestures as mg
    sr = 22050
    y = np.zeros(int(20 * sr), np.float32)
    click = np.sin(2 * np.pi * 1000 * np.arange(400) / sr) * np.exp(-np.arange(400) / 80)
    for t in np.arange(0.5, 19.5, 0.5):
        y[int(t * sr):int(t * sr) + 400] += click.astype(np.float32)
    src = tmp_path / "in"
    src.mkdir()
    wav = src / "clicks.wav"
    sf.write(wav, y, sr)
    out = tmp_path / "out"
    out.mkdir()
    target = str(out / "stats.png")

    fig = mg.MgAudio(str(wav)).beat_statistics(autoshow=False, dpi=50, target_name=target)

    assert os.listdir(src) == ["clicks.wav"]
    assert os.listdir(out) == ["stats.png"]
    d = fig.data
    assert np.allclose(d["deviations_s"], beat_grid_deviations(d["beat_times"])["deviations_s"])
