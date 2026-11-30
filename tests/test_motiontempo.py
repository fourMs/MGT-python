"""Motion tempo, and the rhythm a video's encoding leaves in its frame differences.

A compressed video has keyframes at a fixed interval, and a frame-rate conversion repeats
a frame at a fixed interval. Both show in the frame difference for single frames on an
exact frame lattice, and both are periodic, so a tempo estimate finds them. The signals
here have a known motion period and a known lattice, so the answers are known.
"""
import subprocess
import warnings

import numpy as np
import pytest

from musicalgestures._fold import estimate_period
from musicalgestures._motiontempo import remove_frame_locked

FS = 25.0
N = 3000


def _motion(period=0.65, seed=0):
    """A smooth motion signal that repeats every `period` seconds, not on the frame clock."""
    t = np.arange(N) / FS
    return 0.3 + np.abs(np.sin(np.pi * t / period)) + 0.05 * np.random.default_rng(seed).random(N)


def _bpm(signal):
    return 60.0 / estimate_period(signal, FS, min_period=0.125, max_period=5.0)


def test_a_spike_every_twelfth_frame_is_taken_out_and_the_motion_tempo_found():
    spiked = _motion()
    spiked[11::12] *= 4.0
    assert abs(_bpm(spiked) - 60 / 0.65) > 20, "the spike should mislead the raw estimate"
    cleaned, removed = remove_frame_locked(spiked)
    assert removed and removed[0]["period"] == 12 and removed[0]["phases"] == [11]
    assert _bpm(cleaned) == pytest.approx(60 / 0.65, rel=0.01)


def test_a_dip_every_sixth_frame_is_taken_out_too():
    dipped = _motion()
    dipped[3::6] *= 0.15                       # a repeated frame: almost no difference
    cleaned, removed = remove_frame_locked(dipped)
    assert removed and removed[0]["period"] == 6 and removed[0]["phases"] == [3]
    assert _bpm(cleaned) == pytest.approx(60 / 0.65, rel=0.01)
    #: The subharmonics and harmonics of the lattice go with it.
    spectrum = np.abs(np.fft.rfft(cleaned - cleaned.mean()))
    lines = [int(round(h * N / 6)) for h in (1, 2)]
    assert spectrum[lines].max() < 0.05 * spectrum.max()


def test_spikes_with_no_motion_under_them_leave_no_tempo():
    only = 1.0 + 0.05 * np.random.default_rng(1).random(N)
    only[11::12] = 4.0
    raw = _bpm(only) / 125.0                   # the lattice or one of its harmonics
    assert abs(raw - round(raw)) < 0.01, "raw, the encoder's rhythm is a tempo"
    cleaned, removed = remove_frame_locked(only)
    assert removed[0]["period"] == 12
    with pytest.raises(ValueError, match="no period"):
        _bpm(cleaned)


def test_a_signal_without_a_frame_lattice_is_returned_as_it_came():
    for signal in (_motion(), np.abs(np.random.default_rng(2).normal(size=N)),
                   np.abs(np.cumsum(np.random.default_rng(3).normal(size=N)))):
        cleaned, removed = remove_frame_locked(signal)
        assert removed == [] and np.array_equal(cleaned, signal)


def test_smooth_motion_that_happens_to_keep_frame_time_is_not_an_artefact():
    """A body can repeat every ten frames exactly. It does not do so in single frames."""
    i = np.arange(N)
    smooth = np.abs(np.sin(2 * np.pi * i / 20)) + 0.05 * np.random.default_rng(4).random(N)
    cleaned, removed = remove_frame_locked(smooth)
    assert removed == []
    assert _bpm(cleaned) == pytest.approx(150.0, rel=0.01)


def _video(path, swing, flicker, frames=400, size=(200, 80), fps=25):
    """A solid block swinging with period `swing` frames, and a flicker every `flicker`-th frame."""
    W, H = size
    rng = np.random.default_rng(0)
    raw = np.full((frames, H, W), 40, np.uint8)
    for i in range(frames):
        if swing:
            x = int(round(80 + 60 * np.sin(2 * np.pi * i / swing)))
            raw[i, 20:60, x:x + 40] = 255
        if flicker and i % flicker == 0:
            raw[i] = np.clip(raw[i].astype(int) + rng.integers(-12, 13, (H, W)), 0, 255)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s",
                    f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "ffv1", str(path)],
                   input=raw.tobytes(), check=True)
    return str(path)


def test_motiontempo_reports_the_motion_and_not_the_keyframes(tmp_path):
    import musicalgestures

    swing = 21.3                                   # the block's speed peaks every 10.65 frames
    mg = musicalgestures.MgVideo(_video(tmp_path / "pulsing.avi", swing, flicker=12))
    figure = mg.motiontempo(autoshow=False, target_name=str(tmp_path / "t.png"))
    assert figure.data["tempo_bpm"] == pytest.approx(60 * 25 / (swing / 2), rel=0.02)
    assert figure.data["frame_locked"][0]["period"] == 12
    raw = mg.motiontempo(autoshow=False, clean=False, target_name=str(tmp_path / "r.png"))
    assert raw.data["frame_locked"] == []
    assert len(raw.data["qom"]) == len(figure.data["qom"])


def test_motiontempo_says_so_when_only_the_keyframes_pulse(tmp_path):
    import musicalgestures

    mg = musicalgestures.MgVideo(_video(tmp_path / "still.avi", swing=0, flicker=12))
    with pytest.warns(RuntimeWarning, match="no clear motion tempo"):
        figure = mg.motiontempo(autoshow=False, target_name=str(tmp_path / "t.png"))
    assert np.isnan(figure.data["tempo_bpm"]) and np.isnan(figure.data["dominant_frequency"])
    assert figure.data["frame_locked"][0]["period"] == 12


def test_the_readers_of_the_motion_signal_share_one_signal(tmp_path):
    import musicalgestures
    from musicalgestures._motiontempo import quantity_of_motion
    from musicalgestures._movementbeats import _movement_qom

    path = _video(tmp_path / "pulsing.avi", 21.3, flicker=12)
    mg = musicalgestures.MgVideo(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shared, fps = _movement_qom(mg)
        direct, _, removed = quantity_of_motion(path, report=True)
    assert np.allclose(shared, direct * 255.0) and removed[0]["period"] == 12
