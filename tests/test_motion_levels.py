"""Several periodicities at once: the levels of a motion signal, and its tempogram.

Music runs at several temporal levels at the same time: a beat, its subdivision by the
hands, the bar, the phrase, the repetition of a passage. None of them is the tempo, and a
function that reports one rate hides the others. `motion_levels` lists them all, each with
its strength against a stated null, its steadiness over time and a flag when it falls on
the encoder's frame lattice. These tests use synthetic signals only: no video, no model,
no network.
"""
import numpy as np
import pytest

from musicalgestures._fold import tempo_over_time

FS = 25.0


def _pulse(bpm, seconds, sharpness=2, phase=0.0):
    """A pulse at `bpm`: one smooth burst of motion per beat."""
    t = np.arange(int(seconds * FS)) / FS
    return np.clip(np.cos(2 * np.pi * bpm / 60.0 * t + phase), 0, None) ** sharpness


def _noise(seconds, seed, level=0.3):
    rng = np.random.default_rng(seed)
    return level * rng.random(int(seconds * FS))


def _rates(result, significant=True):
    return [lv["rate"] for lv in result["levels"] if lv["significant"] or not significant]


def _near(rates, target, tolerance=0.04):
    return any(abs(r - target) <= tolerance * target for r in rates)


def test_two_simultaneous_rates_are_both_reported():
    from musicalgestures._levels import motion_levels

    signal = _pulse(100, 90) + 0.7 * _pulse(270, 90, sharpness=4) + _noise(90, 0)
    result = motion_levels(signal, FS, clean=False)
    rates = _rates(result)
    assert _near(rates, 100) and _near(rates, 270), rates
    for level in result["levels"]:
        assert set(level) >= {"rate", "period", "strength", "chance", "significant", "presence",
                              "frame_locked", "supported", "family", "ratio", "method"}
    beat = min(result["levels"], key=lambda lv: abs(lv["rate"] - 100))
    assert beat["presence"] > 0.8 and beat["strength"] > beat["chance"]
    assert beat["period"] == pytest.approx(60.0 / beat["rate"])


def test_levels_at_a_metrical_ratio_form_one_family():
    from musicalgestures._levels import motion_levels

    signal = _pulse(96, 90) + 0.8 * _pulse(144, 90, sharpness=6) + _noise(90, 3)
    result = motion_levels(signal, FS, clean=False)
    beat = min(result["levels"], key=lambda lv: abs(lv["rate"] - 96))
    fast = min(result["levels"], key=lambda lv: abs(lv["rate"] - 144))
    assert abs(beat["rate"] - 96) < 4 and abs(fast["rate"] - 144) < 6
    assert beat["family"] == fast["family"], "96 and 144 per minute stand at 3/2"
    assert (beat["ratio"], fast["ratio"]) == ("1", "3/2")
    #: A steady beat correlates with itself at every multiple of its period; those
    #: multiples are the beat again and not slower levels.
    assert not [lv for lv in result["levels"] if lv["method"] == "autocorrelation"]


def test_a_frame_locked_spike_train_is_flagged_and_not_reported_as_a_level():
    from musicalgestures._levels import motion_levels

    seconds = 80
    signal = _pulse(90, seconds) + _noise(seconds, 1)
    spikes = np.zeros_like(signal)
    spikes[::12] = 2.5                              # a keyframe every 12 frames: 125 per minute
    result = motion_levels(signal + spikes, FS)
    assert [lv["period"] for lv in result["frame_locked"]] == [12]
    rates = _rates(result)
    assert _near(rates, 90)
    for lattice in (125.0, 250.0, 375.0):
        assert not any(abs(lv["rate"] - lattice) < 4 and not lv["frame_locked"]
                       for lv in result["levels"]), f"{lattice} per minute is the encoder's"
    #: Motion that happens to fall on a lattice line is kept, and said to coincide.
    on_line = _pulse(125, seconds, sharpness=1) + _noise(seconds, 2)
    flagged = motion_levels(on_line, FS, clean=False, frame_locked=[{"period": 12}])
    level = min(flagged["levels"], key=lambda lv: abs(lv["rate"] - 125))
    assert abs(level["rate"] - 125) < 3 and level["frame_locked"]


def test_a_slow_repetition_and_a_fast_rate_are_found_together():
    from musicalgestures._levels import motion_levels

    rng = np.random.default_rng(2)
    period = 21.0
    n = int(period * FS)
    passage = np.abs(np.convolve(rng.normal(size=n + 200), np.hanning(100), "same")[100:100 + n])
    slow = np.tile(passage / passage.std(), 3)
    signal = slow + 0.8 * _pulse(120, 3 * period) + 0.3 * rng.normal(size=3 * n)
    result = motion_levels(signal, FS, clean=False)
    slow_levels = [lv for lv in result["levels"] if lv["method"] == "autocorrelation"]
    assert any(abs(lv["period"] - period) < 1.0 and lv["significant"] for lv in slow_levels)
    assert _near(_rates(result), 120)


def test_unpulsed_motion_has_no_level_in_the_beat_range():
    from musicalgestures._levels import motion_levels

    for seed in range(4):
        rng = np.random.default_rng(seed)
        n = int(90 * FS)
        wander = np.abs(np.convolve(rng.normal(size=n + 60), np.hanning(30), "same")[:n])
        result = motion_levels(wander + 0.1 * rng.random(n), FS, clean=False)
        assert not [r for r in _rates(result) if 40 <= r <= 240], f"seed {seed}"


def test_the_motion_tempogram_spans_the_slow_and_the_fast():
    from musicalgestures._levels import motion_tempogram

    signal = _pulse(100, 60) + _noise(60, 4)
    gram = motion_tempogram(signal, FS)
    assert gram["matrix"].shape == (len(gram["rates"]), len(gram["times"]))
    assert gram["rates"][0] <= 20 and gram["rates"][-1] >= 400
    assert np.all(np.diff(np.log(gram["rates"])) > 0)
    row = int(np.argmin(np.abs(gram["rates"] - 100)))
    assert np.nanmedian(gram["matrix"][row]) > 2 * np.nanmedian(gram["matrix"])


def _wavering(seed):
    """A pulse near 110 whose windows often lose it to stronger unpulsed motion."""
    rng = np.random.default_rng(seed)
    seconds = 96.0
    n = int(seconds * FS)
    wander = np.convolve(rng.normal(size=n + 400), np.hanning(200), "same")[200:200 + n]
    rate = 110 / 60.0 * (1 + 0.04 * wander / np.abs(wander).max())
    pulse = np.clip(np.cos(2 * np.pi * np.cumsum(rate) / FS), 0, None) ** 2
    #: Phrases in which the player's motion is mostly other than the beat.
    gate = 0.35 + 0.65 * (np.sin(2 * np.pi * np.arange(n) / FS / 31.0) > -0.2)
    unpulsed = np.abs(np.convolve(rng.normal(size=n + 60), np.hanning(30), "same")[:n])
    return gate * pulse + 1.0 * unpulsed / unpulsed.std() * (1.3 - gate) + 0.2 * rng.random(n)


def test_the_agreement_rule_at_one_half_accepts_a_tempo_that_two_thirds_rejected():
    found = [tempo_over_time(_wavering(seed), FS) for seed in range(6)]
    middling = [t for t in found if 0.5 <= t["share"] < 2 / 3]
    assert middling, [round(t["share"], 2) for t in found]
    for tempo in middling:
        assert tempo["tempo_bpm"] == pytest.approx(110, rel=0.05)
        assert tempo["reason"] is None
    strict = tempo_over_time(_wavering(found.index(middling[0])), FS, min_share=2 / 3)
    assert np.isnan(strict["tempo_bpm"])


def test_the_per_marker_rate_of_pose_does_not_report_a_repeated_frame():
    """A frame repeated every sixth frame stops every marker for one frame: 5 per second."""
    from musicalgestures._pose_visualize import _per_marker_stats

    fps, frames = 30.0, 1800
    rng = np.random.default_rng(0)
    t = np.arange(frames) / fps
    xy = np.stack([0.5 + 0.05 * np.sin(2 * np.pi * 0.7 * t) + 0.02 * rng.normal(size=frames),
                   0.5 + 0.02 * rng.normal(size=frames)], axis=1)
    for k in range(5, frames, 6):
        xy[k] = xy[k - 1]
    _, freq = _per_marker_stats(xy[:, None, :], fps)
    assert abs(freq[0] - 5.0) > 0.1, f"{freq[0]:.2f} Hz is the repeated frame"
