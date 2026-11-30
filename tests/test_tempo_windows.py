"""Tempo in windows, and slow periods: what a single spectrum over the whole file cannot see.

Music breathes, so a tempo wanders by a few per cent, and over a whole recording its
spectral peak is smeared until it no longer stands out. In windows of a few bars it is
plain. A slow repetition, the same passage coming three times, has too few cycles for a
spectrum at all and is found in the autocorrelation.
"""
import numpy as np
import pytest

from musicalgestures._fold import estimate_period, fold_signal, tempo_over_time

FS = 25.0


def _breathing(bpm=110.0, depth=0.06, seconds=96.0, seed=0):
    """A pulse whose tempo wanders by about `depth` around `bpm`, as played music does."""
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    wander = np.convolve(rng.normal(size=n + 400), np.hanning(200), "same")[200:200 + n]
    wander = wander / max(np.abs(wander).max(), 1e-12)
    rate = bpm / 60.0 * (1 + depth * wander)
    phase = 2 * np.pi * np.cumsum(rate) / FS
    return 0.4 + np.clip(np.cos(phase), 0, None) ** 2 + 0.3 * rng.random(n)


def _arrhythmic(seconds=96.0, seed=1):
    """Fluent motion: a smooth random wander with no pulse in it."""
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    return np.abs(np.convolve(rng.normal(size=n + 60), np.hanning(30), "same")[:n]) + 0.1 * rng.random(n)


TEMPI = (104, 111, 117, 107, 114, 102, 110, 116)      # per phrase; their mean is 110.1


def _phrases(seed=0, each=15.0):
    """A pulse that takes a new tempo with every phrase, over some unpulsed motion."""
    rng = np.random.default_rng(seed)
    rate = np.repeat(np.array(TEMPI) / 60.0, int(each * FS))
    phase = 2 * np.pi * np.cumsum(rate) / FS
    wander = _arrhythmic(seconds=len(rate) / FS, seed=seed + 50)
    return (0.4 + np.clip(np.cos(phase), 0, None) ** 2 + 0.3 * rng.random(len(rate))
            + 0.3 * wander / wander.std())


def test_a_tempo_that_moves_by_phrase_is_found_in_windows_where_one_spectrum_misses():
    signal = _phrases()
    try:
        whole = 60.0 / estimate_period(signal, FS, min_period=0.25, max_period=1.5)
    except ValueError:
        whole = float("nan")
    #: One spectrum over the file holds a line per phrase and reports one of them.
    assert not abs(whole - np.mean(TEMPI)) < 3.0, "the whole-file peak should miss the middle"
    tempo = tempo_over_time(signal, FS)
    assert tempo["tempo_bpm"] == pytest.approx(np.mean(TEMPI), abs=2.5)
    assert tempo["share"] >= 1 / 2 and tempo["reason"] is None
    low, high = tempo["quartiles"]
    assert 3.0 < high - low < 15.0, "the spread should show the phrases and no more"
    assert len(tempo["curve"]) == len(tempo["times"]) >= 20


def test_fluent_motion_without_a_pulse_has_no_tempo():
    for seed in range(5):
        tempo = tempo_over_time(_arrhythmic(seed=seed), FS)
        assert np.isnan(tempo["tempo_bpm"]), f"seed {seed} gave {tempo['tempo_bpm']:.1f}"
        assert "agree" in tempo["reason"] and tempo["share"] < 1 / 2
        assert len(tempo["curve"]) >= 20, "the windows are still reported"


def test_a_steady_tempo_has_all_windows_agreeing_and_a_narrow_spread():
    tempo = tempo_over_time(_breathing(depth=0.0), FS)
    assert tempo["tempo_bpm"] == pytest.approx(110.0, abs=1.5) and tempo["share"] > 0.9
    assert tempo["quartiles"][1] - tempo["quartiles"][0] < 2.0


def test_a_recording_too_short_for_windows_falls_back_to_one_estimate():
    tempo = tempo_over_time(_breathing(depth=0.0, seconds=15.0), FS)
    assert tempo["tempo_bpm"] == pytest.approx(110.0, abs=2.0) and len(tempo["curve"]) == 1


def _thrice(period=21.0, seed=2):
    """One smooth passage of `period` seconds, three times over, with noise on top."""
    rng = np.random.default_rng(seed)
    n = int(period * FS)
    passage = np.abs(np.convolve(rng.normal(size=n + 200), np.hanning(100), "same")[100:100 + n])
    return np.tile(passage, 3) + 0.3 * passage.std() * rng.normal(size=3 * n)


def test_a_slow_repetition_of_three_cycles_is_found_at_its_period():
    signal = _thrice(21.0)
    assert estimate_period(signal, FS, search="slow") == pytest.approx(21.0, abs=1.0)
    folded = fold_signal(signal, FS, search="slow")
    assert folded["matrix"].shape[0] == 3
    rows = np.nan_to_num(folded["matrix"])
    assert np.corrcoef(rows[0], rows[1])[0, 1] > 0.5, "the stacked rows should resemble each other"


def test_no_slow_repetition_is_said_and_not_guessed():
    wander = _arrhythmic(seconds=63.0, seed=7)
    with pytest.raises(ValueError, match="no period"):
        estimate_period(wander, FS, search="slow")
    with pytest.raises(ValueError, match="search"):
        estimate_period(wander, FS, search="fast")
    #: Without the chance test the strongest lag is returned, as a candidate to look at.
    assert 8.0 <= estimate_period(wander, FS, search="slow", alpha=None, min_correlation=0.0) <= 26.0


def test_folding_keeps_the_last_incomplete_row_as_missing():
    signal = np.arange(250, dtype=float)             # 10 s at 25 Hz
    folded = fold_signal(signal, FS, period=4.0)     # 2.5 periods
    assert folded["matrix"].shape[0] == 3
    assert np.isnan(folded["matrix"][2, -1]) and np.isfinite(folded["matrix"][2, 0])
    assert fold_signal(signal, FS, period=4.5)["matrix"].shape[0] == 2   # 0.22 of a row is dropped
