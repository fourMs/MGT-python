"""The two bundled videos as reference cases.

They stand for the material the toolbox is made for, and their character is known from the
recordings themselves, not from any analysis: the dancer moves fluently to sound without a
pulse, so there is no tempo, and the same music comes three times, so there is one slow
repetition near a third of the length. The pianist plays a fast 3/4 in phrases, so there is
a clear tempo that moves a little, and the motion keeps the tempo of the sound.

Tested as ranges and qualities. Marked slow: each video is decoded in full.
"""
import os
import shutil
import warnings

import numpy as np
import pytest

import musicalgestures

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not (os.path.exists(str(getattr(musicalgestures.examples, "dance", "")))
             and os.path.exists(str(getattr(musicalgestures.examples, "pianist", "")))),
        reason="the bundled example videos are not installed"),
]

librosa = pytest.importorskip("librosa")


@pytest.fixture(scope="module")
def measured(tmp_path_factory):
    """Every tempo, period and beat rate the package reports from motion, for both videos."""
    from musicalgestures._fold import estimate_period
    from musicalgestures._motiontempo import quantity_of_motion

    out = {}
    folder = tmp_path_factory.mktemp("reference")
    for name in ("dance", "pianist"):
        #: a copy, so the sound and data files written beside it stay out of the package
        video = musicalgestures.MgVideo(shutil.copy(getattr(musicalgestures.examples, name),
                                                    folder))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tempo = video.motiontempo(autoshow=False, target_name=str(folder / f"{name}_t.png"))
            similarity = video.tempo_similarity(autoshow=False,
                                                target_name=str(folder / f"{name}_s.png"))
            beats = video.beat_statistics(source="motion",
                                          target_name=str(folder / f"{name}_b.png"))
            descriptors = video.motiondescriptors(target_name=str(folder / f"{name}_d.png"))
            gram = video.motion_tempogram(target_name=str(folder / f"{name}_g.png"))
        signal, fps = quantity_of_motion(video.filename)
        y, sr = video._load()
        loudness = librosa.feature.rms(y=y, hop_length=512)[0]
        periods = {}
        for label, series, rate, kwargs in (
                ("motion tempo search", signal, fps, {}),
                ("motion slow search", signal, fps, {"search": "slow"}),
                ("motion slow candidate", signal, fps, {"search": "slow", "alpha": None}),
                ("sound slow search", loudness, sr / 512, {"search": "slow"})):
            try:
                periods[label] = estimate_period(series, rate, **kwargs)
            except ValueError:
                periods[label] = float("nan")
        onsets = librosa.onset.onset_strength(y=y, sr=sr)
        out[name] = {
            "fps": fps, "duration": len(signal) / fps, "tempo": tempo.data,
            "similarity": similarity.data, "periods": periods,
            "beats": None if beats is None else float(beats.data["tempo"]),
            "levels": gram.data["levels"], "sound_levels": gram.data["sound"]["levels"],
            "image": gram.image,
            "dominant": float(descriptors.data["dominant_freq"]) * 60.0,
            "sound_tempo": float(np.median(librosa.feature.tempo(
                onset_envelope=onsets, sr=sr, aggregate=None))),
        }
    return out


def test_the_dancer_has_no_tempo(measured):
    dancer = measured["dance"]
    assert np.isnan(dancer["tempo"]["tempo_bpm"]), "fluent motion to unpulsed sound has no tempo"
    assert dancer["tempo"]["tempo_share"] < 0.5 and dancer["tempo"]["reason"]
    assert np.isnan(dancer["similarity"]["motion_tempo_bpm"])
    assert np.isnan(dancer["periods"]["motion tempo search"])


def test_the_dancer_has_one_slow_repetition_near_a_third_of_its_length(measured):
    dancer = measured["dance"]
    third = dancer["duration"] / 3
    #: The music repeats, three times over, and that is plain in the sound.
    assert dancer["periods"]["sound slow search"] == pytest.approx(third, abs=3.0)
    #: The motion follows it only weakly: its strongest repetition lies at the same
    #: period, but a signal this long and this smooth correlates as well by chance.
    assert dancer["periods"]["motion slow candidate"] == pytest.approx(third, abs=3.0)
    assert np.isnan(dancer["periods"]["motion slow search"])


def test_the_pianist_keeps_the_tempo_of_the_sound_and_lets_it_move(measured):
    pianist = measured["pianist"]
    tempo = pianist["tempo"]
    assert tempo["tempo_bpm"] == pytest.approx(pianist["sound_tempo"], abs=8.0)
    assert tempo["tempo_share"] >= 1 / 2
    low, high = tempo["tempo_quartiles"]
    assert 1.0 < high - low < 20.0, "a played tempo moves a little, and only a little"
    assert pianist["similarity"]["motion_tempo_bpm"] == pytest.approx(tempo["tempo_bpm"], abs=0.01)
    assert pianist["similarity"]["tempo_agreement"] > 0.8
    assert np.isnan(pianist["periods"]["sound slow search"]), "nothing in it comes three times"


def test_nothing_reports_the_encoders_rhythm(measured):
    """No tempo, period or beat rate is the one the raw frame differences are ruled by.

    That one is measured here, as the dominant frequency of the uncleaned signal: the
    dancer's keyframe every 12 frames and the pianist's near-repeated frame every sixth.
    """
    from musicalgestures._analysis import dominant_frequency
    from musicalgestures._motiontempo import quantity_of_motion

    for name, video in measured.items():
        assert video["tempo"]["frame_locked"], f"{name}: no frame-locked rhythm was found"
        raw, fps = quantity_of_motion(getattr(musicalgestures.examples, name), clean=False)
        encoder = 60.0 * dominant_frequency(raw, fps, fmin=0.2, fmax=8.0)
        whole = 60.0 * fps / encoder
        assert abs(whole - round(whole)) < 0.02, f"{name}: {encoder:.1f} is not on the frame clock"
        locked = [encoder * k for k in (0.25, 0.5, 1, 2, 3)]
        reported = {
            "motiontempo": video["tempo"]["tempo_bpm"],
            "tempo_similarity": video["similarity"]["motion_tempo_bpm"],
            "beat_statistics": video["beats"],
            "motiondescriptors": video["dominant"],
            **{label: 60.0 / p if p and np.isfinite(p) else float("nan")
               for label, p in video["periods"].items() if label.startswith("motion")},
        }
        for function, value in reported.items():
            if value is None or not np.isfinite(value):
                continue
            nearest = min(locked, key=lambda bpm: abs(bpm - value))
            assert abs(value - nearest) > 0.02 * nearest, (
                f"{name}: {function} reports {value:.1f} per minute, and the raw signal's "
                f"frame-locked rhythm is {encoder:.1f}")


BEAT = (40.0, 240.0)


def test_the_dancer_has_no_level_in_the_beat_range_and_one_slow_level_in_its_music(measured):
    dancer = measured["dance"]
    assert os.path.exists(dancer["image"])
    assert not [lv for lv in dancer["levels"] if BEAT[0] <= lv["rate"] <= BEAT[1]]
    slow = [lv for lv in dancer["levels"] if lv["method"] == "autocorrelation"]
    assert len(slow) == 1, slow
    assert slow[0]["period"] == pytest.approx(dancer["duration"] / 3, abs=3.0)
    assert slow[0]["supported"], "the repetition is the music's"
    heard = [lv for lv in dancer["sound_levels"] if lv["method"] == "autocorrelation"]
    assert any(lv["significant"] and abs(lv["period"] - slow[0]["period"]) < 1.0 for lv in heard)


def test_the_pianist_moves_at_several_levels_at_once(measured):
    """A beat that keeps the sound's, and the faster levels of the hands, in one family."""
    pianist = measured["pianist"]
    levels = pianist["levels"]
    assert len(levels) >= 2
    beats = [lv for lv in levels if BEAT[0] <= lv["rate"] <= BEAT[1] and lv["significant"]]
    assert len(beats) == 1, beats
    beat = beats[0]
    heard = [lv["rate"] for lv in pianist["sound_levels"]
             if BEAT[0] <= lv["rate"] <= BEAT[1] and lv["significant"]]
    assert any(abs(beat["rate"] - rate) <= 0.05 * rate for rate in heard), (beat, heard)
    assert beat["rate"] == pytest.approx(pianist["tempo"]["tempo_bpm"], rel=0.05)
    faster = [lv for lv in levels if lv["rate"] > 1.5 * beat["rate"]]
    assert faster and all(lv["family"] == beat["family"] for lv in faster)
    assert not [lv for lv in levels if lv["method"] == "autocorrelation"], \
        "nothing in it comes three times"


def test_no_level_is_the_encoders_unless_the_sound_has_it_too(measured):
    for name, video in measured.items():
        for level in video["levels"]:
            assert not level["frame_locked"] or level["supported"], (name, level)
