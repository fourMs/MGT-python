"""The two bundled videos as reference cases.

They stand for the material the toolbox is made for, and their character is known from the
recordings themselves, not from any analysis: the dancer moves fluently to sound without a
pulse, so there is no tempo, and the same music comes three times, so there is one slow
repetition near a third of the length. The pianist plays a fast 3/4 in phrases, so there is
a clear tempo that moves a little, and the motion keeps the tempo of the sound.

Tested as ranges and qualities. Marked slow: each video is decoded in full.
"""
import os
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
        video = musicalgestures.MgVideo(getattr(musicalgestures.examples, name))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tempo = video.motiontempo(autoshow=False, target_name=str(folder / f"{name}_t.png"))
            similarity = video.tempo_similarity(autoshow=False,
                                                target_name=str(folder / f"{name}_s.png"))
            beats = video.beat_statistics(source="motion",
                                          target_name=str(folder / f"{name}_b.png"))
            descriptors = video.motiondescriptors(target_name=str(folder / f"{name}_d.png"))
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
    #: The sound repeats, three times over, and that is plain in the sound.
    assert dancer["periods"]["sound slow search"] == pytest.approx(third, abs=3.0)
    #: The motion follows it at the same period, as its strongest repetition.
    assert dancer["periods"]["motion slow candidate"] == pytest.approx(third, abs=3.0)


def test_the_pianist_keeps_the_tempo_of_the_sound_and_lets_it_move(measured):
    pianist = measured["pianist"]
    tempo = pianist["tempo"]
    assert tempo["tempo_bpm"] == pytest.approx(pianist["sound_tempo"], abs=8.0)
    assert tempo["tempo_share"] >= 2 / 3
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
