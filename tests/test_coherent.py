"""The coherent display: general rows of a performance on one time axis.

Relative tempo must read a known stretch and must refuse two recordings that are not the same
music; relative loudness compares a recording only with itself; the constant-Q rows put a note
in its own bin; the figure draws every row kind.
"""
import os

import numpy as np
import pytest

from musicalgestures._coherent import (coherent_figure, cqt_rows, phrase_contrast, relative_loudness,
                                       relative_tempo)

EX = os.path.join(os.path.dirname(__file__), "..", "musicalgestures", "examples")


def _chroma_path(ya, yb, sr):
    import librosa
    ca = librosa.feature.chroma_cqt(y=ya, sr=sr, hop_length=512)
    cb = librosa.feature.chroma_cqt(y=yb, sr=sr, hop_length=512)
    D, wp = librosa.sequence.dtw(X=ca, Y=cb, metric="cosine")
    wp = wp[::-1]
    from scipy.spatial.distance import cdist
    cost = np.array([cdist(ca[:, [i]].T, cb[:, [j]].T, "cosine")[0, 0] for i, j in wp])
    return wp[:, 0] * 512 / sr, wp[:, 1] * 512 / sr, cost


def _load(name, dur=40.0):
    librosa = pytest.importorskip("librosa")
    path = os.path.join(EX, name)
    if not os.path.exists(path):
        pytest.skip(f"{name} not bundled")
    import subprocess
    import tempfile
    #: extracted with ffmpeg into a temporary folder, as audio_source does beside the file:
    #: librosa reads a video's sound only through audioread, which is not installed on
    #: Python 3.13 and later, and nothing may be written into the package's examples
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "sound.wav")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-vn",
                        "-acodec", "pcm_s16le", wav], check=True)
        y, sr = librosa.load(wav, sr=22050, mono=True, duration=dur)
    return y, sr


def test_relative_tempo_reads_a_known_stretch_on_the_pianist():
    """The pianist played 10% faster than a slowed copy of itself: the ratio is 1.1."""
    import librosa
    y, sr = _load("pianist.avi")
    slow = librosa.effects.time_stretch(y, rate=1 / 1.1)
    ta, tb, cost = _chroma_path(y, slow, sr)
    r = relative_tempo(ta, tb, window_s=6.0, cost=cost)
    assert r["reason"] == "" and len(r["ratio"]) > 10
    assert abs(np.median(r["ratio"]) - 1.1) < 0.05


def test_relative_tempo_refuses_two_different_recordings():
    """The dancer's music against the pianist's: nothing, not a plausible curve."""
    ya, sr = _load("pianist.avi")
    yb, _ = _load("dancer.avi")
    ta, tb, cost = _chroma_path(ya, yb, sr)
    r = relative_tempo(ta, tb, cost=cost)
    assert len(r["ratio"]) == 0 and "not the same music" in r["reason"]


def test_relative_tempo_is_one_for_identical_timing():
    ta = np.linspace(0, 60, 2000)
    r = relative_tempo(ta, ta + 3.0)
    assert np.allclose(r["ratio"], 1.0, atol=1e-6)


def test_cqt_puts_a_note_in_its_own_bin():
    sr = 22050
    t = np.arange(int(sr * 2)) / sr
    y = np.sin(2 * np.pi * 440.0 * t)          # A4 = MIDI 69
    c = cqt_rows(y, sr, midi_lo=40, midi_hi=80)
    peak = c["midi"][np.argmax(c["db"][:, c["db"].shape[1] // 2])]
    assert abs(peak - 69) < 0.2
    assert [60, "C4"] in c["ticks"]


def test_relative_loudness_is_relative_to_its_own_median():
    t = np.arange(1000) * 0.01
    db = np.r_[np.full(500, -30.0), np.full(500, -20.0)]
    r = relative_loudness(db, t, smooth_s=0.05)
    assert abs(np.nanmedian(r["rel_db"])) < 1e-6
    pc = phrase_contrast(r["rel_db"], t, [(0, 10)])
    assert abs(pc[0]["contrast_db"] - 10.0) < 0.5


def test_the_figure_draws_every_row_kind(tmp_path):
    sr = 22050
    y = np.sin(2 * np.pi * 220.0 * np.arange(sr * 3) / sr)
    c = cqt_rows(y, sr, 40, 70)
    rows = [dict(kind="cqt", label="pitch", height=2, **c, pitch=(c["times"], np.full(len(c["times"]), 57.0)),
                 boxes=[[0.5, 1.5, 57]]),
            dict(kind="points", label="cents", t=[1, 2], y=[5, -30], band=(-20, 20), limit=50, colour_by_sign=True),
            dict(kind="line", label="tempo", t=[0, 1, 2, 3], y=[1, 1.1, 0.9, 1], ref=1.0),
            dict(kind="band", label="motion", image=np.zeros((5, 30, 3), np.uint8), extent=(0, 3)),
            dict(kind="spec", label="tone", db=np.random.rand(20, 30), times=np.linspace(0, 3, 30),
                 freqs=np.geomspace(60, 5000, 20)),
            dict(kind="motiongram", label="motion", image=np.random.rand(80, 30), extent=(0, 3), crop=(0.2, 0.9),
                 tracks=[dict(t=[0, 1, 2, 3], x=[0.3, 0.4, 0.5, 0.4], colour="#d95f02", label="hand")],
                 ends=("left", "right"))]
    f = coherent_figure(rows, 0, 3, target_name=str(tmp_path / "c.png"))
    assert (tmp_path / "c.png").stat().st_size > 5000
    assert f.data["rows"] == ["pitch", "cents", "tempo", "motion", "tone", "motion"]


def test_a_motiongram_row_is_cropped_and_carries_its_tracks(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    coherent_figure([dict(kind="motiongram", label="m", image=np.random.rand(100, 50), extent=(0, 5), crop=(0.25, 0.75),
                          tracks=[dict(t=[0, 5], x=[0.3, 0.6], colour="r", label="head")])], 0, 5, ax_list=[ax])
    assert ax.get_ylim() == (0.25, 0.75)
    assert [l.get_label() for l in ax.get_lines()] == ["head"]
    plt.close(fig)
