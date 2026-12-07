"""The colour bar of an audio SSM matches the matrix drawn and is labelled as similarity.

The spectrogram SSM was drawn in dB under a dB colour bar, though it is a dot product of
normalised feature vectors; the chromagram SSM was auto-scaled under a colour bar fixed
at 0 to 1 that belonged to no image.
"""
import subprocess

import numpy as np
import pytest

import musicalgestures as mg


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("ssm") / "pianist5.wav")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mg.examples.pianist, "-t", "5",
                    "-vn", "-acodec", "pcm_s16le", path], check=True)
    return path


def _ssm_axes(fig):
    return next(ax for ax in fig.axes
                if ax.get_xlabel().startswith("Time") and ax.get_ylabel().startswith("Time"))


@pytest.mark.parametrize("features", ["spectrogram", "chromagram", "tempogram"])
def test_colour_bar_matches_the_ssm(clip, tmp_path, features):
    audio = mg.MgAudio(clip)
    audio.ssm(features=features, target_name=str(tmp_path / f"{features}.png"))
    fig = audio.ssm_figure.figure
    data = np.asarray(audio.ssm_figure.data)
    image = _ssm_axes(fig).images[0]
    assert np.allclose(np.asarray(image.get_array()), data)   # the matrix itself, not dB
    bar = image.colorbar
    assert bar is not None                                    # the bar belongs to this image
    vmin, vmax = image.get_clim()
    assert vmin <= data.min() + 1e-6 and vmax >= data.max() - 1e-6
    assert "similarity" in bar.ax.get_ylabel().lower()
    assert "dB" not in "".join(t.get_text() for t in bar.ax.get_yticklabels())


def test_motiongram_ssm_colour_bar(tmp_path):
    """The video SSMs bind their colour bar to the matrix too."""
    import matplotlib.pyplot as plt
    clip = str(tmp_path / "dancer2.avi")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mg.examples.dance, "-t", "2",
                    "-an", "-q:v", "3", clip], check=True)
    seen = []
    original = plt.savefig

    def spy(*args, **kwargs):
        fig = plt.gcf()
        image = _ssm_axes(fig).images[0]
        seen.append((image.colorbar, image.get_clim(), np.asarray(image.get_array()).max()))
        return original(*args, **kwargs)

    plt.savefig = spy
    try:
        mg.MgVideo(clip).ssm(features="motiongrams")
    finally:
        plt.savefig = original
    assert len(seen) == 2
    for bar, (vmin, vmax), top in seen:
        assert bar is not None and "similarity" in bar.ax.get_ylabel().lower()
        assert vmin == 0 and np.isclose(vmax, top)
