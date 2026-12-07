"""`MgVideo.show(key=...)` finds the motiongrams and videograms a video has rendered.

The keys looked up `motiongram_horizontal_image` and `videogram_vertical_image` in the
instance dictionary, where only `*_x_image` and `*_y_image` are stored (the orientation
names are class-level aliases), so every orientation key raised FileNotFoundError.
The x-gram keeps horizontal position and is the vertical picture (`_mgv`, `_vgv`); the
y-gram keeps vertical position and is the horizontal picture (`_mgh`, `_vgh`).
"""
import os
import subprocess

import pytest

import musicalgestures as mg
import musicalgestures._show as show_module


@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("show")
    clip = str(tmp / "clip.avi")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mg.examples.dance, "-t", "1",
                    "-an", "-q:v", "3", clip], check=True)
    mv = mg.MgVideo(clip)
    mv.motiongrams()
    mv.videograms()
    return mv


@pytest.fixture
def shown(monkeypatch):
    commands = []
    monkeypatch.setattr(show_module, "show_in_new_process", commands.append)
    monkeypatch.setattr(mg._utils, "in_ipynb", lambda: False)
    monkeypatch.setattr(mg._utils, "in_colab", lambda: False)
    return commands


@pytest.mark.parametrize("key, suffix", [
    ("horizontal", "_mgh.png"), ("mgh", "_mgh.png"), ("mgy", "_mgh.png"),
    ("vertical", "_mgv.png"), ("mgv", "_mgv.png"), ("mgx", "_mgv.png"),
    ("vgh", "_vgh.png"), ("vgy", "_vgh.png"), ("vgv", "_vgv.png"), ("vgx", "_vgv.png"),
])
def test_orientation_keys_show_the_rendered_picture(rendered, shown, key, suffix):
    rendered.show(key=key)
    assert len(shown) == 1
    path = shown[0].split()[1]
    assert path.endswith(suffix) and os.path.isfile(path)
