"""`warp_audiomotion_beats()` runs end to end and leaves nothing beside its inputs.

It crashed on librosa 0.11 (`onset_strength` takes the signal only as `y=`), then reopened
the video as `<name>.avi` whatever its container, wrote `_temp.avi` and an extended .wav
beside the inputs, and ran ffmpeg through an unquoted shell string without `-y`.
"""
import os
import shutil
import subprocess

import pytest

import musicalgestures as mg


def _inputs(tmp_path, container):
    """A 6 s cut of the dancer in `container`, and the pianist's sound, in their own folder."""
    src = tmp_path / "in"
    src.mkdir()
    video = src / f"dancer clip{container}"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mg.examples.dance, "-t", "6",
                    "-an", "-q:v", "3", str(video)], check=True)
    audio = src / "pianist sound.wav"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mg.examples.pianist, "-t", "8",
                    "-vn", "-acodec", "pcm_s16le", str(audio)], check=True)
    return str(video), str(audio)


@pytest.mark.parametrize("container", [".avi", ".mp4"])
def test_warp_runs_and_writes_only_its_target(tmp_path, container):
    video, audio = _inputs(tmp_path, container)
    before = sorted(os.listdir(tmp_path / "in"))
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    target = str(out_dir / "warped.avi")
    # A stale file at the target must be overwritten, not stop ffmpeg at a prompt.
    shutil.copy(audio, target)

    result = mg.MgVideo(video).warp_audiomotion_beats(audio, target_name=target)

    assert result.filename == target
    assert sorted(os.listdir(tmp_path / "in")) == before
    assert os.listdir(out_dir) == ["warped.avi"]
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type",
                            "-of", "csv=p=0", target], capture_output=True, text=True).stdout
    assert "video" in probe and "audio" in probe
    assert result.length > 1
