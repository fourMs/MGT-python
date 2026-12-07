"""Every ffmpeg filter graph must end when the video ends.

A lavfi `color=` source never ends. Fed into a filter that takes its clock from that
source (`maskedmerge` takes it from its first input, the matte), the graph renders frames
forever, and `-shortest` does not stop it: `MgVideo.subtract()` hung on every run on a clip
without sound. Each call below runs in its own process group with a time limit, so a
regression fails the test instead of hanging the suite, and the ffmpeg it started is
stopped with it.
"""
import os
import signal
import subprocess
import sys
import textwrap

import pytest

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "musicalgestures", "examples")
LIMIT = 90  # seconds; each call takes a few seconds on a 1 s clip


def _clip(tmp_path, sound):
    """A 1 s cut of an example, with or without its sound."""
    src = os.path.join(EXAMPLES, "pianist.avi" if sound else "dancer.avi")
    out = str(tmp_path / ("clip_sound.avi" if sound else "clip_nosound.avi"))
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-t", "1", "-fps_mode", "cfr",
           "-c:v", "mjpeg", "-q:v", "3"] + ([] if sound else ["-an"]) + [out]
    subprocess.run(cmd, check=True)
    return out


def _finishes(code, tmp_path):
    """Run `code` in a fresh interpreter; fail if it is still running after LIMIT s."""
    proc = subprocess.Popen([sys.executable, "-c", textwrap.dedent(code)], cwd=tmp_path,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            start_new_session=True)
    try:
        out, _ = proc.communicate(timeout=LIMIT)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        pytest.fail(f"still running after {LIMIT} s: the filter graph does not end")
    assert proc.returncode == 0, out
    return out


def _frames(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                          "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", path],
                         capture_output=True, text=True, check=True).stdout
    return int(out.strip())


@pytest.mark.skipif(os.name == "nt", reason="process groups are POSIX")
@pytest.mark.parametrize("sound", [False, True])
@pytest.mark.parametrize("filtertype", [None, "regular", "binary", "blob"])
def test_subtract_ends_with_the_video(tmp_path, sound, filtertype):
    clip = _clip(tmp_path, sound)
    out = str(tmp_path / "subtracted.avi")
    _finishes(f"""
        import musicalgestures as mg
        mg.MgVideo({clip!r}).subtract(filtertype={filtertype!r}, target_name={out!r})
    """, tmp_path)
    assert abs(_frames(out) - _frames(clip)) <= 1


@pytest.mark.skipif(os.name == "nt", reason="process groups are POSIX")
@pytest.mark.parametrize("filtertype", ["regular", "binary"])
def test_motion_ffmpeg_helpers_end_with_the_video(tmp_path, filtertype):
    clip = _clip(tmp_path, sound=False)
    _finishes(f"""
        from musicalgestures._utils import motionvideo_ffmpeg, motiongrams_ffmpeg, threshold_ffmpeg
        from musicalgestures._cropvideo import find_motion_box_ffmpeg
        motionvideo_ffmpeg({clip!r}, filtertype={filtertype!r}, target_name='motion.avi')
        motiongrams_ffmpeg({clip!r}, filtertype={filtertype!r},
                           target_name_x='mgx.png', target_name_y='mgy.png')
        threshold_ffmpeg({clip!r}, target_name='thresh.avi', binary={filtertype == 'binary'})
        find_motion_box_ffmpeg({clip!r})
    """, tmp_path)
    assert abs(_frames(str(tmp_path / "motion.avi")) - _frames(clip)) <= 1
