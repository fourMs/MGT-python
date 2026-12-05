"""Trimming a recording to the performance: only the two ends are cut.

An audition video must be one unedited take, so a trim may remove what comes before the
playing and after it, and nothing else. The rules: keep a lead before the first note and a
tail after the last, never keep speech at either end, and for a cut without re-encoding,
start on a keyframe.
"""
import numpy as np
import pytest

from musicalgestures._trim import performance_cut, trim_to_performance


def test_lead_and_tail_around_the_playing():
    c = performance_cut([(10.0, 12.0), (20.0, 30.0)], duration=60.0, lead=2.0, tail=3.0)
    assert c["cut_start_s"] == 8.0 and c["cut_end_s"] == 33.0


def test_the_start_snaps_to_the_last_keyframe_before_the_lead():
    c = performance_cut([(10.0, 30.0)], 60.0, keyframes=[0, 4, 7.5, 9, 11], lead=2.0)
    assert c["cut_start_s"] == 7.5


def test_speech_before_is_never_kept():
    """The lead gives way to speech: the cut starts after the last word."""
    c = performance_cut([(10.0, 30.0)], 60.0, avoid=[(2.0, 9.0)], lead=2.0)
    assert c["cut_start_s"] == 9.0


def test_no_keyframe_after_the_speech_is_an_error_not_a_cut_into_it():
    with pytest.raises(ValueError):
        performance_cut([(10.0, 30.0)], 60.0, avoid=[(2.0, 8.5)], keyframes=[0, 4, 8], lead=1.0)


def test_speech_after_ends_the_cut_before_it():
    c = performance_cut([(10.0, 30.0)], 60.0, avoid=[(31.0, 35.0)], tail=3.0)
    assert c["cut_end_s"] == 31.0


def test_the_end_never_passes_the_recording():
    c = performance_cut([(10.0, 59.0)], 60.0, tail=3.0)
    assert c["cut_end_s"] == 60.0


def test_nothing_performed_is_an_error():
    with pytest.raises(ValueError):
        performance_cut([], 60.0)


def test_the_source_is_never_the_output(tmp_path):
    f = tmp_path / "a.mp4"
    f.write_bytes(b"")
    with pytest.raises(ValueError):
        trim_to_performance(f, f, [(1, 2)])


def test_a_stream_copy_of_a_real_video(tmp_path):
    cv2 = pytest.importorskip("cv2")
    src = tmp_path / "src.avi"
    vw = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    for i in range(100):
        vw.write(np.full((48, 64, 3), i * 2, np.uint8))
    vw.release()
    out = tmp_path / "out.avi"
    c = trim_to_performance(src, out, [(3.0, 6.0)], lead=1.0, tail=1.0)
    assert out.exists() and (tmp_path / "out_trim.json").exists()
    assert c["cut_start_s"] <= 2.0 and c["cut_end_s"] == 7.0


def test_playing_from_the_first_frame_keeps_the_start():
    c = performance_cut([(0.4, 30.0)], 60.0, keyframes=[0.0, 1.0, 2.0], lead=2.0)
    assert c["cut_start_s"] == 0.0
