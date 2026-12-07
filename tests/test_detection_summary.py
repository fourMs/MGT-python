"""The pose extractors' summary line does not round a miss away.

`extract_pose_landmarks` printed "pose detected in 100% of frames" when the rate was 99.6%.
"""
from musicalgestures._posetools import detection_summary


def test_a_miss_is_never_rounded_to_all_frames():
    text = detection_summary(0.996, 500)
    assert "100%" not in text and "99.6%" in text and "2 of 500 frames missing" in text


def test_every_frame():
    assert detection_summary(1.0, 500) == "in all 500 frames"


def test_no_frames():
    assert detection_summary(0.0, 0) == "in no frames (the video has none)"
