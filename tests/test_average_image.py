"""The average image of a stretch of video: the mean of evenly sampled frames."""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from musicalgestures._frameaverage import average_image


def test_the_average_of_a_dark_and_a_bright_half_is_mid_grey(tmp_path):
    f = str(tmp_path / "v.avi")
    vw = cv2.VideoWriter(f, cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    for i in range(40):
        vw.write(np.full((48, 64, 3), 40 if i < 20 else 200, np.uint8))
    vw.release()
    img = average_image(f, width=64, n_frames=20)
    assert img.shape == (48, 64, 3)
    assert abs(float(img.mean()) - 120) < 12
    late = average_image(f, start=2.5, end=4.0, width=64, n_frames=10)
    assert float(late.mean()) > 180                # only the bright half


def test_an_empty_stretch_is_an_error(tmp_path):
    f = str(tmp_path / "v.avi")
    vw = cv2.VideoWriter(f, cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    for i in range(10):
        vw.write(np.zeros((48, 64, 3), np.uint8))
    vw.release()
    with pytest.raises(ValueError):
        average_image(f, start=50, end=60, width=64)
