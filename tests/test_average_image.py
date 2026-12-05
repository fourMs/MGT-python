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


def _blob_video(path, n=60, w=96, h=64):
    """A bright square sliding left to right over a dark textured room, then resting at the right."""
    rng = np.random.default_rng(0)
    room = (rng.integers(20, 60, (h, w, 3))).astype(np.uint8)
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (w, h))
    xs = []
    for i in range(n):
        f = room.copy()
        x = min(10 + i * 2, 70)                    # moves for 30 frames, then rests at x = 70
        f[24:40, x:x + 14] = 230
        xs.append(x + 7)
        vw.write(f)
    vw.release()
    return xs


def test_the_typical_frame_is_a_real_frame_and_the_occupancy_encloses_the_path(tmp_path):
    from musicalgestures._frameaverage import draw_typical, typical_frame, _sample_frames
    f = str(tmp_path / "blob.avi")
    xs = _blob_video(f)
    r = typical_frame(f, width=96, n_frames=60, segmenter="plate")
    frames, _ = _sample_frames(f, None, None, 96, 60, None)
    assert any(np.array_equal(r["image"], g) for g in frames)     # the medoid is one of the frames
    # the blob rests at the right for half the time: the typical frame shows it there
    assert r["image"][28:36, 72:82].mean() > 150
    occ = r["occupancy"]
    assert occ.shape == (64, 96)
    for cx in xs[::5]:                                             # the path lies inside the 5% contour
        assert occ[32, cx] >= 0.0167 - 1e-9 or cx > 70
    assert occ[32, 2] == 0                                          # the blob never reached the far left
    assert occ[32, 77] > occ[32, 30]                                # the resting place is the core
    for style in ("contours", "heat"):
        img = draw_typical(r, style=style)
        assert img.shape == (64, 96, 3) and img.dtype == np.uint8


def test_the_motion_layer_finds_a_held_rod_outside_a_still_body_and_ignores_slow_light(tmp_path):
    from musicalgestures._frameaverage import draw_typical, typical_frame
    w, h, n = 96, 64, 80
    rng = np.random.default_rng(1)
    room = rng.integers(20, 60, (h, w, 3)).astype(np.uint8)
    f = str(tmp_path / "rod.avi")
    vw = cv2.VideoWriter(f, cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (w, h))
    for i in range(n):
        fr = room.copy()
        fr[16:56, 60:76] = 220                            # the body, still
        x = 10 + int(20 * (1 + np.sin(i * 0.9)))           # the rod's end slides between 10 and 50
        fr[30:33, x:60] = 180
        vw.write(fr)
    vw.release()
    body = np.zeros((h, w), np.uint8); body[16:56, 60:76] = 1
    r = typical_frame(f, width=w, n_frames=40, segmenter=lambda rgb: body, motion_step=0.1)
    mo = r["motion_occupancy"]
    assert r["occupancy"][36, 68] == 1.0                   # the body is always there
    assert mo[31, 20:50].mean() > 0.1                       # the rod's reach is in the motion layer
    assert mo[16:56, 60:76].max() == 0                      # never inside the body
    assert mo[5:12, :].max() == 0                           # the room above is empty
    assert draw_typical(r).shape == (h, w, 3)
    # control: a still room whose light brightens slowly leaves the motion layer empty
    g = str(tmp_path / "light.avi")
    vw = cv2.VideoWriter(g, cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (w, h))
    for i in range(n):
        vw.write(np.clip(room.astype(int) + i // 2, 0, 255).astype(np.uint8))
    vw.release()
    c = typical_frame(g, width=w, n_frames=40, segmenter="none", motion_step=0.1)
    assert c["motion_occupancy"].mean() < 0.01
