"""MaskTrack storage, holding checks, motion inside masks, and MgVideo.motion(mask=).

SAM 2 itself is not run here (it needs a GPU and a checkpoint download); the masks are drawn by
hand over a synthetic video in which two squares move, one fast and one still, so the expected
answer is known.
"""
import subprocess

import numpy as np
import pytest

import musicalgestures as mg
from musicalgestures._masks import MaskTrack, mask_holding, mask_motion

W, H, FPS, SECS = 160, 96, 25, 4


@pytest.fixture(scope="module")
def two_squares(tmp_path_factory):
    """Left square jumps between two places every frame; right square stands still."""
    path = tmp_path_factory.mktemp("masks") / "two.avi"
    frames = []
    for n in range(FPS * SECS):
        f = np.zeros((H, W, 3), np.uint8)
        x = 10 if n % 2 else 30
        f[30:60, x:x + 20] = 255          # moving, inside the left half
        f[30:60, 110:130] = 255           # still, inside the right half
        frames.append(f)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-c:v", "ffv1", str(path)]
    subprocess.run(cmd, input=np.stack(frames).tobytes(), check=True)
    return path


def halves(samples=8, fps=2.0, grid=4):
    """A track with object 0 the left half of the frame and object 1 the right half."""
    h, w = H // grid, W // grid
    m = np.zeros((samples, 2, h, w), bool)
    m[:, 0, :, : w // 2] = True
    m[:, 1, :, w // 2:] = True
    boxes = np.array([[0, 0, 0.5, 1], [0.5, 0, 1, 1]], float)
    return MaskTrack(masks=m, fps=fps, boxes=boxes, grid=grid)


def test_save_load_roundtrip(tmp_path):
    t = halves()
    t.masks[3, 1, 2, 5] = False
    t.source = "x.mp4"
    u = MaskTrack.load(t.save(tmp_path / "t.npz"))
    assert np.array_equal(u.masks, t.masks)
    assert (u.fps, u.grid, u.source) == (t.fps, t.grid, "x.mp4")
    assert np.allclose(u.boxes, t.boxes)


def test_at_scales_and_picks_nearest_sample():
    t = halves(samples=4)
    t.masks[2, 0] = False                       # object 0 lost at sample 2 (1.0 s)
    assert t.at(0.9, 0, H, W).sum() == 0        # nearest sample to 0.9 s is 1.0 s
    m = t.at(0.0, 0, H, W)
    assert m.shape == (H, W) and m[:, : W // 2].all() and not m[:, W // 2:].any()
    assert t.index(-5) == 0 and t.index(99) == 3


def test_centroid_and_overlap():
    t = halves(samples=2)
    cx, cy = t.centroid()
    assert np.allclose(cx[0], [0.25, 0.75]) and np.allclose(cy[0], [0.5, 0.5])
    assert np.allclose(t.overlap()[0], 0)
    t.masks[1, 1] = t.masks[1, 0]               # object 1 takes object 0's region
    assert t.overlap()[1, 0, 1] == 1


def test_holding_flags_each_failure():
    t = halves(samples=10)
    t.masks[2, 0] = False                                   # lost
    t.masks[5, 1] = t.masks[5, 0]                           # merged with object 0 (and a jump)
    t.masks[8, 0] = False
    t.masks[8, 0, :2, :2] = True                            # drifted to a corner
    h = mask_holding(t)
    assert h["lost"][0] == pytest.approx(0.1) and h["lost"][1] == 0
    assert h["merged"][0] == pytest.approx(0.1) and h["merged"][1] == pytest.approx(0.1)
    assert h["drift"][0] == pytest.approx(0.1)
    assert h["jumps"][1] >= 1
    assert h["longest_clean_s"][1] < 10 / t.fps
    clean = halves(samples=10)
    assert mask_holding(clean)["longest_clean_s"].tolist() == [5.0, 5.0]


def test_mask_motion_separates_the_objects(two_squares):
    t = halves(samples=SECS * 2)
    r = mask_motion(two_squares, t, fps=FPS, width=W)
    assert r["motion"].shape == (FPS * SECS - 1, 2)
    left, right = np.nanmean(r["motion"], axis=0)
    assert left > 20 and right < 0.5
    # the whole frame sees the left square's motion diluted by the area that does not move
    assert np.nanmean(r["whole"]) == pytest.approx(left / 2, rel=0.05)


def test_motion_with_mask_keeps_one_object(two_squares, tmp_path):
    t = halves(samples=SECS * 2)
    t.source = str(two_squares)
    v = mg.MgVideo(str(two_squares))
    kw = dict(save_plot=False, save_motiongrams=False, save_video=False, data_format="csv", normalize=False)
    v.motion(target_name_data=str(tmp_path / "left.csv"), mask=t, mask_object=0, **kw)
    v.motion(target_name_data=str(tmp_path / "right.csv"), mask=t, mask_object=1, **kw)
    v.motion(target_name_data=str(tmp_path / "all.csv"), **kw)
    import pandas as pd
    q = {k: pd.read_csv(tmp_path / f"{k}.csv")["QomRaw"].sum() for k in ("left", "right", "all")}
    assert q["right"] == 0
    assert q["left"] == pytest.approx(q["all"], rel=0.01)


def test_motion_rejects_a_missing_object(two_squares):
    with pytest.raises(ValueError):
        mg.MgVideo(str(two_squares)).motion(mask=halves(), mask_object=5, save_plot=False,
                                            save_motiongrams=False, save_video=False, save_data=False)


def test_track_masks_explains_a_missing_sam2(monkeypatch, two_squares):
    import builtins
    real = builtins.__import__

    def fake(name, *a, **k):
        if name.startswith("sam2"):
            raise ImportError(name)
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(ImportError, match="facebookresearch/sam2"):
        mg.track_masks(two_squares)
