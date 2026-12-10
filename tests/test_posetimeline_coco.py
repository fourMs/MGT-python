"""The timeline views take the 17-point COCO skeleton that YOLO and RTMPose emit."""
import numpy as np
import pytest

from musicalgestures._posetimeline import pose_timeline, pose_timeline_data


def _coco(frames=40):
    rng = np.random.default_rng(0)
    base = np.array([[50, 10], [48, 8], [52, 8], [45, 9], [55, 9], [40, 25], [60, 25],
                     [35, 40], [65, 40], [33, 55], [67, 55], [44, 60], [56, 60],
                     [44, 80], [56, 80], [44, 100], [56, 100]], float)
    xy = base[None] + rng.normal(0, 0.5, (frames, 17, 2))
    return np.concatenate([xy, np.ones((frames, 17, 1))], axis=2)


def test_data_uses_coco_hips():
    d = pose_timeline_data(_coco())
    assert np.isfinite(np.asarray(d["path"])).all()


@pytest.mark.parametrize("view", ["marey", "strip", "room", "bands"])
def test_views_draw_coco(view):
    lm = _coco()
    fig = pose_timeline(lm, view=view, times=np.arange(len(lm)) / 30, width=100, height=110,
                        n_samples=4)
    assert fig is not None
