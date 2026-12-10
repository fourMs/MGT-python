"""body_shape() on a synthetic upper body, in image pixels (y down)."""
import numpy as np
import pytest

from musicalgestures._bodyshape import BODY_SHAPE_COLUMNS, body_shape


def _skeleton(n=3, arms="down", points=33, scale=100.0):
    """Shoulders 1 shoulder width apart at y=0, hips 1.5 below, nose 0.8 above; the body's left is
    on the camera's right, as in a frontal view."""
    ix = dict(nose=0, ls=11, rs=12, le=13, re=14, lw=15, rw=16, lh=23, rh=24) if points == 33 else \
        dict(nose=0, ls=5, rs=6, le=7, re=8, lw=9, rw=10, lh=11, rh=12)
    pos = dict(nose=(0, -0.8), ls=(0.5, 0), rs=(-0.5, 0), lh=(0.3, 1.5), rh=(-0.3, 1.5))
    if arms == "down":
        pos.update(le=(0.6, 0.7), re=(-0.6, 0.7), lw=(0.6, 1.4), rw=(-0.6, 1.4))
    elif arms == "out":
        pos.update(le=(1.2, 0), re=(-1.2, 0), lw=(1.9, 0), rw=(-1.9, 0))
    elif arms == "one up":
        pos.update(le=(0.6, -0.7), re=(-0.6, 0.7), lw=(0.6, -1.4), rw=(-0.6, 1.4))
    lm = np.full((n, points, 3), np.nan)
    for k, (x, y) in pos.items():
        lm[:, ix[k], :2] = (300 + scale * x, 200 + scale * y)
    return lm


def test_columns_and_scale():
    d = body_shape(_skeleton(), fps=25)
    assert list(d.columns) == ["time_s"] + BODY_SHAPE_COLUMNS
    assert d.attrs["shoulder_width_px"] == pytest.approx(100)
    assert d.shoulder_width.tolist() == pytest.approx([1, 1, 1])
    assert d.time_s.tolist() == pytest.approx([0, 0.04, 0.08])


def test_values_do_not_depend_on_camera_distance():
    near, far = body_shape(_skeleton(scale=200)), body_shape(_skeleton(scale=50))
    np.testing.assert_allclose(near[BODY_SHAPE_COLUMNS], far[BODY_SHAPE_COLUMNS], atol=1e-9)


def test_arms_out_are_more_extended_and_symmetric():
    down, out = body_shape(_skeleton(arms="down")), body_shape(_skeleton(arms="out"))
    assert out.arm_extent[0] > down.arm_extent[0] + 0.3
    assert out.hand_height_left[0] == pytest.approx(0) and down.hand_height_left[0] == pytest.approx(-1.4)
    assert out.arm_asymmetry[0] == pytest.approx(0, abs=1e-9)
    assert down.arm_asymmetry[0] == pytest.approx(0, abs=1e-9)
    assert down.head_height[0] == pytest.approx(0.8) and down.head_forward_x[0] == pytest.approx(0)
    assert down.trunk_tilt_deg[0] == pytest.approx(0) and down.shoulder_tilt_deg[0] == pytest.approx(0)


def test_one_raised_arm_is_asymmetric_and_high():
    d = body_shape(_skeleton(arms="one up"))
    assert d.hand_height_left[0] == pytest.approx(1.4) and d.hand_height_right[0] == pytest.approx(-1.4)
    assert d.arm_asymmetry[0] == pytest.approx(2.8)


def test_tilts_have_the_documented_sign():
    lm = _skeleton()
    lm[:, 11, 1] -= 20                                     # the body's left shoulder up
    assert body_shape(lm).shoulder_tilt_deg[0] > 0
    lm = _skeleton()
    lm[:, [0, 11, 12], 0] += 50                            # upper body shifted to the camera's right
    assert body_shape(lm).trunk_tilt_deg[0] > 0


def test_coco_skeleton_and_missing_hips():
    lm = _skeleton(points=17)
    lm[:, [11, 12]] = np.nan
    d = body_shape(lm)
    assert np.isnan(d.trunk_tilt_deg).all() and np.isfinite(d.arm_extent).all()


def test_no_shoulders_is_an_error():
    with pytest.raises(ValueError):
        body_shape(np.full((4, 33, 3), np.nan))
    with pytest.raises(ValueError):
        body_shape(np.zeros((4, 21, 3)))
