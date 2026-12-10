"""The shape of the upper body at each moment, from pose landmarks.

`_effort` describes how a body moves (speed, smoothness, flow); this module describes the shape
it takes: how far the arms reach from the trunk, how high the hands are, how the head leans, how
the trunk and shoulders tilt, and how alike the two arms are. Each is a position or a posture,
measured per frame, and none is an expressive quality: an open, raised posture is not joy, and a
bowed head is not sadness. The names say what was measured.

Lengths are in shoulder widths: the median distance between the shoulders over the whole
recording, so that the values do not depend on how far the camera was, and so that a shoulder
line foreshortened when the body turns does not change the scale from frame to frame. Image
coordinates have y pointing down; here up is positive. Angles are in the image plane, so they are
relative to the camera, as the head angles of `_face` are.

Only landmarks of the upper body are used, so a seated musician whose legs are hidden or wrongly
placed gives the same values as a standing one.
"""
from __future__ import annotations

import numpy as np

__all__ = ["BODY_SHAPE_COLUMNS", "body_shape"]

#: Landmark indices of the two skeletons MGT reads: MediaPipe's 33 points and COCO's 17.
_INDEX = {
    33: dict(nose=0, ls=11, rs=12, le=13, re=14, lw=15, rw=16, lh=23, rh=24),
    17: dict(nose=0, ls=5, rs=6, le=7, re=8, lw=9, rw=10, lh=11, rh=12),
}

#: The columns of `body_shape()`, in order, after ``time_s``.
BODY_SHAPE_COLUMNS = ["arm_extent", "hand_height_left", "hand_height_right", "hand_spread",
                      "head_forward_x", "head_height", "trunk_tilt_deg", "shoulder_tilt_deg",
                      "arm_asymmetry", "shoulder_width"]


def body_shape(landmarks, times=None, fps: float | None = None):
    """Per-frame descriptors of the shape of the upper body.

    Columns, lengths in shoulder widths (see the module):

    - ``arm_extent``: mean distance of the two elbows and two wrists from the middle of the
      shoulders; larger when the arms reach out, smaller when they are held in.
    - ``hand_height_left``, ``hand_height_right``: height of each wrist above its shoulder
      (negative below it). Left and right are the body's own, as the pose model names them.
    - ``hand_spread``: distance between the two wrists.
    - ``head_forward_x``: sideways offset of the nose from the middle of the shoulders, positive
      towards the camera's right.
    - ``head_height``: height of the nose above the middle of the shoulders; it falls when the
      head bows or the shoulders rise towards it.
    - ``trunk_tilt_deg``: angle of the line from the middle of the hips to the middle of the
      shoulders, from vertical, positive leaning to the camera's right. NaN without hips.
    - ``shoulder_tilt_deg``: angle of the shoulder line from horizontal, positive when the
      body's left shoulder is higher.
    - ``arm_asymmetry``: distance between the left wrist and the right wrist mirrored across the
      body's midline, both relative to their shoulders; 0 when the arms mirror each other.
    - ``shoulder_width``: the distance between the shoulders in this frame, relative to its
      median. Well below 1, the body is turned away from the camera and the shoulder line is
      foreshortened; the tilts, ``arm_asymmetry`` and the left-right measures are then less
      reliable, and such frames can be left out with a threshold (0.5, say) on this column.

    Args:
        landmarks: Array of shape (frames, points, 2 or more) in pixels, from
            `extract_pose_landmarks()` (33 points) or a 17-point COCO model; the dict those
            functions return is accepted too. Missing points are NaN.
        times (optional): Time of each frame in seconds. Taken from the dict, or from `fps`,
            or the frame index when neither is given.
        fps (float, optional): Frame rate, used when `times` is not given.

    Returns:
        pandas.DataFrame: ``time_s`` and the columns of `BODY_SHAPE_COLUMNS`, one row per frame;
        NaN where a landmark it needs is missing. ``attrs['shoulder_width_px']`` holds the scale.

    Raises:
        ValueError: If the skeleton has neither 33 nor 17 points, or the shoulders are never
            found.
    """
    import pandas as pd

    if isinstance(landmarks, dict):
        if times is None:
            times = landmarks.get("time")
        landmarks = landmarks["landmarks"]
    lm = np.asarray(landmarks, float)
    if lm.ndim != 3 or lm.shape[1] not in _INDEX:
        raise ValueError(f"expected landmarks of shape (frames, 33 or 17, 2+), got {lm.shape}")
    ix = _INDEX[lm.shape[1]]
    p = {k: lm[:, i, :2] * np.array([1.0, -1.0]) for k, i in ix.items()}   # y up
    n = len(lm)
    if times is None:
        times = np.arange(n) / fps if fps else np.arange(n, dtype=float)
    times = np.asarray(times, float)

    shoulder_px = np.linalg.norm(p["ls"] - p["rs"], axis=1)
    if not np.isfinite(shoulder_px).any():
        raise ValueError("the shoulders are never found, so there is no scale")
    scale = float(np.nanmedian(shoulder_px))
    s = {k: v / scale for k, v in p.items()}
    mid = (s["ls"] + s["rs"]) / 2
    hips = (s["lh"] + s["rh"]) / 2

    def dist(a, b):
        return np.linalg.norm(a - b, axis=1)

    extent = np.mean([dist(s[k], mid) for k in ("le", "re", "lw", "rw")], axis=0)
    trunk = mid - hips
    shoulder_line = s["ls"] - s["rs"]
    # mirror the right wrist across the midline: the body's own left-right axis is the shoulder
    # line, so relative positions are taken in that frame before comparing
    axis = shoulder_line / np.linalg.norm(shoulder_line, axis=1, keepdims=True)
    up = np.column_stack([-axis[:, 1], axis[:, 0]])
    rel_l, rel_r = s["lw"] - s["ls"], s["rw"] - s["rs"]
    l_side, r_side = (rel_l * axis).sum(1), (rel_r * axis).sum(1)
    l_up, r_up = (rel_l * up).sum(1), (rel_r * up).sum(1)
    asym = np.hypot(l_side + r_side, l_up - r_up)

    with np.errstate(invalid="ignore"):
        out = pd.DataFrame({
            "time_s": times[:n],
            "arm_extent": extent,
            "hand_height_left": s["lw"][:, 1] - s["ls"][:, 1],
            "hand_height_right": s["rw"][:, 1] - s["rs"][:, 1],
            "hand_spread": dist(s["lw"], s["rw"]),
            "head_forward_x": s["nose"][:, 0] - mid[:, 0],
            "head_height": s["nose"][:, 1] - mid[:, 1],
            "trunk_tilt_deg": np.degrees(np.arctan2(trunk[:, 0], trunk[:, 1])),
            "shoulder_tilt_deg": np.degrees(np.arctan2(shoulder_line[:, 1], np.abs(shoulder_line[:, 0]))),
            "arm_asymmetry": asym,
            "shoulder_width": shoulder_px / scale,
        })
    out.attrs["shoulder_width_px"] = scale
    return out
