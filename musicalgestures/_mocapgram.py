"""Mocapgrams from pose keypoints: each keypoint a row, time along, position as colour.

A mocapgram is to motion capture what a motiongram is to video: the whole recording in one
picture. The classic one (micromotion's `mocapgram`) centres each marker on its own median place
and draws its three coordinates as red, green and blue on one scale, so mid-grey is the marker
at rest and a colour is a direction. `pose_mocapgram` feeds it pose keypoints (MediaPipe's world
landmarks, in metres about the hips) and adds a second variant for a single camera:

- `'rgb'`: the classic, x, y and z of each keypoint as red, green and blue about its own
  centre, through micromotion;
- `'depth'`: depth over time as the brightness of each row, and the keypoint's place in the
  image plane, its direction from the body's centre, as the hue (with a small colour key). A
  single camera sees the image plane well and depth poorly; this variant keeps the depth in
  view without letting it set the colours.

MediaPipe's z is an estimate from one camera, relative and noisy, not a measurement; a
mocapgram of it shows where the estimate moved, which is a hint about depth and not a record.
"""
from __future__ import annotations

import numpy as np

__all__ = ["pose_mocapgram", "hue_key"]


def _bin(x, t, bin_s):
    """Mean of each column of `bin_s` seconds; x is (F, ...)."""
    edges = np.arange(t[0], t[-1] + bin_s, bin_s)
    idx = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, len(edges) - 2)
    out = np.full((len(edges) - 1,) + x.shape[1:], np.nan)
    for i in range(len(edges) - 1):
        m = idx == i
        if m.any():
            with np.errstate(all="ignore"):
                out[i] = np.nanmean(x[m], axis=0)
    return out, edges[:-1] + bin_s / 2


def hue_key(n: int = 64):
    """The colour key of the `'depth'` variant: hue by direction in the image plane, from the
    centre (white) outwards. Returns an RGB image `(n, n, 3)` (y up)."""
    import matplotlib.colors as mc
    yy, xx = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]
    r = np.clip(np.hypot(xx, yy), 0, 1)
    h = (np.arctan2(yy, xx) / (2 * np.pi)) % 1.0
    img = mc.hsv_to_rgb(np.stack([h, r, np.ones_like(r)], axis=-1))
    img[np.hypot(xx, yy) > 1] = 1.0
    return img[::-1]


def pose_mocapgram(world, times, points=None, names=None, variant: str = "rgb", bin_s: float = 0.25,
                   scale: float | None = None, centre_points=None, depth_axis: int = 2) -> dict:
    """A mocapgram of pose keypoints.

    Args:
        world (np.ndarray): `(F, K, 3)` keypoint positions in one unit on all three axes, such
            as MediaPipe's world landmarks (metres about the hips); NaN where missing.
        times (np.ndarray): `(F,)` seconds.
        points (list, optional): Keypoint indices, one row each, top to bottom. Defaults to all.
        names (list, optional): Their names, for the row labels.
        variant (str): `'rgb'` (x, y, z as red, green, blue, through micromotion) or `'depth'`
            (depth as brightness, image-plane direction as hue). No default other than these;
            an unknown variant is an error.
        bin_s (float): Seconds per column. Defaults to 0.25, for minutes of playing; use 1 s for
            an hour.
        scale (float, optional): Distance drawn as full colour. Defaults to micromotion's choice
            for `'rgb'` and to the 95th percentile of the image-plane distance from the centre for
            `'depth'`. Returned.
        centre_points (list, optional): Keypoints whose mean is the body's centre for the hue of
            `'depth'`. Defaults to all chosen points.
        depth_axis (int): Which axis is depth. Defaults to 2 (z).

    Returns:
        dict: `image` `(rows, columns, 3)` in 0 to 1 (NaN where missing), `times` (column
        centres), `names`, `scale`, `variant`, and for `'depth'` the `depth_range` mapped to
        dark and bright.
    """
    W = np.asarray(world, float)
    t = np.asarray(times, float)
    idx = list(range(W.shape[1])) if points is None else list(points)
    labels = list(names) if names is not None else [str(i) for i in idx]
    fs = 1.0 / float(np.median(np.diff(t)))
    if variant == "rgb":
        import micromotion as mm
        g = mm.mocapgram([W[:, i, :] for i in idx], fs, bin_s=bin_s, scale=scale, vertical=1)
        cols = g["image"].shape[1]
        return dict(image=g["image"], times=t[0] + (np.arange(cols) + 0.5) * bin_s, names=labels,
                    scale=g["scale"], variant="rgb")
    if variant != "depth":
        raise ValueError(f"variant must be 'rgb' or 'depth', not {variant!r}")
    import matplotlib.colors as mc
    B, tc = _bin(W[:, idx, :], t, bin_s)                   # (C, P, 3)
    plane = [a for a in range(3) if a != depth_axis]
    cidx = list(range(len(idx))) if centre_points is None else [idx.index(c) for c in centre_points]
    with np.errstate(all="ignore"):
        centre = np.nanmean(B[:, cidx, :], axis=1, keepdims=True)
    off = B[:, :, plane] - centre[:, :, plane]             # (C, P, 2)
    dist = np.hypot(off[..., 0], off[..., 1])
    sc = float(scale) if scale else float(np.nanpercentile(dist, 95)) or 1.0
    hue = (np.arctan2(-off[..., 1], off[..., 0]) / (2 * np.pi)) % 1.0     # image y points down
    sat = np.clip(dist / sc, 0, 1)
    d = B[..., depth_axis]
    lo, hi = np.nanpercentile(d, 2), np.nanpercentile(d, 98)
    val = 0.25 + 0.75 * np.clip((hi - d) / max(hi - lo, 1e-9), 0, 1)   # nearer the camera is brighter
    hsv = np.stack([hue, sat, val], axis=-1)
    rgb = mc.hsv_to_rgb(np.nan_to_num(hsv))
    rgb[~np.isfinite(hsv).all(axis=-1)] = np.nan
    return dict(image=np.transpose(rgb, (1, 0, 2)), times=tc, names=labels, scale=sc, variant="depth",
                depth_range=(float(lo), float(hi)))
