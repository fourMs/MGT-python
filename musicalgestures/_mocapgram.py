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

__all__ = ["pose_mocapgram", "hue_key", "marker_heights", "marker_velocity"]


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
        # micromotion puts round(bin_s * fs) samples in a column, so a column is that many
        # frame periods long, not bin_s: at 15 fps and 0.25 s it is 4 frames, 0.267 s
        col_s = max(1, int(round(bin_s * fs))) / fs
        return dict(image=g["image"], times=t[0] + (np.arange(cols) + 0.5) * col_s, names=labels,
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


def _thr(min_score, label):
    """A visibility threshold: one for all markers, or per marker label (`'default'` for the rest)."""
    if isinstance(min_score, dict):
        return float(min_score.get(label, min_score.get("default", 0.5)))
    return float(min_score)


def marker_heights(xy, score, times, groups: dict, ref=None, torso=None, min_score=0.5,
                   smooth_s: float = 0.0, frame=None) -> dict:
    """Height of chosen keypoints over time, in torso lengths above a body reference.

    The use of vertical space: how high the hands, the head or the instrument are held, and
    when they rise and fall. Image y points down, so it is flipped: up is up.

    Args:
        xy (np.ndarray): `(F, K, 2)` image positions in pixels.
        score (np.ndarray): `(F, K)` visibility or confidence.
        times (np.ndarray): `(F,)` seconds.
        groups (dict): label to a list of keypoint indices; the mean of the group's visible
            points is the marker (a group is missing where none of its points is visible).
        ref (list, optional): Indices whose mean is height zero (the hips). Defaults to the
            first group's points.
        torso (tuple, optional): Two lists of indices, upper and lower (shoulders and hips),
            whose median distance is the unit. Defaults to the pixel height of the image.
        min_score (float or dict): Frames below this are gaps, never interpolated across; a dict
            gives one per marker label (a half-hidden far knee needs a lower one), with
            `'default'` for the rest. Defaults to 0.5.
        smooth_s (float): Moving median in seconds. Defaults to 0 (none).
        frame (tuple, optional): `(width, height)` of the image; points outside it are gaps,
            since a pose model places points it cannot see (feet below the frame) with a fair
            confidence. Defaults to None, no check.

    Returns:
        dict: `t`, `heights` (label to array, NaN in gaps), `missing_pct` (label to the share of
        frames without the marker), and `unit_px` (the torso length in pixels).
    """
    X = np.asarray(xy, float)
    S = np.asarray(score, float)
    t = np.asarray(times, float)

    def mean_of(idx, thr=None):
        thr = _thr(min_score, None) if thr is None else thr
        p = X[:, idx, :].copy()
        p[S[:, idx] < thr] = np.nan
        if frame is not None:
            # a model places points it cannot see, below the frame among them; those are gaps
            out_ = (p[..., 0] < 0) | (p[..., 0] >= frame[0]) | (p[..., 1] < 0) | (p[..., 1] >= frame[1])
            p[out_] = np.nan
        with np.errstate(all="ignore"):
            return np.nanmean(p, axis=1)
    labels = list(groups)
    ref_idx = ref if ref is not None else groups[labels[0]]
    r = mean_of(ref_idx)[:, 1]
    if torso is not None:
        up, lo = mean_of(torso[0]), mean_of(torso[1])
        unit = float(np.nanmedian(np.linalg.norm(up - lo, axis=1)))
    else:
        unit = float(np.nanmax(X[..., 1]) - np.nanmin(X[..., 1]))
    # the reference itself, smoothed over a second, so its own jitter does not move every line
    fs = 1.0 / float(np.median(np.diff(t)))
    w = max(1, int(round(fs)))
    ok = np.isfinite(r)
    if ok.sum() > w:
        rr = np.interp(np.arange(len(r)), np.where(ok)[0], r[ok])
        r = np.convolve(np.pad(rr, (w // 2, w - 1 - w // 2), mode="edge"), np.ones(w) / w, mode="valid")
    out, miss = {}, {}
    for lab in labels:
        y = mean_of(groups[lab], _thr(min_score, lab))[:, 1]
        h = (r - y) / unit
        if smooth_s and smooth_s > 0:
            k = max(1, int(round(smooth_s * fs)))
            hh = h.copy()
            for i in range(len(h)):
                seg = h[max(0, i - k // 2): i + k // 2 + 1]
                hh[i] = np.nanmedian(seg) if np.isfinite(seg).any() and np.isfinite(h[i]) else np.nan
            h = hh
        out[lab] = h
        miss[lab] = float(100 * np.mean(~np.isfinite(h)))
    return dict(t=t, heights=out, missing_pct=miss, unit_px=unit)


def marker_velocity(xy, score, times, groups: dict, torso=None, min_score=0.5,
                    lo: float = 0.2, hi: float = 5.0, min_run_s: float = 2.0, frame=None) -> dict:
    """Speed and horizontal velocity of chosen keypoints, in torso lengths per second.

    The velocity is micromotion's band-limited one (`velocity_from_position`: band-pass
    `lo` to `hi` Hz, 0.2 to 5 Hz by default, its canonical band), computed on each stretch of
    at least `min_run_s` seconds in which the marker is visible, so a gap stays a gap and the
    filter never runs across one.

    Args:
        xy (np.ndarray): `(F, K, 2)` image positions in pixels.
        score (np.ndarray): `(F, K)` visibility or confidence.
        times (np.ndarray): `(F,)` seconds, evenly spaced.
        groups (dict): label to a list of keypoint indices (their mean is the marker).
        torso (tuple, optional): Two lists of indices (shoulders, hips) whose median distance is
            the unit. Defaults to pixels.
        min_score (float or dict): Frames below this are gaps; as in `marker_heights`. Defaults
            to 0.5.
        lo (float): Lower band edge, Hz. Defaults to 0.2.
        hi (float): Upper band edge, Hz; must be below half the frame rate. Defaults to 5.
        min_run_s (float): Shorter visible stretches are left out. Defaults to 2 s.
        frame (tuple, optional): As in `marker_heights`.

    Returns:
        dict: `t`, `speed` and `vx` (label to array; `vx` is positive to the right of the
        image), `unit_px`, `band` and `missing_pct`.
    """
    from micromotion.qom import velocity_from_position

    X = np.asarray(xy, float)
    S = np.asarray(score, float)
    t = np.asarray(times, float)
    fs = 1.0 / float(np.median(np.diff(t)))
    if hi >= fs / 2:
        raise ValueError(f"upper band edge {hi} Hz is not below half the frame rate ({fs / 2:.1f} Hz)")

    def mean_of(idx, thr=None):
        thr = _thr(min_score, None) if thr is None else thr
        p = X[:, idx, :].copy()
        p[S[:, idx] < thr] = np.nan
        if frame is not None:
            # a model places points it cannot see, below the frame among them; those are gaps
            out_ = (p[..., 0] < 0) | (p[..., 0] >= frame[0]) | (p[..., 1] < 0) | (p[..., 1] >= frame[1])
            p[out_] = np.nan
        with np.errstate(all="ignore"):
            return np.nanmean(p, axis=1)
    unit = 1.0
    if torso is not None:
        unit = float(np.nanmedian(np.linalg.norm(mean_of(torso[0]) - mean_of(torso[1]), axis=1)))
    speed, vx, miss = {}, {}, {}
    for lab, idx in groups.items():
        m = mean_of(idx, _thr(min_score, lab)) / unit
        ok = np.isfinite(m).all(axis=1)
        sp = np.full(len(t), np.nan)
        v_x = np.full(len(t), np.nan)
        edges = np.diff(np.r_[0, ok.astype(np.int8), 0])
        for a, b in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
            if (b - a) / fs < min_run_s:
                continue
            v = velocity_from_position(m[a:b] * 1000.0, fs, unit="mm", lo=lo, hi=hi) / 1000.0
            sp[a:b] = np.linalg.norm(v, axis=1)
            v_x[a:b] = v[:, 0]
        speed[lab], vx[lab] = sp, v_x
        miss[lab] = float(100 * np.mean(~np.isfinite(sp)))
    return dict(t=t, speed=speed, vx=vx, unit_px=unit, band=(lo, hi), missing_pct=miss)
