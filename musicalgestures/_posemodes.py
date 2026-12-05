"""Sway modes: a principal component analysis of chosen keypoints over time.

A musician sways in several ways at once: the whole body leans back and forth, the trunk
rocks over the hips, the head nods. Each keypoint's path mixes these. A principal component
analysis of several keypoints together separates the shared patterns: each component is a
mode (a set of keypoint displacements that move together, the loadings) with a time series
(how far into that mode the body is at each frame). The first few modes usually carry most
of the variance, and their time series can be compared with the music: their dominant
period against the tempo or the phrase lengths.

Every keypoint is centred on its own median over the window and scaled by a body length,
so the modes describe motion around the posture, not the posture. Two descriptors help to
name a mode: `horizontal_share` (how much of the loading is horizontal in the image) and
`translation` (near 1 when all points move the same way, which is a lean or a step, or
camera shake; near 0 when points move against each other, which is a rotation). A mode in
which keypoints that should be still (the feet) load as much as the head is more likely
camera shake or a step than sway, and the caller should check it against such points and
against a stretch where nobody sways.
"""
from __future__ import annotations

import numpy as np

__all__ = ["pose_modes"]


def pose_modes(landmarks, times, points=None, names=None, n_components: int = 3,
               scale: float | None = None, fmin: float = 0.05, fmax: float = 2.0,
               detrend_s: float | None = 20.0) -> dict:
    """Principal components of keypoint motion around the posture.

    Args:
        landmarks (np.ndarray): `(F, K, 2|3)` keypoints in pixels; NaN where missing.
        times (np.ndarray): `(F,)` seconds.
        points (list, optional): Indices of the keypoints to use (for sway: head, shoulders,
            hips, and a still reference such as the ankles). Defaults to all.
        names (list, optional): Names of the chosen points, for the loadings table.
        n_components (int): Modes returned. Defaults to 3.
        scale (float, optional): Body length in pixels to divide by (a torso length). Defaults
            to None, the median distance from the first to the last chosen point; pass a
            torso length when you have one.
        fmin (float): Lowest frequency for the dominant period, Hz. Defaults to 0.05 (20 s).
        fmax (float): Highest, Hz. Defaults to 2.0, above which sway is not plausible.
        detrend_s (float, optional): Remove a running mean of this many seconds first, so
            slow drift (a step, a turn) does not become the first mode. Defaults to 20;
            None keeps it.

    Returns:
        dict: `explained` (share of variance per mode), `loadings` `(n, P, 2)`, `series`
        `(F, n)` (NaN where a frame lacks points), `times`, `period_s`, `peak_hz`,
        `at_band_edge` (True when the spectral peak is at `fmin` or `fmax`, which means no
        period was found), `horizontal_share`, `translation`, `names` and `scale`.
    """
    from scipy.signal import welch

    L = np.asarray(landmarks, float)[:, :, :2]
    t = np.asarray(times, float)
    idx = list(range(L.shape[1])) if points is None else list(points)
    X = L[:, idx, :]                                   # (F, P, 2)
    if scale is None:
        d = np.linalg.norm(X[:, 0, :] - X[:, -1, :], axis=1)
        scale = float(np.nanmedian(d)) if np.isfinite(d).any() else 1.0
    X = (X - np.nanmedian(X, axis=0)) / scale
    fs = 1.0 / float(np.median(np.diff(t)))
    if detrend_s:
        w = max(3, int(round(detrend_s * fs)))
        k = np.ones(w) / w
        for p in range(X.shape[1]):
            for c in range(2):
                x = X[:, p, c]
                ok = np.isfinite(x)
                if ok.sum() > w:
                    xf = np.interp(np.arange(len(x)), np.where(ok)[0], x[ok])
                    pad = np.pad(xf, (w // 2, w - 1 - w // 2), mode="edge")
                    X[:, p, c] = np.where(ok, xf - np.convolve(pad, k, mode="valid"), np.nan)
    flat = X.reshape(len(X), -1)
    ok = np.isfinite(flat).all(axis=1)
    if ok.sum() < 10:
        raise ValueError("fewer than 10 frames with all chosen points")
    A = flat[ok] - flat[ok].mean(axis=0)
    _, s, vt = np.linalg.svd(A, full_matrices=False)
    var = s ** 2
    n = min(n_components, len(var))
    explained = var[:n] / var.sum()
    series = np.full((len(flat), n), np.nan)
    series[ok] = A @ vt[:n].T
    load = vt[:n].reshape(n, len(idx), 2)
    # descriptors
    hshare = (load[:, :, 0] ** 2).sum(axis=1) / (load ** 2).sum(axis=(1, 2))
    trans = np.linalg.norm(load.mean(axis=1), axis=1) / np.mean(np.linalg.norm(load, axis=2), axis=1)
    period, peak, edge = [], [], []
    for j in range(n):
        y = series[:, j]
        yy = np.interp(np.arange(len(y)), np.where(ok)[0], y[ok])
        nper = min(len(yy), int(round(60 * fs)))
        f, P = welch(yy - yy.mean(), fs=fs, nperseg=max(16, nper))
        band = (f >= fmin) & (f <= fmax)
        if not band.any():
            period.append(np.nan); peak.append(np.nan); edge.append(True)
            continue
        fb, Pb = f[band], P[band]
        i = int(np.argmax(Pb))
        peak.append(float(fb[i]))
        edge.append(bool(i == 0 or i == len(fb) - 1))
        period.append(float(1.0 / fb[i]) if fb[i] > 0 else np.nan)
    return dict(explained=explained, loadings=load, series=series, times=t,
                period_s=np.array(period), peak_hz=np.array(peak), at_band_edge=np.array(edge),
                horizontal_share=hshare, translation=trans,
                names=list(names) if names is not None else [str(i) for i in idx], scale=scale)
