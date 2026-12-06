"""The tip of a thin moving rod, found in the pixels rather than inferred from a hand.

Many instruments and tools are a long, thin, rigid part that a person moves: a trombone slide,
a violin bow, a drumstick, a conductor's baton. A pose model finds the hand that holds it, and
the hand is not the part. On the trombone recordings that motivated this module, the hand
keypoint jittered within a held note by about as much as the distance between two slide
positions, so the hand could tell far positions from near ones and nothing finer.

The rod itself is easy to see once the static scene is gone. The method has three steps:

1. Remove the scene. A background is the per-pixel median of frames sampled around the frame
   being analysed (by default 120 s around it, one frame every 4 s). A person who keeps
   moving disappears from such a median, and so does what they hold.
2. Keep what is thin. The foreground is thresholded and its broad parts (the body, a page
   turned on a music stand) are removed by a morphological opening, so a line a few pixels
   wide is what remains.
3. Cast rays. From an anchor point at the near end of the rod (the mouth for a trombone,
   the hand for a bow or a stick), rays are cast over a range of angles around a hint, and
   along each ray the stretch of thin foreground that starts near the anchor is followed,
   across short gaps such as a hand over the rod, to its far end. The ray with the longest
   such stretch is the rod, and its far end is the tip.

The returned length is in pixels of the analysis frame, from the anchor to the tip. What a
length means depends on the instrument and the camera, and the calibration is the caller's:
for a trombone, lengths per slide position come from notes whose pitch fixes the position.
Two limits are worth knowing. A tip hidden behind something in front of the rod (a music
stand) is reported where the visible rod ends, which is too short. And the anchor's own
jitter enters the length, so an anchor from a pose model should be smoothed first.
"""
from __future__ import annotations

from typing import Any

import subprocess

import numpy as np

__all__ = ["rod_mask", "rod_profile", "chain_end", "find_rod", "track_rod_tip"]


def rod_mask(frame, background, threshold: float = 30, thick: int = 31, blur: int = 5):
    """Thin foreground: what differs from the background and is narrower than `thick` pixels.

    Args:
        frame (np.ndarray): BGR frame, `(h, w, 3)` uint8.
        background (np.ndarray): BGR background of the same size.
        threshold (float): Largest channel difference, after a small blur, that counts as
            foreground. Defaults to 30 grey levels, which ignores compression noise and slow
            light changes in a room and keeps a polished or painted rod against most scenes.
        thick (int): Diameter in pixels of the opening that removes broad foreground. Make it
            two to three times the rod's width in the analysis frame. Defaults to 31, for a
            trombone slide about 10 px wide in a 1920 px frame.
        blur (int): Gaussian kernel applied to the difference. Defaults to 5.

    Returns:
        np.ndarray: Boolean mask, `(h, w)`.
    """
    import cv2

    c = cv2.split(cv2.absdiff(frame, background))
    d = c[0]
    for ch in c[1:]:
        d = cv2.max(d, ch)
    if blur and blur > 1:
        d = cv2.GaussianBlur(d, (blur | 1, blur | 1), 0)
    fg = (d > threshold).astype(np.uint8)
    if thick and thick > 1:
        # a square kernel: separable, so an order of magnitude faster than a disc, and a rod
        # at any angle is still narrower than it
        broad = cv2.morphologyEx(fg, cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_RECT, (thick, thick)))
        return (fg > 0) & (broad == 0)
    return fg > 0


def rod_profile(mask, anchor, angle: float, radii, band: int = 2):
    """The mask along one ray, true where any pixel across a narrow band is set.

    Args:
        mask (np.ndarray): Boolean `(h, w)` mask.
        anchor (np.ndarray): `(x, y)` start of the ray in pixels.
        angle (float): Direction in radians, image coordinates (y down).
        radii (np.ndarray): Distances along the ray to sample, in pixels.
        band (int): Half-width of the band across the ray, in pixels. Defaults to 2, so a
            ray that is off the rod's centre line by a pixel or two still reads it.

    Returns:
        np.ndarray: Boolean profile, one value per radius; False outside the frame.
    """
    h, w = mask.shape
    u = np.array([np.cos(angle), np.sin(angle)])
    n = np.array([-u[1], u[0]])
    r = np.asarray(radii, float)
    out = np.zeros(len(r), bool)
    for o in range(-int(band), int(band) + 1):
        p = np.asarray(anchor, float)[None, :] + r[:, None] * u[None, :] + o * n[None, :]
        x = np.round(p[:, 0]).astype(int)
        y = np.round(p[:, 1]).astype(int)
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        vals = np.zeros(len(r), bool)
        vals[inside] = mask[y[inside], x[inside]]
        out |= vals
    return out


def _profiles(mask, anchor, angles, radii, band):
    """`rod_profile` for many angles at once, as an `(angles, radii)` boolean array."""
    h, w = mask.shape
    ang = np.asarray(angles, float)[:, None, None]
    off = np.arange(-int(band), int(band) + 1, dtype=float)[None, :, None]
    r = np.asarray(radii, float)[None, None, :]
    cx, cy = np.cos(ang), np.sin(ang)
    x = np.round(anchor[0] + r * cx - off * cy).astype(np.int32)
    y = np.round(anchor[1] + r * cy + off * cx).astype(np.int32)
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    vals = np.zeros(x.shape, bool)
    vals[inside] = mask[y[inside], x[inside]]
    return vals.any(axis=1)


def chain_end(on, gap: int, win: int, min_density: float, start_max: int):
    """The far end of the rod along one profile.

    The profile is smoothed into a density over `win` samples; stretches at or above
    `min_density` are joined into chains across gaps of up to `gap` samples. Of the chains
    that start within `start_max` samples of the anchor, the one with the most dense
    samples is the rod.

    Args:
        on (np.ndarray): Boolean profile from `rod_profile`.
        gap (int): Longest gap bridged, in samples (a hand or a bell across the rod).
        win (int): Smoothing window, in samples.
        min_density (float): Share of set samples in the window that counts as rod.
        start_max (int): The chain must start this close to the anchor.

    Returns:
        tuple: `(end, coverage, start)` as sample indices and a count; `(-1, 0, -1)` when no
        chain starts near the anchor, since a search that finds nothing must say so rather
        than return its boundary.
    """
    on = np.asarray(on, bool)
    if not on.any():
        return -1, 0, -1
    win = max(1, int(win))
    dens = np.convolve(on.astype(float), np.ones(win) / win, mode="same")
    ok = dens >= min_density
    if not ok.any():
        return -1, 0, -1
    edges = np.diff(np.r_[0, ok.astype(np.int8), 0])
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0] - 1
    chains = []
    cs, ce, cov = starts[0], ends[0], ends[0] - starts[0] + 1
    for s, e in zip(starts[1:], ends[1:]):
        if s - ce - 1 <= gap:
            ce, cov = e, cov + (e - s + 1)
        else:
            chains.append((cs, ce, cov))
            cs, ce, cov = s, e, e - s + 1
    chains.append((cs, ce, cov))
    chains = [c for c in chains if c[0] <= start_max]
    if not chains:
        return -1, 0, -1
    cs, ce, cov = max(chains, key=lambda c: (c[2], c[1]))
    # the tip: the last set sample of the raw profile within half a window of the chain end
    hi = min(len(on) - 1, ce + win // 2)
    set_idx = np.where(on[cs:hi + 1])[0]
    end = int(cs + set_idx[-1]) if len(set_idx) else int(ce)
    return end, int(cov), int(cs)


def find_rod(mask, anchor, hint_angle: float, search_deg: float = 35.0, step_deg: float = 0.5,
             r_min: float = 20, r_max: float = 1400, band: int = 2, gap: int = 120,
             win: int = 15, min_density: float = 0.6, start_max: int = 500,
             min_coverage: int = 80, refine_deg: float = 0.1):
    """The rod in one frame's mask: the ray from the anchor with the longest thin stretch.

    Args:
        mask (np.ndarray): Boolean thin-foreground mask from `rod_mask`.
        anchor (np.ndarray): `(x, y)` near end of the rod, in mask pixels.
        hint_angle (float): Expected direction in radians (for example anchor to hand).
        search_deg (float): Half-width of the angle search, in degrees. Defaults to 35.
        step_deg (float): Coarse angle step, in degrees. Defaults to 0.5.
        r_min (float): First radius sampled, in pixels. Defaults to 20.
        r_max (float): Last radius sampled, in pixels. Defaults to 1400 (a 1920 px frame).
        band (int): Half-width of the band read across each ray. Defaults to 2.
        gap (int): Longest gap bridged along the rod, in pixels. Defaults to 120, for a
            trombone bell or a hand in front of the slide in a 1920 px frame.
        win (int): Density window along the ray, in pixels. Defaults to 15.
        min_density (float): Share of the window that must be set. Defaults to 0.6.
        start_max (int): The rod must start within this many pixels of `r_min`.
            Defaults to 500.
        min_coverage (int): Fewer dense pixels than this is no rod. Defaults to 80.
        refine_deg (float): Fine angle step around the best coarse angle. Defaults to 0.1.

    Returns:
        dict: `tip` (x, y), `length` (anchor to tip, px), `angle` (radians) and `coverage`
        (dense pixels along the rod); NaN and 0 when no rod is found.
    """
    anchor = np.asarray(anchor, float)
    radii = np.arange(float(r_min), float(r_max))
    smax = int(start_max)

    def best(angles):
        # Many neighbouring rays read a rod a few pixels wide equally well; the centre of
        # that plateau is the rod's axis, where the largest single value would be its edge.
        found = []
        for a, prof in zip(angles, _profiles(mask, anchor, angles, radii, band)):
            e, cov, _ = chain_end(prof, gap, win, min_density, smax)
            if e >= 0:
                found.append((cov, a, e))
        if not found:
            return (0, np.nan, -1)
        top = max(f[0] for f in found)
        plateau = [f for f in found if f[0] >= 0.97 * top]
        return plateau[len(plateau) // 2]

    coarse = hint_angle + np.deg2rad(np.arange(-search_deg, search_deg + 1e-9, step_deg))
    cov, ang, e = best(coarse)
    if e < 0 or cov < min_coverage:
        return dict(tip=np.array([np.nan, np.nan]), length=np.nan, angle=np.nan, coverage=0)
    if refine_deg and refine_deg < step_deg:
        fine = ang + np.deg2rad(np.arange(-step_deg, step_deg + 1e-9, refine_deg))
        cov2, ang2, e2 = best(fine)
        if e2 >= 0 and cov2 >= cov:
            cov, ang, e = cov2, ang2, e2
    length = float(radii[e])
    tip = anchor + length * np.array([np.cos(ang), np.sin(ang)])
    return dict(tip=tip, length=length, angle=float(ang), coverage=int(cov))


def _frames(video, t0, dur, width, height, fps=None, hwaccel=None):
    """Yield (time, BGR frame) decoded by FFmpeg and scaled to `width` x `height`."""
    cmd = ["ffmpeg", "-v", "error"]
    if hwaccel == "cuda":
        cmd += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
    elif hwaccel:
        cmd += ["-hwaccel", str(hwaccel)]
    cmd += ["-ss", f"{t0:.3f}", "-i", str(video), "-t", f"{dur:.3f}"]
    vf = []
    if fps:
        vf.append(f"fps={fps}")
    if hwaccel == "cuda":
        vf += [f"scale_cuda={width}:{height}", "hwdownload", "format=nv12"]
    else:
        vf.append(f"scale={width}:{height}")
    cmd += ["-vf", ",".join(vf), "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = width * height * 3
    rate = float(fps) if fps else None
    i = 0
    try:
        while True:
            b = p.stdout.read(n)
            if len(b) < n:
                break
            yield i, np.frombuffer(b, np.uint8).reshape(height, width, 3)
            i += 1
    finally:
        p.stdout.close()
        p.terminate()
        p.wait()


def _interp_points(t_src, xy, t_dst):
    """Linear interpolation of `(F, 2)` points, NaN outside and across missing samples."""
    xy = np.asarray(xy, float)
    out = np.full((len(t_dst), 2), np.nan)
    for k in range(2):
        ok = np.isfinite(xy[:, k])
        if ok.sum() >= 2:
            out[:, k] = np.interp(t_dst, np.asarray(t_src)[ok], xy[ok, k], left=np.nan, right=np.nan)
    return out


def track_rod_tip(video, anchor, times, anchor_size, hint=None, windows=None,
                  width: int = 1920, fps: float | None = None, hwaccel: str | None = None,
                  background=None, background_span: float = 120.0,
                  background_step: float = 4.0, background_every: float = 30.0,
                  threshold: float = 30, thick: int = 31, band: int = 2, gap: int = 120,
                  win: int = 15, min_density: float = 0.6, start_max: int = 500,
                  min_coverage: int = 80, search_deg: float = 35.0, follow_deg: float = 4.0,
                  r_min: float = 20, r_max: float | None = None, progress: bool = True) -> dict:
    """Track the tip of a thin rod held or blown by a person, frame by frame.

    The anchor (and the hint, when given) usually come from a pose extraction at a lower
    frame rate; they are interpolated to each video frame. The first frame of each window,
    and any frame after one without a rod, searches `search_deg` around the hint; the
    others follow the previous angle within `follow_deg`, which is both faster and steadier.

    Args:
        video (str): Path to the video.
        anchor (np.ndarray): `(F, 2)` near end of the rod per pose frame, in pixels of a frame
            of `anchor_size`. NaN where unknown.
        times (np.ndarray): `(F,)` seconds of each anchor sample, on the video's clock.
        anchor_size (tuple): `(width, height)` of the frame the anchor coordinates refer to.
            Required, because pose is usually extracted at a reduced size and guessing it
            would scale every length silently.
        hint (np.ndarray, optional): `(F, 2)` a point roughly along the rod (the hand that
            holds it). Its direction from the anchor centres the search. Defaults to None,
            which searches all directions on the first frame.
        windows (list, optional): `(start, end)` pairs in seconds to analyse. Defaults to the
            span of `times`.
        width (int): Analysis width in pixels; the height keeps the aspect ratio. Defaults to
            1920, where a trombone slide is about 10 px wide and slide positions some 40 px
            apart. The pixel defaults below assume this width.
        fps (float, optional): Analysis frame rate. Defaults to None, the video's own rate:
            a slide moves between positions in about a tenth of a second, which 30 fps barely
            resolves.
        hwaccel (str, optional): `'cuda'` decodes and scales on an NVIDIA GPU. Defaults to None.
        background (np.ndarray, optional): A fixed BGR background at the analysis size. Defaults
            to None, which builds rolling medians from the video.
        background_span (float): Seconds of video in each rolling median. Defaults to 120.
        background_step (float): Seconds between frames sampled for the medians. Defaults to 4.
        background_every (float): Seconds between rebuilt medians. Defaults to 30.
        threshold (float): See `rod_mask`.
        thick (int): See `rod_mask`.
        band (int): See `find_rod`.
        gap (int): See `find_rod`.
        win (int): See `find_rod`.
        min_density (float): See `find_rod`.
        start_max (int): See `find_rod`.
        min_coverage (int): See `find_rod`.
        search_deg (float): See `find_rod`.
        follow_deg (float): Half-width of the angle search when following. Defaults to 4.
        r_min (float): See `find_rod`.
        r_max (float, optional): Longest rod in pixels. Defaults to 0.75 of the width.
        progress (bool): Print one line per window. Defaults to True.

    Returns:
        dict: `time` (s), `tip` `(N, 2)` and `anchor` `(N, 2)` in analysis pixels, `length`
        (px, anchor to tip), `angle` (radians), `coverage` (dense rod pixels), `width`,
        `height`, `fps` and `params`. `length` is NaN on frames without an anchor or a rod.
    """
    import cv2

    from musicalgestures._utils import get_fps, get_widthheight

    anchor = np.asarray(anchor, float)
    times = np.asarray(times, float)
    if anchor.ndim != 2 or anchor.shape[1] != 2 or len(anchor) != len(times):
        raise ValueError("anchor must be (F, 2) with one row per entry of times")
    aw, ah = anchor_size
    w0, h0 = get_widthheight(str(video))
    w = int(width)
    h = int(round(h0 * w / w0 / 2) * 2)
    scale = np.array([w / float(aw), h / float(ah)])
    rate = float(fps) if fps else float(get_fps(str(video)))
    if r_max is None:
        r_max = 0.75 * w
    if windows is None:
        windows = [(float(np.nanmin(times)), float(np.nanmax(times)))]
    hint = None if hint is None else np.asarray(hint, float)

    out: dict[str, list] = dict(time=[], tip=[], anchor=[], length=[], angle=[], coverage=[])
    kw: dict[str, Any] = dict(r_min=r_min, r_max=r_max, band=band, gap=gap, win=win, min_density=min_density,
              start_max=start_max, min_coverage=min_coverage)
    for (a, b) in windows:
        a, b = float(a), float(b)
        # rolling medians, one per `background_every` seconds, from frames sampled sparsely
        bgs = None
        if background is None:
            lo, hi = max(0.0, a - background_span / 2), b + background_span / 2
            samples, st = [], []
            for i, fr in _frames(video, lo, hi - lo, w, h, fps=1.0 / background_step,
                                 hwaccel=hwaccel):
                samples.append(fr)
                st.append(lo + i * background_step)
            samples = np.asarray(samples)
            st = np.asarray(st)
            centres = np.arange(a, b + background_every, background_every)
            bgs = []
            for c in centres:
                sel = np.abs(st - c) <= background_span / 2
                bgs.append(np.median(samples[sel], axis=0).astype(np.uint8) if sel.any() else None)
            del samples
        prev = None
        n_found = n_all = 0
        for i, frame in _frames(video, a, b - a, w, h, fps=fps, hwaccel=hwaccel):
            t = a + i / rate
            if bgs is not None:
                k = int(np.clip(round((t - a) / background_every), 0, len(bgs) - 1))
                bg = bgs[k]
            else:
                bg = background
            anc = _interp_points(times, anchor, [t])[0] * scale
            res = dict(tip=np.array([np.nan, np.nan]), length=np.nan, angle=np.nan, coverage=0)
            if np.isfinite(anc).all() and bg is not None:
                mask = rod_mask(frame, bg, threshold=threshold, thick=thick)
                if prev is not None:
                    res = find_rod(mask, anc, prev, search_deg=follow_deg, step_deg=0.25, **kw)
                if not np.isfinite(res["length"]):
                    if hint is not None:
                        hp = _interp_points(times, hint, [t])[0] * scale
                        ha = (float(np.arctan2(hp[1] - anc[1], hp[0] - anc[0]))
                              if np.isfinite(hp).all() else None)
                    else:
                        ha = None
                    if ha is None:
                        res = find_rod(mask, anc, 0.0, search_deg=180.0, step_deg=1.0, **kw)
                    else:
                        res = find_rod(mask, anc, ha, search_deg=search_deg, **kw)
            prev = res["angle"] if np.isfinite(res["length"]) else None
            n_all += 1
            n_found += int(np.isfinite(res["length"]))
            out["time"].append(t)
            out["tip"].append(res["tip"])
            out["anchor"].append(anc)
            out["length"].append(res["length"])
            out["angle"].append(res["angle"])
            out["coverage"].append(res["coverage"])
        if progress:
            print(f"track_rod_tip: {a:.1f}-{b:.1f} s, rod found in {n_found} of {n_all} frames",
                  flush=True)
    res = {k: np.asarray(v, float) for k, v in out.items()}
    res.update(width=w, height=h, fps=rate,
               params=dict(threshold=threshold, thick=thick, band=band, gap=gap, win=win,
                           min_density=min_density, start_max=start_max,
                           min_coverage=min_coverage, search_deg=search_deg,
                           follow_deg=follow_deg, background_span=background_span,
                           background_step=background_step, r_min=r_min, r_max=r_max))
    return res
