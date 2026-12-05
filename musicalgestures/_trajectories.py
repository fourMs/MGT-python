"""Keypoint trajectories: where chosen points went over the image, coloured by when.

The pose views already in the toolbox each answer one question. `render_trajectories` draws
every marker's path over the whole video, one colour per marker, so a hand that goes out and
comes back reads as a single line. `pose_waterfall` puts time on a third axis, which shows the
order but makes positions hard to read off. The posegram says which part of the body moved,
not where it went.

This view is for a few chosen points: the hands, the head, the shoulders, or a tracked part
of an instrument. The left panel draws each point's path over a still of the scene, coloured
by time on one shared scale, so the order of the motion is visible and the paths can be read
against the room. The right panel gives each point's horizontal and vertical position over
time, relative to its median, so a slow drift and a quick repeated motion can be told apart.

Points can be keypoints by name or index, the mean of a group of keypoints, or any other
track on the same frames, such as the tip of a trombone slide from `track_rod_tip`.
"""
from __future__ import annotations

import os

import numpy as np

__all__ = ["resolve_markers", "keypoint_trajectories"]


def resolve_markers(landmarks, names=None, markers=None) -> dict:
    """Turn a marker specification into named `(F, 2)` tracks.

    Args:
        landmarks (np.ndarray): `(F, K, 2)` or `(F, K, 3)` keypoints in pixels; a third
            column (visibility or score) is ignored here.
        names (list, optional): Keypoint names, one per K. Needed to refer to points by name.
        markers (list, optional): Each item is an index, a name, or a one-item dict
            `{label: spec}` where `spec` is a list of indices or names (their mean is the
            track) or an `(F, 2)` array (an extra track on the same frames). Defaults to
            None, every keypoint.

    Returns:
        dict: label to `(F, 2)` array, in the order given.

    Raises:
        KeyError: A name that is not in `names`, since a silently skipped point reads as a
            point that did not move.
    """
    L = np.asarray(landmarks, float)[:, :, :2]
    K = L.shape[1]
    names = list(names) if names is not None else [str(i) for i in range(K)]

    def index(m):
        if isinstance(m, (int, np.integer)):
            if not 0 <= int(m) < K:
                raise KeyError(f"keypoint index {m} outside 0-{K - 1}")
            return int(m)
        # 'right_wrist', 'Right Wrist' and 'right wrist' are one name: pose backends differ
        keys = [str(n).lower().replace(" ", "_") for n in names]
        k = str(m).lower().replace(" ", "_")
        if k not in keys:
            raise KeyError(f"no keypoint named {m!r}; names are {names}")
        return keys.index(k)

    out = {}
    for m in (markers if markers is not None else range(K)):
        if isinstance(m, dict):
            for label, spec in m.items():
                arr = np.asarray(spec) if not isinstance(spec, (list, tuple)) else None
                if arr is not None and arr.ndim == 2 and arr.shape == (L.shape[0], 2):
                    out[str(label)] = arr.astype(float)
                else:
                    idx = [index(x) for x in spec]
                    with np.errstate(all="ignore"):
                        out[str(label)] = np.nanmean(L[:, idx, :], axis=1)
        else:
            i = index(m)
            out[names[i]] = L[:, i, :]
    return out


def keypoint_trajectories(landmarks, times, names=None, markers=None, start=None, end=None,
                          background=None, size=None, cmap: str = "viridis",
                          target_name: str | None = None, title: str | None = None,
                          dpi: int = 150, linewidth: float = 1.2):
    """Draw chosen keypoints' paths over the image, coloured by time, and their positions
    over time.

    Args:
        landmarks (np.ndarray): `(F, K, 2|3)` keypoints in pixels of the frame the background
            and `size` refer to; NaN where a point was not found.
        times (np.ndarray): `(F,)` seconds per frame.
        names (list, optional): Keypoint names, one per K.
        markers (list, optional): What to draw; see `resolve_markers`. Defaults to every
            keypoint, which is legible only for a handful.
        start (float, optional): First second to include. Defaults to the first frame.
        end (float, optional): Last second to include. Defaults to the last frame.
        background (np.ndarray, optional): An RGB or BGR-free still of the scene, `(h, w, 3)`
            uint8 in RGB order, drawn dimmed under the paths. Defaults to None (a white frame
            of `size`).
        size (tuple, optional): `(width, height)` of the frame. Required without a
            background: inferring it from the data would crop the view to the motion and
            hide how large the motion is in the room.
        cmap (str): Colour map for time. Defaults to `'viridis'`, which is perceptually
            ordered and readable in greyscale.
        target_name (str, optional): Output PNG. Defaults to `keypoint_trajectories.png` in
            the working directory.
        title (str, optional): Figure title.
        dpi (int): Defaults to 150.
        linewidth (float): Path width. Defaults to 1.2.

    Returns:
        MgFigure: with `tracks` (label to `(N, 2)`), `time`, `size` and `markers` in `.data`.
    """
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    from musicalgestures._utils import MgFigure

    t = np.asarray(times, float)
    L = np.asarray(landmarks, float)
    if len(t) != L.shape[0]:
        raise ValueError(f"times has {len(t)} entries for {L.shape[0]} frames")
    if background is not None:
        bg = np.asarray(background)
        size = (bg.shape[1], bg.shape[0])
    elif size is None:
        raise ValueError("give a background image or the frame size as (width, height)")
    w, h = int(size[0]), int(size[1])
    tracks = resolve_markers(L, names, markers)
    sel = np.ones(len(t), bool)
    if start is not None:
        sel &= t >= float(start)
    if end is not None:
        sel &= t <= float(end)
    t = t[sel]
    tracks = {k: v[sel] for k, v in tracks.items()}
    if len(t) < 2:
        raise ValueError("fewer than two frames in the chosen window")
    t0, t1 = float(t[0]), float(t[-1])
    norm = matplotlib.colors.Normalize(t0, t1)
    cm = matplotlib.colormaps[cmap]

    n = len(tracks)
    fig = plt.figure(figsize=(15, max(5.0, 1.3 * n + 1.5)), dpi=dpi)
    gs = fig.add_gridspec(max(n, 1), 2, width_ratios=[1.35, 1], wspace=0.18, hspace=0.25)
    ax = fig.add_subplot(gs[:, 0])
    if background is not None:
        g = np.asarray(background, float).mean(axis=2) if np.asarray(background).ndim == 3 \
            else np.asarray(background, float)
        ax.imshow(0.35 * g + 0.65 * 255, cmap="gray", vmin=0, vmax=255,
                  extent=(0, w, h, 0), interpolation="bilinear")
    else:
        ax.set_facecolor("white")
    for label, xy in tracks.items():
        ok = np.isfinite(xy).all(axis=1)
        pts = xy.reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        good = ok[:-1] & ok[1:]
        lc = LineCollection(segs[good], colors=cm(norm(t[:-1][good])), linewidths=linewidth,
                            alpha=0.9)
        ax.add_collection(lc)
        if ok.any():
            first = np.where(ok)[0][0]
            ax.plot(*xy[first], "o", ms=4, mfc="white", mec="black", mew=0.8)
            mx, my = np.nanmedian(xy[ok], axis=0)
            ax.annotate(label, (mx, my), xytext=(8, -8), textcoords="offset points",
                        fontsize=8, color="black",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cm)
    cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.05, pad=0.03)
    cb.set_label("time (s)")

    for i, (label, xy) in enumerate(tracks.items()):
        a = fig.add_subplot(gs[i, 1])
        with np.errstate(all="ignore"):
            med = np.nanmedian(xy, axis=0)
        a.plot(t, xy[:, 0] - med[0], lw=0.8, color="#1b6ca8", label="horizontal")
        a.plot(t, -(xy[:, 1] - med[1]), lw=0.8, color="#d95f02", label="vertical (up)")
        a.axhline(0, color="0.8", lw=0.6)
        a.set_xlim(t0, t1)
        a.set_ylabel(label, fontsize=8, rotation=0, ha="right", va="center")
        a.tick_params(labelsize=7)
        if i == 0:
            a.legend(fontsize=7, loc="upper right", frameon=False, ncol=2)
            a.set_title("position relative to the median (px)", fontsize=9)
        if i < n - 1:
            a.set_xticklabels([])
        else:
            a.set_xlabel("time (s)")
    if title:
        fig.suptitle(title, fontsize=11)
    target = target_name or "keypoint_trajectories.png"
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    return MgFigure(figure=None, figure_type="video.keypoint_trajectories",
                    data=dict(tracks=tracks, time=t, size=(w, h),
                              markers=list(tracks)), image=target)


def mg_keypoint_trajectories(self, landmarks=None, times=None, names=None, markers=None,
                             start=None, end=None, cmap: str = "viridis",
                             target_name: str | None = None, overwrite: bool = True,
                             **pose_kwargs):
    """Keypoint trajectories for this video, over a still from the middle of the window.

    Args:
        landmarks (np.ndarray, optional): `(F, K, 2|3)` keypoints in pixels of this video's
            frame. Defaults to None, which uses the keypoints of a previous `pose()` call or
            runs one (extra keyword arguments go to `pose()`).
        times (np.ndarray, optional): Seconds per frame of `landmarks`. Required with them.
        names (list, optional): Keypoint names. Defaults to the pose model's names when the
            keypoints come from `pose()`.
        markers (list, optional): See `resolve_markers`.
        start (float, optional): First second.
        end (float, optional): Last second.
        cmap (str): Colour map for time. Defaults to `'viridis'`.
        target_name (str, optional): Output path. Defaults to the video name with
            `_keypoint_trajectories.png`.
        overwrite (bool): Overwrite or auto-increment. Defaults to True.
        **pose_kwargs: Passed to `pose()` when keypoints have to be computed.

    Returns:
        MgFigure: as `keypoint_trajectories`.
    """
    import cv2

    from musicalgestures._utils import resolve_filename

    if landmarks is None:
        from musicalgestures._pose import _ensure_pose_keypoints
        from musicalgestures._pose_visualize import _positions_from_data
        c = _ensure_pose_keypoints(self, **pose_kwargs)
        coords, times = _positions_from_data(c["data"], len(c["names"]))
        landmarks = coords * np.array([c["width"], c["height"]])
        names = names or list(c["names"])
        w, h = int(c["width"]), int(c["height"])
    else:
        if times is None:
            raise ValueError("give the times of the landmarks")
        w, h = int(self.width), int(self.height)
    times = np.asarray(times, float)
    a = float(start) if start is not None else float(times[0])
    b = float(end) if end is not None else float(times[-1])
    cap = cv2.VideoCapture(self.filename)
    cap.set(cv2.CAP_PROP_POS_MSEC, 1000.0 * (a + b) / 2)
    ok, frame = cap.read()
    cap.release()
    bg = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (w, h)) if ok else None
    of, _ = os.path.splitext(self.filename)
    target = resolve_filename(of, "_keypoint_trajectories.png", target_name, overwrite)
    fig = keypoint_trajectories(landmarks, times, names=names, markers=markers, start=start,
                                end=end, background=bg, size=(w, h), cmap=cmap,
                                target_name=target, title=os.path.basename(self.filename))
    self.keypoint_trajectories_figure = fig
    return fig
