"""The activity raster: one row per person or per body region, time along the axis.

**This picture answers the TEMPORAL question**: when was there activity, and in which
row. Each row is one source of motion, a tracked person or a region of one body, time runs
left to right, and colour is how much that source moved. Where the motion was in the frame
is not shown; `time_composite` and `heatmap` show that.

`posegram` is the same kind of picture at a finer grain, with one row per pose landmark.
Thirty-three rows show which joint moved; five rows per body, or one row per person, can
be read for a whole recording, and several people fit on one page.

`activity_raster` is the picture and takes any `(frames, rows)` array. Two functions build
such an array from what the toolbox already measures: `mask_activity` from the motion
inside each mask of a `MaskTrack` (`mask_motion`), and `region_activity` from pose
landmarks, pooled over the body regions the pose timeline's `bands` view defines.

**A missing value is drawn as missing.** A person who left the frame, or a frame without
a detected pose, is NaN in the array and a grey cell in the picture. Drawing it as zero
would say that the person stood still, which is a different claim.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:                              # pragma: no cover - typing only
    import musicalgestures
    from musicalgestures._utils import MgFigure

__all__ = ["activity_raster", "region_activity", "mask_activity", "mg_activity_raster"]


def _pool(values: np.ndarray, max_columns: int) -> np.ndarray:
    """Pool rows of `(frames, rows)` down to `max_columns` frames by maximum, NaN-aware."""
    n = values.shape[0]
    if n <= max_columns:
        return values
    edges = np.linspace(0, n, max_columns + 1).astype(int)
    out: np.ndarray = np.full((max_columns, values.shape[1]), np.nan)
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        piece = values[a:max(b, a + 1)]
        measured = np.isfinite(piece).any(axis=0)
        if measured.any():
            out[i, measured] = np.nanmax(piece[:, measured], axis=0)
    return out


def activity_raster(values, times=None, labels=None, scale: str = "row",
                    percentiles=(2.0, 98.0), cmap: str = "magma", max_columns: int = 4000,
                    missing: str = "0.8", gamma: float = 1.0, title: str | None = None,
                    dpi: int = 150):
    """Draw activity over time, one labelled row per source. Answers the temporal question.

    Args:
        values: `(frames, rows)` of activity, one column of the array per source. NaN
            marks a missing measurement.
        times (optional): Seconds per frame. Defaults to None, which labels the axis in
            frames.
        labels (sequence, optional): One name per row. Defaults to "1", "2", and so on.
        scale (str): `'row'` (default) scales every row to its own range; `'shared'`
            scales all rows to one range. **Per row is the default** because the sources
            differ in size more than in timing: hands move several times faster than a
            torso, and a person near the camera fills more pixels than one at the back.
            On one shared scale the largest row is the only one that shows, and the
            question of when each was active goes unanswered for the rest. Use
            `'shared'` when the amounts are comparable and you want to compare them: one
            person's regions in the same unit, or people at the same distance.
        percentiles (tuple): The range a scale runs over, as low and high percentiles of
            the finite values. Defaults to (2, 98), so that one outlier does not flatten
            the rest.
        cmap (str): Matplotlib colour map. Defaults to `'magma'`.
        max_columns (int): Most columns drawn. A longer series is pooled by maximum, so
            a brief accent survives. Defaults to 4000.
        missing (str): Colour of a missing cell. Defaults to a light grey that the
            colour map does not contain.
        gamma (float): Applied after scaling; below 1 lifts quiet passages. Defaults
            to 1.
        title (str, optional): A title.
        dpi (int): Figure DPI. Defaults to 150.

    Returns:
        matplotlib.figure.Figure

    Raises:
        ValueError: on an unknown `scale`, on labels that do not match the rows, or when
            no value is finite.
    """
    import matplotlib
    import matplotlib.pyplot as plt

    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    n_frames, n_rows = values.shape
    if scale not in ("row", "shared"):
        raise ValueError(f"scale must be 'row' or 'shared', not {scale!r}")
    labels = [str(i + 1) for i in range(n_rows)] if labels is None else list(labels)
    if len(labels) != n_rows:
        raise ValueError(f"{len(labels)} labels were given for {n_rows} rows")
    if not np.isfinite(values).any():
        raise ValueError("no value is finite, so there is no activity to draw")

    drawn = _pool(values, int(max_columns))

    def scaled(block):
        finite = block[np.isfinite(block)]
        if finite.size == 0:
            return block
        low, high = np.percentile(finite, percentiles)
        if high <= low:                            # a constant row: show it as it is
            high = low + 1.0
        return np.clip((block - low) / (high - low), 0, 1)

    if scale == "shared":
        shown = scaled(drawn)
    else:
        shown = np.column_stack([scaled(drawn[:, r]) for r in range(n_rows)])
    if gamma != 1.0:
        shown = np.power(shown, gamma)

    if times is None:
        extent_x, xlabel, divide = (0.0, float(n_frames)), "time (frames)", 1.0
    else:
        times = np.asarray(times, dtype=float)
        minutes = times[-1] >= 600
        divide = 60.0 if minutes else 1.0
        extent_x = (times[0] / divide, times[-1] / divide)
        xlabel = "time (min)" if minutes else "time (s)"

    colours = matplotlib.colormaps[cmap].copy()
    colours.set_bad(missing)
    fig, ax = plt.subplots(figsize=(12, 0.9 + 0.45 * n_rows), dpi=dpi)
    ax.imshow(np.ma.masked_invalid(shown.T), aspect="auto", interpolation="nearest",
              cmap=colours, vmin=0, vmax=1, extent=(extent_x[0], extent_x[1], n_rows, 0))
    ax.set_yticks(np.arange(n_rows) + 0.5)
    ax.set_yticklabels(labels, fontsize=9)
    for r in range(1, n_rows):
        ax.axhline(r, color="white", linewidth=0.6)
    ax.set_xlabel(xlabel, fontsize=9)
    if title:
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig


def region_activity(landmarks, times=None, fs: float | None = None,
                    min_visibility: float = 0.5):
    """Speed of each body region from pose landmarks, as rows for `activity_raster`.

    The regions are those of the pose timeline's `bands` view (`REGION_BONES`): head,
    torso, arms, hands, legs. A region's activity is the mean speed of its landmarks in
    the frame, divided by the body's median torso length, so the unit is torso lengths
    per second and does not depend on resolution or on distance from the camera. Speed
    in the frame includes travel: a walk shows in every region.

    Args:
        landmarks: `(frames, 33, 3)` MediaPipe landmarks in pixels, as
            `extract_pose_landmarks` returns them.
        times (optional): Seconds per frame.
        fs (float, optional): Frames per second, when `times` is not given.
        min_visibility (float): Landmarks below this are not trusted. Defaults to 0.5.

    Returns:
        tuple: `(values, labels)`, with `values` `(frames, 5)`. **NaN where a region was
        not measured** in the frame or in the one before it: the first frame, a frame
        without a pose, and the frame after a gap. A step across a gap is not a speed.

    Raises:
        ValueError: when neither `times` nor `fs` is given, when the landmarks are not
            the 33-point set, or when no frame holds both shoulders and hips.
    """
    from musicalgestures._posetimeline import PELVIS, REGION_BONES, SHOULDERS

    lm = np.asarray(landmarks, dtype=float)
    if lm.ndim != 3 or lm.shape[1] != 33:
        raise ValueError(f"the body regions are defined for the 33 MediaPipe landmarks, "
                         f"not for an array of shape {lm.shape}")
    if times is None and fs is None:
        raise ValueError("give `times` or `fs`: a speed needs to know the time between frames")
    dt = (np.diff(np.asarray(times, dtype=float)) if times is not None
          else np.full(len(lm) - 1, 1.0 / float(fs or 1.0)))
    xy = lm[..., :2].copy()
    xy[~(lm[..., 2] >= min_visibility)] = np.nan
    torso = np.linalg.norm(xy[:, list(SHOULDERS)].mean(axis=1) - xy[:, list(PELVIS)].mean(axis=1),
                           axis=1)
    if not np.isfinite(torso).any():
        raise ValueError(f"no frame holds both shoulders and both hips at "
                         f"min_visibility={min_visibility}, so there is no body to scale by")
    unit = float(np.nanmedian(torso))
    speed = np.full(xy.shape[:2], np.nan)
    speed[1:] = np.linalg.norm(np.diff(xy, axis=0), axis=2) / dt[:, None] / unit

    labels = list(REGION_BONES)
    values = np.full((len(lm), len(labels)), np.nan)
    for r, bones in enumerate(REGION_BONES.values()):
        members = sorted({i for bone in bones for i in bone})
        block = speed[:, members]
        measured = np.isfinite(block).any(axis=1)
        values[measured, r] = np.nanmean(block[measured], axis=1)
    return values, labels


def mask_activity(video, track, fps: float = 25.0, width: int | None = None,
                  crop: str | None = None):
    """Motion inside each mask of a `MaskTrack`, as rows for `activity_raster`.

    A thin wrapper around `mask_motion`: the mean absolute frame difference inside each
    object's mask, one row per object.

    Returns:
        tuple: `(values, times, labels)`, with `values` `(frames, objects)`, NaN where a
        mask is empty, and labels "person 1", "person 2", and so on, in the track's order.
    """
    from musicalgestures._masks import mask_motion

    result = mask_motion(video, track, fps=fps, width=width, crop=crop)
    labels = [f"person {i + 1}" for i in range(track.n_objects)]
    return result["motion"], result["times"], labels


def mg_activity_raster(self: "musicalgestures.MgVideo", track=None, landmarks=None, times=None,
                       scale: str = "row", cmap: str = "magma", max_columns: int = 4000,
                       min_visibility: float = 0.5, fps: float = 25.0, labels=None,
                       dpi: int = 150, target_name: str | None = None,
                       overwrite: bool = True) -> "MgFigure":
    """An activity raster of this recording: rows of people or of body regions over time.

    Answers the temporal question. With a `track` (a `MaskTrack`) there is one row per
    tracked person, from the motion inside each mask. Without one there is one row per
    body region, from pose landmarks, which are extracted here when not given.

    Args:
        track (MaskTrack, optional): Masks per person, from `track_masks`.
        landmarks (optional): `(frames, 33, 3)` pose landmarks, with their `times`.
        times (optional): Seconds per landmark frame. Defaults to the video's frame rate.
        scale (str): As for `activity_raster`.
        cmap (str): As for `activity_raster`.
        max_columns (int): As for `activity_raster`.
        min_visibility (float): For landmarks. Defaults to 0.5.
        fps (float): For masks, the rate motion is measured at. Defaults to 25.
        labels (sequence, optional): Row names in place of the default ones.
        target_name (str, optional): Output name. Defaults to "_activity_raster.png".
        overwrite (bool, optional): Overwrite or auto-increment. Defaults to True.

    Returns:
        MgFigure: the raster; `data` holds `values`, `times` and `labels`.
    """
    import os

    import matplotlib.pyplot as plt

    from musicalgestures._utils import MgFigure, resolve_filename

    if track is not None:
        values, times, default = mask_activity(self.filename, track, fps=fps)
    else:
        if landmarks is None:
            from musicalgestures._posetools import extract_pose_landmarks
            result = extract_pose_landmarks(self.filename, quiet=True, verbose=False)
            landmarks, times = result["landmarks"], result["time"]
        if times is None:
            times = np.arange(len(landmarks)) / float(self.fps)
        values, default = region_activity(landmarks, times=times, min_visibility=min_visibility)
    labels = default if labels is None else list(labels)
    target_name = resolve_filename(self.of, "_activity_raster.png", target_name, overwrite)
    figure = activity_raster(values, times=times, labels=labels, scale=scale, cmap=cmap,
                             max_columns=max_columns, dpi=dpi,
                             title=os.path.basename(self.filename))
    figure.savefig(target_name)
    plt.close(figure)
    self.activity_raster_figure = MgFigure(
        figure=figure, figure_type="video.activity_raster",
        data={"values": values, "times": np.asarray(times), "labels": labels},
        layers=None, image=target_name)
    return self.activity_raster_figure
