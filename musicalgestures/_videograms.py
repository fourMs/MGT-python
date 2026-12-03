from __future__ import annotations

import os
from musicalgestures._utils import MgImage, get_widthheight, get_framecount, get_length, get_fps, MgFigure, ffmpeg_cmd, generate_outfilename, resolve_filename
from musicalgestures._mglist import MgList
from musicalgestures._videoadjust import skip_frames_ffmpeg
import math


def videograms_ffmpeg(
    self,
    target_name_x: str | None = None,
    target_name_y: str | None = None,
    overwrite: bool = True,
    mode: str = "average",
    line_x: int | None = None,
    line_y: int | None = None,
) -> "MgList":
    """
    Renders horizontal and vertical videograms of the source video using ffmpeg.
    By default, videoframes are averaged by axes. Alternatively, ``mode='slit'``
    samples a single column and row per frame (photo-finish style) and stacks
    those over time.

    Args:
        target_name_x (str, optional): Target output name for the vertical videogram (the x-axis collapse). Defaults to None (which assumes that the input filename with the suffix "_vgv" should be used).
        target_name_y (str, optional): Target output name for the horizontal videogram (the y-axis collapse). Defaults to None (which assumes that the input filename with the suffix "_vgh" should be used).
        overwrite (bool, optional): Whether to allow overwriting existing files or to automatically increment target filenames to avoid overwriting. Defaults to True.
        mode (str, optional): Either ``'average'`` (default) or ``'slit'``.
            ``'slit'`` uses one column/row line per frame instead of averaging.
        line_x (int, optional): Source x-position (column index) used in slit
            mode for the vertical videogram. Defaults to the center column.
        line_y (int, optional): Source y-position (row index) used in slit mode
            for the horizontal videogram. Defaults to the center row.

    Returns:
        MgList: An MgList with the MgImage objects referring to the vertical and horizontal videograms respectively. 
    """

    width, height = get_widthheight(self.filename)
    framecount = get_framecount(self.filename)
    mode = mode.lower()

    if mode not in ["average", "slit"]:
        raise ValueError("mode must be 'average' or 'slit'.")

    def _resolve_line(line: int | None, max_size: int, name: str, default: int) -> int:
        if line is None:
            return default
        if isinstance(line, bool) or not isinstance(line, int):
            raise ValueError(f"{name} must be an integer in the range [0, {max_size - 1}].")
        if line < 0 or line >= max_size:
            raise ValueError(f"{name} must be an integer in the range [0, {max_size - 1}].")
        return line

    slit_x = width // 2
    slit_y = height // 2
    if mode == "slit":
        slit_x = _resolve_line(line_x, width, "line_x", width // 2)
        slit_y = _resolve_line(line_y, height, "line_y", height // 2)

    def calc_skipfactor(width, height, framecount):
        """
        Helper function to calculate the necessary frame-skipping to avoid integer overflow. This makes sure that we can succesfully create videograms even on many-hours-long videos as well.

        Args:
            width (int): The width of the video.
            height (int): The height of the video.
            framecount (int): The number of frames in the video.

        Returns:
            list(int, int): The necessary dilation factors to apply on the video for the horizontal and vertical videograms, respectively.
        """

        intmax = 2147483647
        skipfactor_x = int(
            math.ceil(framecount*8 / (intmax / (height+128) - 1024)))
        skipfactor_y = int(
            math.ceil(framecount / (intmax / ((width*8)+1024) - 128)))
        return skipfactor_x, skipfactor_y

    testx, testy = calc_skipfactor(width, height, framecount)

    if mode == "average":
        suffix_x, suffix_y = "_vgv.png", "_vgh.png"
    else:
        suffix_x, suffix_y = "_vgv_slit.png", "_vgh_slit.png"

    def _filters(framecount: int) -> tuple[str, str]:
        if mode == "average":
            return (
                f"scale=1:{height}:sws_flags=area,normalize,tile={framecount}x1",
                f"scale={width}:1:sws_flags=area,normalize,tile=1x{framecount}",
            )
        return (
            f"format=rgb24,crop=1:{height}:{slit_x}:0,normalize,tile={framecount}x1",
            f"format=rgb24,crop={width}:1:0:{slit_y},normalize,tile=1x{framecount}",
        )

    if testx > 1 or testy > 1:
        necessary_skipfactor = max([testx, testy])
        print(f'{os.path.basename(self.filename)} is too large to process. Applying minimal skipping necessary...')

        shortened_file = skip_frames_ffmpeg(self.filename, skip=necessary_skipfactor-1)
        skip_of = os.path.splitext(shortened_file)[0]
        framecount = get_framecount(shortened_file)
        length = get_length(shortened_file)
        vf_y, vf_x = _filters(framecount)

        target_name_x = resolve_filename(skip_of, suffix_x, target_name_x, overwrite)
        target_name_y = resolve_filename(skip_of, suffix_y, target_name_y, overwrite)

        cmd = ['ffmpeg', '-y', '-i', shortened_file, '-vf',
               vf_y, '-aspect', f'{framecount}:{height}', '-frames', '1', target_name_y]
        ffmpeg_cmd(cmd, length, stream=False, pb_prefix="Rendering horizontal videogram:")

        cmd = ['ffmpeg', '-y', '-i', shortened_file, '-vf',
               vf_x, '-aspect', f'{width}:{framecount}', '-frames', '1', target_name_x]
        ffmpeg_cmd(cmd, length, stream=False, pb_prefix="Rendering vertical videogram:")

        # save results as MgImages at self.video_gram_x and self.video_gram_y for parent MgObject
        self.videogram_x_image = MgImage(target_name_x)
        self.videogram_y_image = MgImage(target_name_y)

        # return MgList([MgImage(target_name_x), MgImage(target_name_y)])
        return MgList(self.videogram_x_image, self.videogram_y_image)


    else:
        length = get_length(self.filename)
        vf_y, vf_x = _filters(framecount)

        target_name_x = resolve_filename(self.of, suffix_x, target_name_x, overwrite)
        target_name_y = resolve_filename(self.of, suffix_y, target_name_y, overwrite)

        cmd = ['ffmpeg', '-y', '-i', self.filename, '-frames', '1', '-vf',
               vf_y, '-aspect', f'{framecount}:{height}', target_name_y]
        ffmpeg_cmd(cmd, length, stream=False, pb_prefix="Rendering horizontal videogram:")

        cmd = ['ffmpeg', '-y', '-i', self.filename, '-frames', '1', '-vf',
               vf_x, '-aspect', f'{width}:{framecount}', target_name_x]
        ffmpeg_cmd(cmd, length, stream=False, pb_prefix="Rendering vertical videogram:")

        # save results as MgImages at self.videogram_x_image and self.videogram_y_image for parent MgObject
        self.videogram_x_image = MgImage(target_name_x)
        self.videogram_y_image = MgImage(target_name_y)

        # return MgList([MgImage(target_name_x), MgImage(target_name_y)])
        return MgList(self.videogram_x_image, self.videogram_y_image)


# ---------------------------------------------------------------------------
# Slit-scan
# ---------------------------------------------------------------------------

def _motion_line(video, axis: str, start, duration, native_fps: float) -> int:
    """The column (axis 'x') or row (axis 'y') with most motion, in source pixels."""
    import numpy as np

    from musicalgestures._masks import _frames, _size

    source_w, source_h = get_widthheight(str(video))
    W, H = _size(video, min(320, source_w))
    profile = np.zeros(W if axis == "x" else H, np.float64)
    previous = None
    for grey in _frames(video, W, H, fps=min(native_fps, 5.0), gray=True, start=start,
                        duration=duration):
        grey = grey.astype(np.int16)
        if previous is not None:
            profile += np.abs(grey - previous).sum(axis=0 if axis == "x" else 1)
        previous = grey
    if not profile.any():
        raise ValueError(f"{video}: no motion was found, so there is no line of strongest "
                         f"motion to put the slit on; give `position` as a number")
    scale = (source_w / W) if axis == "x" else (source_h / H)
    return int((int(np.argmax(profile)) + 0.5) * scale)


def slitscan(video, axis: str = "x", position=None, position_times=None,
             max_columns: int = 4000, start: float | None = None, end: float | None = None):
    """A slit-scan: one line of pixels kept from every frame, laid side by side.

    **This picture answers the SPATIAL-TEMPORAL question**: one spatial dimension is kept
    whole and in colour, the other is reduced to a single line, and time takes its
    place. With `axis='x'` a pixel column is kept and the strip shows the frame's full
    height against time running left to right; with `axis='y'` a row is kept and time
    runs top to bottom, the orientations of the horizontal and vertical videograms. It
    is strip photography, the technique of the photo-finish camera.

    A videogram averages each frame across one axis, so everything in the frame leaves
    a trace and nothing stays sharp. A slit keeps one line unaveraged: what crosses the
    line is drawn in full detail, and what never reaches it is not in the picture.
    `videograms(mode='slit')` makes both fixed-line strips of a short video in one call
    with ffmpeg; this function adds the choice of where the line goes (given, at the
    strongest motion, or following a point), a time axis, and sampling for long
    recordings.

    Frames come through an ffmpeg pipe one at a time and only the kept line is stored,
    so memory is the size of the strip whatever the length of the video. A recording
    with more frames than `max_columns` is sampled evenly.

    Args:
        video: Path to the video.
        axis (str): `'x'` (default) keeps a column, at horizontal position `position`;
            `'y'` keeps a row, at vertical position `position`.
        position: Where the slit is, in source pixels. None (default) is the centre.
            `'motion'` puts it on the column or row with the most motion over the
            recording, found in a first pass. A sequence gives one position per entry of
            `position_times`, so that the slit follows a tracked point, such as a pose
            landmark or the centre of a mask; the nearest entry in time is used, and
            **where it is NaN the line is left black**, since the point was not found.
        position_times (optional): Seconds for each entry of a `position` sequence.
        max_columns (int): Most lines kept. Defaults to 4000: an hour is then sampled at
            about one line a second.
        start (float, optional): Start of the span to show, in seconds.
        end (float, optional): End of the span to show, in seconds.

    Returns:
        tuple: `(strip, info)`. `strip` is BGR uint8, `(height, lines, 3)` for
        `axis='x'` and `(lines, width, 3)` for `axis='y'`. `info` holds `times` (seconds
        per line), `position` (the pixel, or the pixel per line when following), `axis`
        and `fps` (lines per second).

    Raises:
        ValueError: on an unknown `axis`, a position outside the frame, a `position`
            sequence without `position_times`, or `position='motion'` on a video without
            motion.
    """
    import numpy as np

    from musicalgestures._masks import _frames

    if axis not in ("x", "y"):
        raise ValueError(f"axis must be 'x' (keep a column) or 'y' (keep a row), not {axis!r}")
    width, height = get_widthheight(str(video))
    size = width if axis == "x" else height
    native = float(get_fps(str(video)))
    length = float(get_length(str(video)))
    t0 = float(start or 0.0)
    t1 = float(end) if end is not None else length
    if t1 <= t0:
        raise ValueError(f"the span {t0} to {t1} s holds no video")
    rate = min(native, max_columns / (t1 - t0))

    following = None
    if position is None:
        position = size // 2
    elif isinstance(position, str):
        if position != "motion":
            raise ValueError(f"position must be a number, 'motion', a sequence or None, "
                             f"not {position!r}")
        position = _motion_line(video, axis, t0 or None, t1 - t0, native)
    elif np.ndim(position) > 0:
        if position_times is None:
            raise ValueError("a position sequence needs `position_times`, the seconds "
                             "each position belongs to")
        following = np.asarray(position, dtype=float)
        follow_times = np.asarray(position_times, dtype=float)
        if following.shape != follow_times.shape:
            raise ValueError(f"position has {following.shape} entries and position_times "
                             f"{follow_times.shape}")
    if following is None:
        position = int(position)
        if not 0 <= position < size:
            raise ValueError(f"position {position} is outside the frame: axis {axis!r} "
                             f"runs from 0 to {size - 1}")

    lines, times, used = [], [], []
    for k, rgb in enumerate(_frames(video, width, height, fps=rate if rate < native else None,
                                    start=t0 or None, duration=t1 - t0)):
        t = t0 + k / rate
        at = position
        if following is not None:
            value = following[int(np.argmin(np.abs(follow_times - t)))]
            at = None if not np.isfinite(value) else int(np.clip(round(value), 0, size - 1))
        if at is None:
            line: np.ndarray = np.zeros((height if axis == "x" else width, 3), np.uint8)
        else:
            line = (rgb[:, at] if axis == "x" else rgb[at]).copy()
        lines.append(line)
        times.append(t)
        used.append(np.nan if at is None else at)
    if not lines:
        raise ValueError(f"{video}: no frames could be read")
    strip = np.stack(lines, axis=1 if axis == "x" else 0)[..., ::-1]     # RGB -> BGR
    info = {"times": np.asarray(times), "axis": axis, "fps": rate,
            "position": np.asarray(used) if following is not None else position}
    return np.ascontiguousarray(strip), info


def mg_slitscan(self, axis: str = "x", position=None, position_times=None, follow=None,
                follow_object: int = 0, landmark: int = 0, max_columns: int = 4000,
                start: float | None = None, end: float | None = None, dpi: int = 100,
                target_name: str | None = None, overwrite: bool = True) -> "MgFigure":
    """A slit-scan of this recording, drawn with its time axis.

    The method form of `slitscan`; see that function for what the picture shows. It
    answers the spatial-temporal question.

    Args:
        axis (str): As for `slitscan`.
        position (optional): As for `slitscan`.
        position_times (optional): As for `slitscan`.
        max_columns (int): As for `slitscan`.
        start (float, optional): As for `slitscan`.
        end (float, optional): As for `slitscan`.
        follow (optional): What the slit follows, in place of a `position` sequence: a
            `MaskTrack`, whose object `follow_object` gives the centre of its mask, or
            `(frames, landmarks, 3)` pose landmarks in the video's pixels, of which
            `landmark` is followed, with `position_times` when they are not one row per
            video frame.
        follow_object (int): Which object of a `MaskTrack`. Defaults to 0.
        landmark (int): Which landmark. Defaults to 0, the nose.
        dpi (int): Output DPI; the strip is drawn one pixel per line at this value.
            Defaults to 100.
        target_name (str, optional): Output name. Defaults to "_slitscan.png".
        overwrite (bool, optional): Overwrite or auto-increment. Defaults to True.

    Returns:
        MgFigure: the picture; `data` holds the strip (BGR) and what `slitscan` reports.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    from musicalgestures._utils import MgFigure

    if follow is not None:
        which = 0 if axis == "x" else 1
        if hasattr(follow, "centroid"):
            centre = follow.centroid()[which][:, follow_object]
            position = centre * (self.width if axis == "x" else self.height)
            position_times = follow.times
        else:
            position = np.asarray(follow, dtype=float)[:, landmark, which]
            if position_times is None:
                position_times = np.arange(len(position)) / float(self.fps)

    target_name = resolve_filename(self.of, '_slitscan.png', target_name, overwrite)
    strip, info = slitscan(self.filename, axis=axis, position=position,
                           position_times=position_times, max_columns=max_columns,
                           start=start, end=end)
    h, w = strip.shape[:2]
    times = info["times"]
    minutes = times[-1] >= 120
    divide = 60.0 if minutes else 1.0
    span = (times[0] / divide, (times[-1] + 1.0 / info["fps"]) / divide)
    label = "time (min)" if minutes else "time (s)"
    left, bottom, right, top = 0.9, 0.6, 0.2, 0.2                       # margins in inches
    fig = plt.figure(figsize=(w / dpi + left + right, h / dpi + bottom + top), dpi=dpi)
    fig.patch.set_facecolor('white')
    total_w, total_h = fig.get_size_inches()
    ax = fig.add_axes((left / total_w, bottom / total_h, (w / dpi) / total_w, (h / dpi) / total_h))
    if axis == "x":
        ax.imshow(strip[..., ::-1], aspect="auto", interpolation="nearest",
                  extent=(span[0], span[1], h, 0))
        ax.set_xlabel(label)
        ax.set_ylabel("y (px)")
    else:
        ax.imshow(strip[..., ::-1], aspect="auto", interpolation="nearest",
                  extent=(0, w, span[1], span[0]))
        ax.set_ylabel(label)
        ax.set_xlabel("x (px)")
    fig.savefig(target_name, facecolor='white')
    plt.close(fig)
    info = dict(info, strip=strip)
    figure = MgFigure(figure=fig, figure_type='video.slitscan', data=info, layers=None,
                      image=target_name)
    self.slitscan_figure = figure
    return figure
