"""
Space-time visualisations of a person in a video: stroboscope (chronophotography),
silhouette waterfall, motion history image (MHI), time-coloured composite, and a 3D
space-time silhouette volume.

Silhouettes are extracted with MediaPipe selfie segmentation when available, falling back
to background subtraction against the average frame (good for static-camera recordings).

**A person segmentation stops at the body.** A musician's silhouette without the instrument
is half the picture, and no person model returns the trombone. `held_silhouette` therefore
adds whatever differs from the empty room (`room_plate`) inside a box around the person and
touches or sits next to the body, and `held_axis` reduces that object to one line, its long
axis. Both take arrays, so they can be used with any segmenter. They assume a fixed camera,
one person, and an object that differs from the room: something held in one place for most
of the recording is part of the plate and is not found.

`silhouette_panels` lays such silhouettes out as a plate of panels at regular intervals, all
under one crop. It is a function of its own and not a layout of `multishot`, because the two
choose frames in opposite ways: `multishot` rejects the frames it cannot composite, where a
panel that holds nobody must stay in its place, empty, and be counted.
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import cv2
import musicalgestures
from musicalgestures._utils import MgImage, MgFigure, MgProgressbar, generate_outfilename, resolve_filename, ffmpeg_cmd


# ---------------------------------------------------------------------------
# Frame reading and silhouette extraction
# ---------------------------------------------------------------------------

def _iter_frames(self: "musicalgestures.MgVideo"):
    """Yield successive BGR frames of the video via the FFmpeg pipe."""
    cmd = ['ffmpeg', '-y', '-i', self.filename]
    process = ffmpeg_cmd(cmd, total_time=self.length / self.fps if self.fps else 0, pipe='read')
    frame_bytes = self.width * self.height * 3
    try:
        while True:
            buf = process.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            yield np.frombuffer(buf, dtype=np.uint8).reshape(self.height, self.width, 3)
    finally:
        try:
            process.terminate()
        except Exception:
            pass


def _make_segmenter(method: str, num_poses: int = 1, confidence: float = 0.3):
    """
    Return a callable ``rgb_frame -> float mask in [0,1]`` for person segmentation,
    or None to use background subtraction.

    method: 'auto' (MediaPipe if available, else None), 'mediapipe', or 'bgsub'.

    **This was silently dead from MediaPipe 0.10 onwards.** It asked for
    ``mp.solutions.selfie_segmentation``, and the Solutions API was removed in favour of
    Tasks --- so on any current install the attribute lookup raised, the bare ``except``
    swallowed it, and every caller got background subtraction while the docstring said
    MediaPipe. With ``method='auto'`` it said nothing at all. Found 2026-08-28 on
    mediapipe 0.10.35, where ``mp`` has no ``solutions`` attribute whatsoever.

    Now built on the Tasks pose landmarker, whose model this package already downloads for
    pose estimation, with ``output_segmentation_masks``. The legacy path is still tried
    first so older installs keep working.

    **It only masks what the pose detector finds**, and that is a narrower limit than it
    first appeared. Whole-recording landmark extraction on this corpus detects a body in 99
    to 100 per cent of frames, including on a dark costume against a black curtain. What
    was observed was a single frame returning no segmentation mask, which is not the same
    as the detector failing on that recording. Where no mask comes back the caller falls
    back to whatever background it has: segmentation here is downstream of detection.
    """
    if method == 'bgsub':
        return None

    #: Legacy Solutions API, for installs old enough to still have it.
    try:
        import mediapipe as mp
        seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
        return lambda rgb: seg.process(rgb).segmentation_mask
    except Exception:
        pass

    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision

        from musicalgestures._pose_estimator import get_pose_model_path

        landmarker = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(get_pose_model_path(1))),
                output_segmentation_masks=True,
                num_poses=num_poses,
                min_pose_detection_confidence=confidence,
                running_mode=vision.RunningMode.IMAGE))

        def segment(rgb):
            #: MediaPipe aborts the whole process, with no exception to catch, when it
            #: is asked for a float mask whose rows are not contiguous in memory, which
            #: is every frame width that is not a multiple of four (measured on 0.10.35
            #: with the 518-pixel-wide example video). The frame is therefore widened
            #: to the next multiple by repeating its last column, and the mask cut back.
            width = rgb.shape[1]
            extra = -width % 4
            if extra:
                rgb = np.pad(rgb, ((0, 0), (0, extra), (0, 0)), mode='edge')
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=np.ascontiguousarray(rgb))
            result = landmarker.detect(image)
            if not result.segmentation_masks:
                return None
            masks = [np.squeeze(m.numpy_view())[:, :width] for m in result.segmentation_masks]
            return np.maximum.reduce(masks) if len(masks) > 1 else masks[0]

        return segment
    except Exception as exc:
        #: Loud on the way down. A capability that quietly is not there is worse than one
        #: that is absent, because every result afterwards looks like it used the thing.
        warnings.warn(
            f"MediaPipe segmentation is unavailable ({type(exc).__name__}: {exc}); "
            f"falling back to background subtraction.", RuntimeWarning, stacklevel=2)
        return None


def _silhouette(frame: np.ndarray, seg_fn, bg_gray: np.ndarray, threshold: float, kernel_size: int = 5, keep_largest: bool = False,
                plate: np.ndarray | None = None):
    """
    Return a boolean person/foreground mask for a BGR frame.

    Args:
        seg_fn: MediaPipe segmentation callable, or None for background subtraction.
        bg_gray: grayscale background (average frame) for subtraction.
        threshold: foreground threshold in [0, 1] (fraction of 255 for bg-subtraction;
            segmentation-confidence cutoff for MediaPipe).
        kernel_size: morphological kernel for open/close cleanup (0 disables).
        keep_largest: keep only the largest connected component — a clean single-person blob.
        plate: the empty room in colour (`room_plate_colour`), same size as the frame. When
            given, what the person holds is added to the mask with `held_silhouette`.
    """
    if seg_fn is not None:
        seg = seg_fn(frame[..., ::-1])  # expects RGB
        if seg is not None:
            mask = (seg > max(threshold, 0.1)).astype(np.uint8)
        else:
            mask = None
    else:
        mask = None
    if mask is None:
        # Background subtraction fallback (ideal for a static background)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        diff = np.abs(gray - bg_gray)
        mask = (diff > threshold * 255).astype(np.uint8)

    # Clean up speckle and fill holes
    if kernel_size and kernel_size > 0:
        kernel = np.ones((int(kernel_size), int(kernel_size)), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Keep only the largest blob (the person) — removes stray foreground patches
    if keep_largest and mask.any():
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n > 1:
            largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            mask = (labels == largest).astype(np.uint8)

    result: np.ndarray = mask.astype(bool)
    if plate is not None:
        return held_silhouette(result, frame, plate)
    return result


# ---------------------------------------------------------------------------
# What the person holds
# ---------------------------------------------------------------------------

#: Human-scale defaults. All lengths are fractions of the PERSON'S HEIGHT in the frame, and
#: areas fractions of the person's area, so the same values hold at any resolution and any
#: distance from the camera. They were set on a standing trombonist filling two thirds of
#: the frame height, where they correspond to a 38-level difference, a search box reaching
#: a quarter of the body height to each side, and pieces of at least a hundred pixels.
HELD_TOLERANCE = 38.0   #: difference from the room counting as something, 8-bit
HELD_REACH = 0.25       #: how far to each side of the person an object is looked for
HELD_REACH_UP = 0.10    #: and above the head
HELD_REACH_DOWN = 0.05  #: and below the feet, kept small because that is where shadows fall
HELD_NEAR = 0.03        #: a piece this close to the body counts as held
HELD_MIN_AREA = 0.002   #: smaller pieces are speckle
HELD_MARGIN = 0.02      #: band around the body left out of the object, for the mask's edge
HELD_STICK_OUT = 0.08   #: an object reaches at least this far from the body


def _person_box(person: np.ndarray):
    """The person's bounding box `(x1, y1, x2, y2)`, exclusive at the far side."""
    ys, xs = np.nonzero(person)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _disc(radius: float) -> np.ndarray:
    r = max(1, int(round(radius)))
    disc: np.ndarray = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return disc


def held_silhouette(person, frame, plate, tolerance: float = HELD_TOLERANCE,
                    reach: float = HELD_REACH, near: float = HELD_NEAR,
                    min_area: float = HELD_MIN_AREA) -> np.ndarray:
    """A person's silhouette together with what the person holds.

    The person mask is united with everything that differs from the empty room inside a
    box around the person, and of the result only the pieces that touch the body or sit
    within `near` of it are kept. An instrument, a bow or a stick comes in; a second
    person across the room, or a door that opened, does not.

    Assumes a fixed camera, one person, and an object that differs from the room by more
    than `tolerance`. An object the same colour as the wall behind it is not found, and
    neither is one that stood in the same place for most of the recording, since it is
    then part of the plate.

    Args:
        person: `(h, w)` boolean mask of the person, from any segmenter.
        frame: `(h, w, 3)` frame (or `(h, w)` greyscale), 8-bit.
        plate: The empty room, same shape as `frame`, from `room_plate_colour`.
        tolerance (float): Difference from the plate counting as something, on an 8-bit
            scale, taken as the largest over the colour channels. Defaults to 38.
        reach (float): How far to each side of the person to look, as a fraction of the
            person's height. Defaults to 0.25, which covers an instrument at arm's
            length; the box also extends 0.10 above and 0.05 below.
        near (float): Largest gap between the body and a piece that still counts as
            held, as a fraction of the person's height. Defaults to 0.03.
        min_area (float): Smallest piece kept, as a fraction of the person's area.
            Defaults to 0.002.

    Returns:
        np.ndarray: `(h, w)` boolean mask. All False when `person` is empty: without a
        person there is nothing to hold.

    Raises:
        ValueError: when `plate` and `frame` differ in shape.
    """
    person = np.asarray(person).astype(bool)
    frame, plate = np.asarray(frame), np.asarray(plate)
    if frame.shape != plate.shape or frame.shape[:2] != person.shape:
        raise ValueError(
            f"the plate {plate.shape}, the frame {frame.shape} and the person mask "
            f"{person.shape} must be the same size; build the plate at the frame's width")
    if not person.any():
        empty: np.ndarray = np.zeros(person.shape, bool)
        return empty

    x1, y1, x2, y2 = _person_box(person)
    height = y2 - y1
    h, w = person.shape
    bx1, bx2 = max(0, int(x1 - reach * height)), min(w, int(np.ceil(x2 + reach * height)))
    by1 = max(0, int(y1 - HELD_REACH_UP * height))
    by2 = min(h, int(np.ceil(y2 + HELD_REACH_DOWN * height)))

    difference = cv2.absdiff(frame, plate)
    if difference.ndim == 3:
        difference = difference.max(axis=2)       # any channel differing is enough
    union = person.astype(np.uint8)
    union[by1:by2, bx1:bx2] |= (difference[by1:by2, bx1:bx2] > tolerance).astype(np.uint8)
    union = cv2.morphologyEx(union, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    union = cv2.morphologyEx(union, cv2.MORPH_CLOSE, _disc(0.01 * height))

    #: The person, and what touches or sits next to it. Everything else in the box is
    #: somebody walking past or the room changing, and is not this person's.
    body = cv2.dilate(person.astype(np.uint8), _disc(near * height)).astype(bool)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(union, connectivity=8)
    smallest = min_area * person.sum()
    keep: np.ndarray = person.copy()
    for c in range(1, n):
        if stats[c, cv2.CC_STAT_AREA] < smallest:
            continue
        piece = labels == c
        if (piece & body).any():
            keep |= piece
    return keep


def held_axis(person, frame, plate, tolerance: float = HELD_TOLERANCE,
              reach: float = HELD_REACH, near: float = HELD_NEAR,
              min_area: float = HELD_MIN_AREA, margin: float = HELD_MARGIN,
              stick_out: float = HELD_STICK_OUT):
    """The long axis of what a person holds, as one line segment.

    The object is the part of `held_silhouette` that sticks out of the body. Its axis is
    the first principal component of those pixels, and the segment runs from the 2nd to
    the 98th percentile of their projection on it, so a few stray pixels do not lengthen
    the line. A trombone, a flute or a bow becomes one line per frame, which is enough to
    follow where it points.

    Args:
        person: As for `held_silhouette`.
        frame: As for `held_silhouette`.
        plate: As for `held_silhouette`.
        tolerance (float): As for `held_silhouette`.
        reach (float): As for `held_silhouette`.
        near (float): As for `held_silhouette`.
        min_area (float): As for `held_silhouette`.
        margin (float): Width of a band around the body left out of the object, as a
            fraction of the person's height. A segmentation mask rarely ends exactly
            where the body does, and the rim it leaves is not an object. Defaults to
            0.02.
        stick_out (float): A piece counts as an object only if some of it lies at least
            this far from the body, as a fraction of the person's height. Defaults to
            0.08. This is what tells an instrument from a strip along the body: a
            performer who stands on one spot is partly in the plate, the difference from
            it then outlines the body, and such an outline is long and thin like an
            instrument but never far from the body.

    Returns:
        tuple or None: `(x1, y1, x2, y2)` in pixels of the frame, or **None** when there
        is no person or nothing of at least `min_area` sticks out of the body by
        `stick_out`. No line is returned for an object that was not found.
    """
    person = np.asarray(person).astype(bool)
    if not person.any():
        return None
    combined = held_silhouette(person, frame, plate, tolerance, reach, near, min_area)
    _, y1, _, y2 = _person_box(person)
    height = y2 - y1
    body = cv2.dilate(person.astype(np.uint8), _disc(margin * height)).astype(bool)
    outside = (combined & ~body).astype(np.uint8)
    outside = cv2.morphologyEx(outside, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(outside, connectivity=8)
    smallest = max(3.0, min_area * person.sum())
    distance = cv2.distanceTransform((~person).astype(np.uint8), cv2.DIST_L2, 3)
    kept = [c for c in range(1, n) if stats[c, cv2.CC_STAT_AREA] >= smallest
            and distance[labels == c].max() >= stick_out * height]
    if not kept:
        return None
    ys, xs = np.nonzero(np.isin(labels, kept))
    points = np.column_stack([xs, ys]).astype(float)
    mean = points.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov((points - mean).T))
    direction = vectors[:, -1]                     # eigh sorts ascending: the last is longest
    low, high = np.percentile((points - mean) @ direction, [2, 98])
    a, b = mean + low * direction, mean + high * direction
    return float(a[0]), float(a[1]), float(b[0]), float(b[1])


def _resolve_segmenter(segmenter):
    """A person segmenter from a name or a callable. None means difference from the plate."""
    if callable(segmenter):
        return segmenter
    return _make_segmenter(segmenter)


def _person_mask(frame: np.ndarray, segment, plate: np.ndarray, threshold: float,
                 tolerance: float, min_person: float):
    """The one person in a BGR frame as a boolean mask, or None when nobody is found."""
    if segment is not None:
        raw = segment(frame[..., ::-1])            # segmenters take RGB
        if raw is None:
            return None
        mask = (np.squeeze(np.asarray(raw)) > threshold).astype(np.uint8)
        if mask.shape != frame.shape[:2]:
            mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]),
                              interpolation=cv2.INTER_NEAREST)
    else:
        from musicalgestures._multishot import body_mask
        mask, _ = body_mask(frame, plate, tolerance=tolerance)
    #: One person: the largest piece. Two people in shot give the larger one.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[largest, cv2.CC_STAT_AREA] < min_person * mask.size:
        return None
    person: np.ndarray = labels == largest
    return person


def _working_size(capture, width):
    source_w = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_h = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if source_w <= 0 or source_h <= 0:
        raise ValueError("the video could not be opened, so there are no frames to read")
    width = source_w if width is None else min(int(width), source_w)   # never enlarged
    return source_w, width, max(1, int(source_h * width / source_w))


def held_axes(video, times=None, every: int = 1, segmenter="auto", plate=None,
              width: int | None = 1280, threshold: float = 0.5,
              tolerance: float = HELD_TOLERANCE, reach: float = HELD_REACH,
              near: float = HELD_NEAR, min_area: float = HELD_MIN_AREA,
              margin: float = HELD_MARGIN, stick_out: float = HELD_STICK_OUT,
              min_person: float = 0.004) -> np.ndarray:
    """`held_axis` through a video: one row per frame, or one per given time.

    The result lines up with pose landmarks and is what
    `pose_timeline(view='marey', segments=...)` draws as the instrument.

    Args:
        video: Path to the video.
        times (sequence, optional): Seconds at which to measure, ascending, such as the
            ``time`` array of a landmark extraction. Defaults to None, meaning the
            video's own frames.
        every (int): Without `times`, measure every n-th frame; the frames between are
            NaN. Defaults to 1.
        segmenter: `'auto'`, `'mediapipe'` or `'bgsub'` as for the other silhouettes, or a
            function that takes an RGB frame and returns a float mask in 0..1, or None
            when it finds nobody. Defaults to `'auto'`.
        plate (optional): The empty room in colour at `width`. Built with
            `room_plate_colour` when not given.
        width (int, optional): Working width in pixels; a narrower video keeps its own.
            Defaults to 1280.
        threshold (float): Cutoff on the segmenter's mask. Defaults to 0.5.
        tolerance (float): As for `held_axis`.
        reach (float): As for `held_axis`.
        near (float): As for `held_axis`.
        min_area (float): As for `held_axis`.
        margin (float): As for `held_axis`.
        stick_out (float): As for `held_axis`.
        min_person (float): A person covers at least this fraction of the frame.
            Defaults to 0.004.

    Returns:
        np.ndarray: `(frames, 4)`, or `(len(times), 4)`, of `x1, y1, x2, y2` in pixels of
        the SOURCE video. NaN where the frame was not measured, held nobody, or held
        nothing that sticks out.

    Raises:
        ValueError: when the video cannot be read, so that no plate can be built.
    """
    from musicalgestures._plate import room_plate_colour

    capture = cv2.VideoCapture(str(video))
    try:
        source_w, work_w, _ = _working_size(capture, width)
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        if plate is None:
            plate, _ = room_plate_colour(video, n_samples=min(300, max(8, total)),
                                         width=work_w, max_frames=60)
        segment = _resolve_segmenter(segmenter)
        if times is None:
            wanted = np.arange(0, total, max(1, int(every)))
            axes = np.full((total, 4), np.nan)
            rows = wanted
        else:
            wanted = np.clip(np.round(np.asarray(times, dtype=float) * fps).astype(int),
                             0, max(0, total - 1))
            axes = np.full((len(wanted), 4), np.nan)
            rows = np.arange(len(wanted))
        pb = MgProgressbar(total=max(1, len(wanted)), prefix='Finding the held object:')
        position, frame = -1, None
        for done, (row, index) in enumerate(zip(rows, wanted)):
            #: Read on where the next frame is close, seek where it is far: seeking
            #: for every frame is slow, and reading through minutes to reach one is too.
            if index < position or index - position > 4 * fps or position < 0:
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                position = int(index) - 1
            ok = True
            while position < index and ok:
                ok = capture.grab()
                position += 1
            ok, frame = capture.retrieve() if ok else (False, None)
            if not ok:
                break
            frame = cv2.resize(frame, (plate.shape[1], plate.shape[0]))
            person = _person_mask(frame, segment, plate, threshold, tolerance, min_person)
            if person is not None:
                axis = held_axis(person, frame, plate, tolerance, reach, near, min_area,
                                 margin, stick_out)
                if axis is not None:
                    axes[row] = np.asarray(axis) * (source_w / plate.shape[1])
            pb.progress(done + 1)
    finally:
        capture.release()
    return axes


def _average_frame(self: "musicalgestures.MgVideo"):
    """Accumulate the average BGR frame (a clean background for static cameras).

    Cached on the MgVideo (keyed by filename) so chained space-time analyses
    (stroboscope, silhouette_waterfall, spacetime_volume) don't each re-decode the whole
    video just to recompute the same background. Only this small derived frame is cached —
    not the raw frame stack, which would be too large for typical videos.
    """
    cache = getattr(self, '_avg_frame_cache', None)
    if cache is not None and cache[0] == self.filename:
        return cache[1]
    acc = np.zeros((self.height, self.width, 3), dtype=np.float64)
    n = 0
    pb = MgProgressbar(total=self.length, prefix='Computing background:')
    for frame in _iter_frames(self):
        acc += frame
        n += 1
        pb.progress(n)
    pb.progress(self.length)
    if n == 0:
        raise RuntimeError(f"Could not read frames from {self.filename}.")
    result = np.rint(acc / n).astype(np.uint8)
    self._avg_frame_cache = (self.filename, result)
    return result


def _held_plate(self: "musicalgestures.MgVideo") -> np.ndarray:
    """The empty room in colour at the video's own size, cached like the average frame."""
    from musicalgestures._plate import room_plate_colour

    cache = getattr(self, '_held_plate_cache', None)
    if cache is not None and cache[0] == self.filename:
        plate: np.ndarray = cache[1]
        return plate
    plate, _ = room_plate_colour(self.filename, width=self.width, max_frames=60)
    if plate.shape[:2] != (self.height, self.width):
        plate = cv2.resize(plate, (self.width, self.height))
    self._held_plate_cache = (self.filename, plate)
    return plate


# ---------------------------------------------------------------------------
# Silhouette panels
# ---------------------------------------------------------------------------

PAPER = (233, 224, 204)     #: panel ground, RGB
INK = (43, 33, 24)          #: silhouette
LINE = (252, 250, 245)      #: stick figure on the silhouette
GROUND = (52, 40, 30)       #: the sheet the panels are mounted on


def _panel_bones(n_landmarks: int):
    """Body bones, joints and head landmark for the stick figure, by landmark count."""
    if n_landmarks == 33:
        from musicalgestures._pose import MEDIAPIPE_POSE_CONNECTIONS
        bones = [(a, b) for a, b in MEDIAPIPE_POSE_CONNECTIONS if 11 <= a <= 28 and 11 <= b <= 28
                 and not (15 <= a <= 22 and 15 <= b <= 22)]
        return bones, (11, 12), 0
    if n_landmarks == 17:
        from musicalgestures._posetools import COCO_SKELETON
        return [(a, b) for a, b in COCO_SKELETON if a >= 5 and b >= 5], (5, 6), 0
    raise ValueError(
        f"no stick figure is defined for {n_landmarks} landmarks; pass the 33 MediaPipe "
        f"or the 17 COCO landmarks")


def silhouette_panels(video, n_panels: int = 12, start: float = 0.0, step: float | None = None,
                      times=None, landmarks=None, landmark_times=None,
                      landmark_width: int | None = None, held: bool = True,
                      segmenter="auto", plate=None, width: int | None = 1280,
                      cols: int | None = None, panel_height: int = 420,
                      paper=PAPER, ink=INK, line=LINE, ground=GROUND, title: str | None = None,
                      threshold: float = 0.5, tolerance: float = HELD_TOLERANCE,
                      reach: float = HELD_REACH, near: float = HELD_NEAR,
                      min_area: float = HELD_MIN_AREA, min_person: float = 0.004,
                      min_visibility: float = 0.5):
    """A plate of panels: one person as a dark silhouette at regular intervals.

    The layout of Eadweard Muybridge's plates of human and animal locomotion: a row of
    panels, each one instant, numbered and timed. Each panel shows the person as a dark
    silhouette on a paper-coloured ground, with a light stick figure on top when
    landmarks are given. **All panels share one crop**, computed from every panel, so a
    step to the side shows as a change of place and not only as a change of shape. With
    `held=True` the silhouette includes what the person holds (`held_silhouette`).

    Assumes a fixed camera and one person. Where several people are in shot, the largest
    is taken.

    Args:
        video: Path to the video.
        n_panels (int): How many panels, when `times` is not given. Defaults to 12.
        start (float): Time of the first panel, in seconds. Defaults to 0.
        step (float, optional): Seconds between panels. Defaults to None, which spreads
            the panels evenly from `start` to the end of the recording.
        times (sequence, optional): The panels' times in seconds, in place of `n_panels`,
            `start` and `step`.
        landmarks (optional): `(frames, 33, 3)` or `(frames, 17, 3)` pose landmarks in
            pixels, as the pose extractors return them, for the stick figure.
        landmark_times (optional): Seconds per landmark row. Defaults to None, meaning one
            row per video frame.
        landmark_width (int, optional): Width of the frames the landmarks were measured
            on, when the extractor resized them. Defaults to the video's own width.
        held (bool): Include what the person holds. Defaults to True. The object must
            differ from the empty room, and must not stay in one place for most of the
            recording.
        segmenter: `'auto'`, `'mediapipe'` or `'bgsub'` as for the other silhouettes, or a
            function that takes an RGB frame and returns a float mask in 0..1, or None
            when it finds nobody. Defaults to `'auto'`.
        plate (optional): The empty room in colour at `width`. Built with
            `room_plate_colour` when not given; only needed for `held=True` and for
            `segmenter='bgsub'`.
        width (int, optional): Working width in pixels; a narrower video keeps its own.
            Defaults to 1280.
        cols (int, optional): Panels per row. Defaults to all in one row up to 12.
        panel_height (int): Height of one panel in pixels. Defaults to 420.
        paper (tuple): RGB colour of the panel ground.
        ink (tuple): RGB colour of the silhouette.
        line (tuple): RGB colour of the stick figure.
        ground (tuple): RGB colour of the sheet behind the panels.
        title (str, optional): A line of text above the panels.
        threshold (float): Cutoff on the segmenter's mask. Defaults to 0.5.
        tolerance (float): As for `held_silhouette`.
        reach (float): As for `held_silhouette`.
        near (float): As for `held_silhouette`.
        min_area (float): As for `held_silhouette`.
        min_person (float): A person covers at least this fraction of the frame; smaller
            masks count as nobody. Defaults to 0.004.
        min_visibility (float): Landmarks below this are not drawn. Defaults to 0.5.

    Returns:
        tuple: `(picture, info)`. `picture` is BGR uint8. `info` holds `times`, `found`
        (one boolean per panel), `n_empty`, `crop` (`x1, y1, x2, y2` in working pixels),
        `panel_size` (`width, height`), `cols`, `rows`, `pad`, `top`, `areas` (silhouette
        pixels per panel, before scaling) and `ink` (silhouette pixels in the picture).

    Raises:
        ValueError: when no panel holds a person, when a frame cannot be read, or when the
            room plate cannot be built. **A panel without a person is left empty**, is
            reported in `info` and raises a `RuntimeWarning` with the count.
    """
    from musicalgestures._plate import room_plate_colour

    capture = cv2.VideoCapture(str(video))
    try:
        source_w, work_w, work_h = _working_size(capture, width)
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total / fps
        if times is None:
            if n_panels < 1:
                raise ValueError("n_panels must be at least 1")
            if step is None:
                step = (duration - start) / n_panels
            times = start + np.arange(int(n_panels)) * float(step)
        times = np.asarray(times, dtype=float)
        if times.size == 0:
            raise ValueError("no panel times were given")
        if times.min() < 0 or times.max() > duration:
            raise ValueError(
                f"panel times run from {times.min():.2f} to {times.max():.2f} s, outside "
                f"the recording's 0 to {duration:.2f} s")

        segment = _resolve_segmenter(segmenter)
        if plate is None and (held or segment is None):
            plate, _ = room_plate_colour(video, n_samples=min(300, max(8, total)),
                                         width=work_w, max_frames=60)
        if plate is not None:
            work_h, work_w = plate.shape[:2]

        silhouettes: list = []
        for t in times:
            capture.set(cv2.CAP_PROP_POS_FRAMES, min(total - 1, int(round(t * fps))))
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"{video}: the frame at {t:.2f} s could not be read")
            frame = cv2.resize(frame, (work_w, work_h))
            person = _person_mask(frame, segment, plate, threshold, tolerance, min_person)
            if person is not None and held:
                person = held_silhouette(person, frame, plate, tolerance, reach, near, min_area)
            silhouettes.append(person)
    finally:
        capture.release()

    found = np.array([m is not None for m in silhouettes])
    if not found.any():
        raise ValueError(
            f"no person was found in any of the {len(times)} panels of {video}; an empty "
            f"plate is not a result. Check the times, the segmenter and `min_person`.")
    n_empty = int((~found).sum())
    if n_empty:
        warnings.warn(f"{n_empty} of {len(times)} panels hold no person and are left empty.",
                      RuntimeWarning, stacklevel=2)

    #: One crop for every panel, from all of them, with a little air around it.
    boxes = np.array([_person_box(m) for m in silhouettes if m is not None])
    air = 0.05 * (boxes[:, 3].max() - boxes[:, 1].min())
    cx1 = max(0, int(boxes[:, 0].min() - air))
    cy1 = max(0, int(boxes[:, 1].min() - air))
    cx2 = min(work_w, int(np.ceil(boxes[:, 2].max() + air)))
    cy2 = min(work_h, int(np.ceil(boxes[:, 3].max() + air)))
    scale = panel_height / (cy2 - cy1)
    panel_w = max(1, int(round((cx2 - cx1) * scale)))

    def bgr(colour):
        return tuple(int(c) for c in colour[::-1])

    unit = panel_height / 420.0                  # text and strokes follow the panel size
    pad, label_h = max(4, int(round(10 * unit))), int(round(34 * unit))
    top = int(round(70 * unit)) if title else pad
    cols = int(cols) if cols else min(len(times), 12)
    rows = int(np.ceil(len(times) / cols))
    sheet: np.ndarray = np.full((top + rows * (panel_height + label_h + pad) + pad,
                     cols * (panel_w + pad) + pad, 3), bgr(ground), np.uint8)
    if title:
        cv2.putText(sheet, title, (pad + 2, int(46 * unit)), cv2.FONT_HERSHEY_DUPLEX,
                    1.0 * unit, bgr(paper), max(1, int(round(2 * unit))), cv2.LINE_AA)

    bones: list = []
    joints: list = []
    head = 0
    if landmarks is not None:
        landmarks = np.asarray(landmarks, dtype=float)
        bones, shoulders, head = _panel_bones(landmarks.shape[1])
        joints = sorted({i for bone in bones for i in bone})
        to_work = work_w / float(landmark_width or source_w)
        rows_t = (np.arange(len(landmarks)) / fps if landmark_times is None
                  else np.asarray(landmark_times, dtype=float))

    ink_pixels = 0
    for i, (t, mask) in enumerate(zip(times, silhouettes)):
        r, c = divmod(i, cols)
        x0, y0 = pad + c * (panel_w + pad), top + r * (panel_height + label_h + pad)
        panel: np.ndarray = np.full((panel_height, panel_w, 3), bgr(paper), np.uint8)
        if mask is not None:
            small = cv2.resize(mask[cy1:cy2, cx1:cx2].astype(np.uint8), (panel_w, panel_height),
                               interpolation=cv2.INTER_AREA) > 0
            panel[small] = bgr(ink)
            ink_pixels += int(small.sum())
            if landmarks is not None:
                pose = landmarks[int(np.argmin(np.abs(rows_t - t)))]
                seen = np.isfinite(pose[:, 0]) & (np.nan_to_num(pose[:, 2]) >= min_visibility)
                def point(k, pose=pose):
                    return (int(round((pose[k, 0] * to_work - cx1) * scale)),
                            int(round((pose[k, 1] * to_work - cy1) * scale)))

                stroke = max(1, int(round(3 * unit)))
                for a, b in bones:
                    if seen[a] and seen[b]:
                        cv2.line(panel, point(a), point(b), bgr(line), stroke, cv2.LINE_AA)
                for k in joints:
                    if seen[k]:
                        cv2.circle(panel, point(k), max(2, int(round(5 * unit))), bgr(line), -1, cv2.LINE_AA)
                if seen[head]:
                    cv2.circle(panel, point(head), max(3, int(round(9 * unit))), bgr(line), -1, cv2.LINE_AA)
        sheet[y0:y0 + panel_height, x0:x0 + panel_w] = panel
        baseline = y0 + panel_height + int(round(25 * unit))
        cv2.putText(sheet, f"{i + 1}", (x0 + 4, baseline), cv2.FONT_HERSHEY_DUPLEX,
                    0.7 * unit, bgr(paper), 1, cv2.LINE_AA)
        minutes, seconds = divmod(float(t), 60)
        label = f"{int(minutes)}:{seconds:04.1f}"
        (label_w, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.6 * unit, 1)
        cv2.putText(sheet, label, (x0 + panel_w - label_w - 4, baseline),
                    cv2.FONT_HERSHEY_DUPLEX, 0.6 * unit, bgr(paper), 1, cv2.LINE_AA)

    info = {"times": times, "found": found, "n_empty": n_empty,
            "crop": (cx1, cy1, cx2, cy2), "panel_size": (panel_w, panel_height),
            "cols": cols, "rows": rows, "pad": pad, "top": top,
            "areas": np.array([0 if m is None else int(m.sum()) for m in silhouettes]),
            "ink": ink_pixels}
    return sheet, info


def mg_silhouette_panels(self: "musicalgestures.MgVideo", n_panels: int = 12, start: float = 0.0,
                         step: float | None = None, times=None, landmarks=None,
                         landmark_times=None, landmark_width: int | None = None,
                         held: bool = True, segmenter="auto", width: int | None = 1280,
                         cols: int | None = None, panel_height: int = 420,
                         paper=PAPER, ink=INK, line=LINE, ground=GROUND, title: str | None = None,
                         target_name: str | None = None, overwrite: bool = True,
                         **kwargs) -> "MgImage":
    """A plate of silhouette panels of this recording, as an `MgImage`.

    The method form of `silhouette_panels`; see that function for the arguments. Further
    keyword arguments are passed on to it.

    Args:
        landmarks (optional): Pose landmarks for the stick figure, or True to extract
            them from the whole video with `extract_pose_landmarks` first, which takes
            about as long as playing it.
        target_name (str, optional): Output name. Defaults to "_silhouette_panels.png".
        overwrite (bool, optional): Overwrite or auto-increment. Defaults to True.

    Returns:
        MgImage: the picture. What `silhouette_panels` reports about it, including the
        number of empty panels, is in its `data` attribute.
    """
    if landmarks is True:
        from musicalgestures._posetools import extract_pose_landmarks
        result = extract_pose_landmarks(self.filename, quiet=True, verbose=False)
        landmarks, landmark_times = result["landmarks"], result.get("time")
        landmark_width = result.get("width") or landmark_width

    target_name = resolve_filename(self.of, '_silhouette_panels.png', target_name, overwrite)
    picture, info = silhouette_panels(
        self.filename, n_panels=n_panels, start=start, step=step, times=times,
        landmarks=landmarks, landmark_times=landmark_times, landmark_width=landmark_width,
        held=held, segmenter=segmenter, width=width, cols=cols, panel_height=panel_height,
        paper=paper, ink=ink, line=line, ground=ground, title=title, **kwargs)
    cv2.imwrite(target_name, picture)
    image = MgImage(target_name)
    image.data = info
    self.silhouette_panels_image = image
    return image


# ---------------------------------------------------------------------------
# 1. Stroboscope (chronophotography)
# ---------------------------------------------------------------------------

def mg_stroboscope(self: "musicalgestures.MgVideo", n_samples: int = 12, method: str = 'auto', threshold: float = 0.1, kernel_size: int = 5,
                   keep_largest: bool = False, colorize: bool = True, background: str = 'average',
                   target_name: str | None = None, overwrite: bool = True) -> "MgImage":
    """
    **Deprecated since 1.23.0: use** ``multishot()``, **which absorbed this.**

    The two were the same picture made two ways, and having both meant a reader had to
    know which. `multishot()` now carries both: ``select='even'`` is this method's regular
    sampling, ``background='average'`` is its mean-average ground, and ``colorize=True``
    is its time tint. The defaults differ because the defaults are an opinion --- moments
    chosen for spatial separation, on a median plate --- and even sampling onto a mean
    average is what makes two bodies land in the same place on a ground that keeps a ghost
    of everyone who crossed.

    This wrapper delegates and will be removed at 2.0.

    Args:
        n_samples (int, optional): Silhouettes to composite. Defaults to 12.
        method (str, optional): 'auto', 'mediapipe' or 'bgsub'. Defaults to 'auto'.
        threshold (float, optional): Foreground threshold (0-1). Defaults to 0.1.
        kernel_size (int, optional): Unused by the replacement; accepted for compatibility.
        keep_largest (bool, optional): Unused by the replacement; accepted for compatibility.
        colorize (bool, optional): Tint each silhouette by time. Defaults to True.
        background (str, optional): 'average', 'first', 'black' or 'white'. Defaults to 'average'.
        target_name (str, optional): Output name. Defaults to "_stroboscope.png".
        overwrite (bool, optional): Overwrite or auto-increment. Defaults to True.

    Returns:
        MgImage: the composite.
    """
    warnings.warn(
        "stroboscope() is deprecated and will be removed at 2.0; use multishot("
        "select='even', background='average', colorize=True), which absorbed it.",
        DeprecationWarning, stacklevel=2)

    from musicalgestures._multishot import mg_multishot
    from musicalgestures._utils import resolve_filename

    target_name = resolve_filename(self.of, '_stroboscope.png', target_name, overwrite)
    return mg_multishot(
        self, n_bodies=n_samples, select="even", background=background,
        colorize=colorize, segmenter="plate" if method == "bgsub" else "auto",
        target_name=target_name, overwrite=overwrite)


def mg_silhouette_waterfall(self: "musicalgestures.MgVideo", n_samples: int = 40, method: str = 'auto', threshold: float = 0.1, kernel_size: int = 5,
                            keep_largest: bool = False, axis: str = 'horizontal', cmap: str = 'viridis', dpi: int = 200,
                            elev: float = 35, azim: float = -60, axes: bool = True, crop: bool = False, held: bool = False, target_name: str | None = None, overwrite: bool = True) -> "MgFigure":
    """
    Renders a 3D silhouette waterfall: the per-frame silhouette projected onto one spatial
    axis and stacked as cascading curves along a time (depth) axis, so the body's occupancy
    profile "flows" through time — like a 3D spectrogram waterfall.

    For a single person on a static background, raise ``threshold`` and/or set
    ``keep_largest=True`` for a cleaner profile.

    Args:
        n_samples (int, optional): Number of time slices (profiles) to stack. Defaults to 40.
        method (str, optional): Silhouette extraction: 'auto', 'mediapipe', or 'bgsub'. Defaults to 'auto'.
        threshold (float, optional): Foreground threshold (0–1). Higher rejects more background. Defaults to 0.1.
        kernel_size (int, optional): Morphological cleanup kernel (0 disables). Defaults to 5.
        keep_largest (bool, optional): Keep only the largest blob (the person). Defaults to False.
        axis (str, optional): 'horizontal' profiles over x (collapse y); 'vertical' profiles over y. Defaults to 'horizontal'.
        cmap (str, optional): Matplotlib colormap (by time). Defaults to 'viridis'.
        dpi (int, optional): Output DPI. Defaults to 200.
        elev (float, optional): 3D elevation angle. Defaults to 35.
        azim (float, optional): 3D azimuth angle. Defaults to -60.
        axes (bool, optional): Draw the axes, tick labels, and title. Set to False for a clean
            render with all axes and text removed. Defaults to True.
        crop (bool, optional): Tighten the spatial axis to the occupied (nonzero) extent and trim
            the surrounding whitespace, so the figure shows mostly the data. Defaults to False.
        held (bool, optional): Include what the person holds, such as an instrument, in the
            silhouette (`held_silhouette`). Needs a fixed camera, since it compares each frame
            with the empty room. Defaults to False.
        target_name (str, optional): Output name. Defaults to None ("_silhouette_waterfall.png").
        overwrite (bool, optional): Overwrite or auto-increment the filename. Defaults to True.

    Returns:
        MgFigure: the 3D waterfall figure (the stacked profiles are in ``.data``).
    """
    import matplotlib
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers 3d projection)

    target_name = resolve_filename(self.of, '_silhouette_waterfall.png', target_name, overwrite)

    avg = _average_frame(self)
    bg_gray = cv2.cvtColor(avg, cv2.COLOR_BGR2GRAY).astype(np.float32)
    seg_fn = _make_segmenter(method)
    room = _held_plate(self) if held else None

    total = int(self.length)
    sample_idx = sorted(set(np.linspace(0, total - 1, min(n_samples, total)).astype(int).tolist()))
    sample_set = set(sample_idx)

    profiles = []
    times = []
    pb = MgProgressbar(total=self.length, prefix='Rendering silhouette waterfall:')
    i = 0
    for frame in _iter_frames(self):
        if i in sample_set:
            mask = _silhouette(frame, seg_fn, bg_gray, threshold, kernel_size, keep_largest, plate=room)
            if axis == 'horizontal':
                profiles.append(mask.sum(axis=0).astype(np.float32))   # over x (length W)
            else:
                profiles.append(mask.sum(axis=1).astype(np.float32))   # over y (length H)
            times.append(i / max(self.fps, 1))
        i += 1
        pb.progress(i)
    pb.progress(self.length)

    arr = np.array(profiles, dtype=np.float32)  # (n_slices, axis_len)
    if arr.size and arr.max() > 0:
        arr = arr / arr.max()

    cmap_obj = matplotlib.colormaps[cmap]
    fig = plt.figure(figsize=(11, 8), dpi=dpi)
    ax = fig.add_subplot(111, projection='3d')
    fig.patch.set_facecolor('white')

    pos = np.arange(arr.shape[1]) if arr.size else np.array([])
    n_slices = max(len(profiles) - 1, 1)
    for k, (prof, t) in enumerate(zip(arr, times)):
        ax.plot(pos, np.full_like(pos, t, dtype=float), prof,
                color=cmap_obj(k / n_slices), lw=0.9, alpha=0.9)

    if crop and arr.size:
        # Tighten the spatial axis to the occupied (nonzero) profile extent.
        occupied = np.where(arr.max(axis=0) > 0)[0]
        if occupied.size:
            pad = max(int((occupied[-1] - occupied[0]) * 0.05), 1)
            ax.set_xlim(max(occupied[0] - pad, 0), min(occupied[-1] + pad, arr.shape[1] - 1))

    if axes:
        ax.set_xlabel('Horizontal position (px)' if axis == 'horizontal' else 'Vertical position (px)')
        ax.set_ylabel('Time (s)')
        ax.set_zlabel('Silhouette extent')
        ax.set_title('Silhouette waterfall')
    else:
        ax.set_axis_off()
    ax.view_init(elev=elev, azim=azim)
    if crop:
        ax.set_position([0, 0, 1, 1])
        try:
            ax.set_box_aspect(None, zoom=1.5)
        except TypeError:
            pass
        save_kwargs = {'bbox_inches': 'tight', 'pad_inches': 0}
    else:
        fig.tight_layout()
        save_kwargs = {}
    fig.savefig(target_name, facecolor='white', **save_kwargs)
    plt.close(fig)

    data = {'profiles': arr, 'times': np.array(times), 'axis': axis}
    mgf = MgFigure(figure=fig, figure_type='video.silhouette_waterfall', data=data, layers=None, image=target_name)
    self.silhouette_waterfall_figure = mgf
    return mgf


# ---------------------------------------------------------------------------
# 3. Motion History Image (MHI)
# ---------------------------------------------------------------------------

def mg_motionhistory(self: "musicalgestures.MgVideo", threshold: float = 0.05, decay: float = 0.3, normalize: bool = False, blur: int = 0,
                     cmap: str = 'hot', dpi: int = 300, target_name: str | None = None, overwrite: bool = True,
                     title: str | None = 'Motion History Image (bright = recent motion)') -> "MgImage":
    """
    Renders a Motion History Image (Bobick & Davis): a single image where intensity encodes
    how recently motion occurred at each pixel (recent motion bright, older motion fades out).

    A motion mark is set to full intensity where motion occurs and then **decays** linearly to
    zero over a window set by ``decay``, so old motion disappears instead of accumulating and
    washing out the image. Raise ``threshold`` to ignore background noise, and lower ``decay``
    for shorter (less crowded) trails.

    Args:
        threshold (float, optional): Motion threshold (0–1) on frame differences. Higher rejects
            more background noise. Defaults to 0.05.
        decay (float, optional): Fade window as a fraction of the clip length (0–1): a motion
            mark fully fades after this fraction of the video. Smaller = shorter trails, less
            blow-out. Defaults to 0.3.
        normalize (bool, optional): Stretch the result to the full intensity range. Defaults to False.
            The MHI is already built in [0, 1], so normalization is rarely needed; when the final
            frames are static it amplifies faint residual trails and over-brightens ("blows up") the
            image, so it is guarded to skip when the peak intensity is very low.
        blur (int, optional): Optional Gaussian smoothing radius for the difference mask (0 = off).
            Helps suppress speckle noise. Defaults to 0.
        cmap (str, optional): Matplotlib colormap. Defaults to 'hot'.
        dpi (int, optional): Output DPI. Defaults to 300.
        target_name (str, optional): Output name. Defaults to None ("_mhi.png").
        overwrite (bool, optional): Overwrite or auto-increment the filename. Defaults to True.
        title (str, optional): Title drawn above the image. None draws none, for an image placed
            in a figure that has its own caption. Defaults to 'Motion History Image (bright =
            recent motion)'.

    Returns:
        MgImage: the motion history image.
    """
    import matplotlib
    import matplotlib.pyplot as plt

    target_name = resolve_filename(self.of, '_mhi.png', target_name, overwrite)

    total = max(int(self.length), 1)
    decay_frames = max(1, int(decay * total))
    step = 1.0 / decay_frames

    mhi = np.zeros((self.height, self.width), dtype=np.float32)
    prev_gray = None
    pb = MgProgressbar(total=self.length, prefix='Rendering motion history image:')
    i = 0
    for frame in _iter_frames(self):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev_gray is not None:
            diff = np.abs(gray - prev_gray)
            if blur and blur > 0:
                k = int(blur) * 2 + 1
                diff = cv2.GaussianBlur(diff, (k, k), 0)
            motion = diff > (threshold * 255)
            # Decay everything, then re-stamp current motion to full intensity
            mhi -= step
            np.clip(mhi, 0.0, 1.0, out=mhi)
            mhi[motion] = 1.0
        prev_gray = gray
        i += 1
        pb.progress(i)
    pb.progress(self.length)

    # Only normalize when there is substantial motion intensity; otherwise dividing by a tiny
    # peak amplifies faint residual trails into a washed-out ("blown up") image.
    if normalize and mhi.max() > 0.2:
        mhi = mhi / mhi.max()

    fig, ax = plt.subplots(figsize=(12, 12 * self.height / self.width), dpi=dpi)
    fig.patch.set_facecolor('white')
    ax.imshow(mhi, cmap=cmap, vmin=0.0, vmax=1.0)
    if title:
        ax.set_title(title)
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(target_name, facecolor='white', bbox_inches='tight')
    plt.close(fig)

    self.mhi_image = MgImage(target_name)
    return self.mhi_image


# ---------------------------------------------------------------------------
# 3b. Time-coloured composite
# ---------------------------------------------------------------------------

def motion_time_map(frames, times, threshold: float = 0.05, combine: str = "strongest",
                    masks=None):
    """When each pixel moved, and how strongly: the data of the time-coloured composite.

    Motion is the absolute difference between consecutive frames, kept where it exceeds
    `threshold`. Each pixel ends up with one time and one strength.

    Args:
        frames: Greyscale frames, `(n, h, w)` or any iterable of `(h, w)` arrays, 8-bit.
            They are read one at a time, so a generator keeps memory constant.
        times: Seconds per frame, same length.
        threshold (float): Smallest difference counted as motion, as a fraction of the
            8-bit range. Defaults to 0.05, above sensor and compression noise on most
            recordings.
        combine (str): What a pixel keeps when it moved more than once. `'strongest'`
            (default) keeps the time of its largest difference; `'latest'` keeps the time
            of its last one. See `time_composite` for the reasoning.
        masks (optional): One boolean `(h, w)` mask per frame, or None. Motion outside
            the mask is ignored.

    Returns:
        tuple: `(when, strength)`. `when` is `(h, w)` seconds, **NaN where nothing
        moved**; `strength` is `(h, w)` in 0..1, the difference that set the time.

    Raises:
        ValueError: when `combine` is not one of the two, or fewer than two frames come.
    """
    if combine not in ("strongest", "latest"):
        raise ValueError(f"combine must be 'strongest' or 'latest', not {combine!r}")
    level = float(threshold) * 255.0
    mask_iter = iter(masks) if masks is not None else None
    previous = None
    when: np.ndarray = np.zeros((0, 0))
    strength: np.ndarray = np.zeros((0, 0), np.float32)
    count = 0
    for frame, t in zip(frames, times):
        grey = np.asarray(frame).astype(np.int16)
        mask = next(mask_iter) if mask_iter is not None else None
        count += 1
        if previous is None:
            previous = grey
            when = np.full(grey.shape, np.nan)
            strength = np.zeros(grey.shape, np.float32)
            continue
        difference = np.abs(grey - previous).astype(np.float32)
        previous = grey
        moved = difference > level
        if mask is not None:
            moved &= np.asarray(mask).astype(bool)
        if combine == "strongest":
            moved &= difference > strength
        when[moved] = t
        strength[moved] = difference[moved]
    if count < 2:
        raise ValueError("a time map needs at least two frames to take a difference of")
    return when, strength / 255.0


def time_composite(video, combine: str = "strongest", threshold: float = 0.05,
                   background: str = "average", cmap: str = "plasma", width: int = 640,
                   max_frames: int = 20000, start: float | None = None,
                   end: float | None = None, mask=None, mask_object: int = 0,
                   gamma: float = 0.5, background_dim: float = 0.4) -> dict:
    """A time-coloured composite: where motion was, and by colour when.

    **This picture answers the SPATIAL question**, where in the frame the motion was,
    and adds time as colour: each moment of the recording has a hue, early to late along
    an ordered colour map, and every pixel that moved is painted in the hue of the moment
    it moved, as bright as it moved strongly. It is laid over the dimmed average frame or
    on black.

    Its neighbours each give one half. `heatmap()` shows where and how much, without
    when. `motionhistory()` shows when, as brightness that fades, so only the recent past
    is left and the amount of motion is not shown; with `decay=1` it is the grey
    latest-wins relative of this picture. This one keeps a time and a strength per pixel.

    **Where a pixel moved more than once, the strongest moment wins** by default. A
    performer who stays in one place moves the same pixels throughout, and with
    `combine='latest'` the end of the recording paints over everything before it, so the
    picture shows only its last seconds. Strongest-wins gives each place the colour of
    its main event. Choose `'latest'` when the path matters more than the events, as for
    somebody crossing the room once.

    Frames are decoded through an ffmpeg pipe at reduced width and never held together,
    so memory is constant. A long recording is sampled: at most `max_frames` frames are
    read, evenly spread, so an hour is read at about 5 frames a second and the
    differences are then changes over 0.2 s.

    Args:
        video: Path to the video.
        combine (str): `'strongest'` (default) or `'latest'`.
        threshold (float): Smallest frame difference counted as motion, as a fraction of
            the 8-bit range. Defaults to 0.05.
        background (str): `'average'` (default) for the dimmed grey average frame, or
            `'black'`.
        cmap (str): Matplotlib colour map for time. Defaults to `'plasma'`, which is
            perceptually ordered and stays visible on a dark ground at both ends.
        width (int): Working width in pixels. Defaults to 640.
        max_frames (int): Most frames read. Defaults to 20,000.
        start (float, optional): Start of the span to show, in seconds.
        end (float, optional): End of the span to show, in seconds.
        mask (optional): A `MaskTrack`, to colour only the motion of one tracked object,
            or a function that takes an RGB frame and returns a mask (boolean, or float
            in 0..1), such as a person segmenter.
        mask_object (int): Which object of a `MaskTrack`. Defaults to 0.
        gamma (float): Applied to the strength before it sets the opacity, so faint
            motion stays visible. Defaults to 0.5.
        background_dim (float): Brightness of the average frame, 0..1. Defaults to 0.4.

    Returns:
        dict: `picture` (RGB uint8), `when` and `strength` from `motion_time_map`,
        `times` (the first and last second shown), `fps` (the rate frames were read at),
        `frames` (how many were read), `cmap` and `combine`.

    Raises:
        ValueError: when no motion exceeds the threshold, since an empty composite would
            read as a recording in which nothing moved at any setting; or when
            `mask_object` is not in the track.
    """
    import matplotlib

    from musicalgestures._masks import MaskTrack, _frames, _size
    from musicalgestures._utils import get_fps, get_length

    if isinstance(mask, MaskTrack) and not 0 <= mask_object < mask.n_objects:
        raise ValueError(f"mask_object {mask_object} is not among the {mask.n_objects} "
                         f"objects of the mask track")
    native = float(get_fps(str(video)))
    length = float(get_length(str(video)))
    t0 = float(start or 0.0)
    t1 = float(end) if end is not None else length
    if t1 <= t0:
        raise ValueError(f"the span {t0} to {t1} s holds no video")
    rate = min(native, max_frames / (t1 - t0))
    W, H = _size(video, width)

    state = {"sum": np.zeros((H, W), np.float64), "n": 0, "last": t0}

    def stream():
        for k, rgb in enumerate(_frames(video, W, H, fps=rate if rate < native else None,
                                        start=t0 or None, duration=t1 - t0)):
            grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            state["sum"] += grey
            state["n"] += 1
            state["last"] = t0 + k / rate
            state["rgb"] = rgb
            yield grey

    def stream_masks():
        while True:
            t = state["last"]
            if isinstance(mask, MaskTrack):
                yield mask.at(t, mask_object, H, W)
            else:
                m = np.squeeze(np.asarray(mask(state["rgb"])))
                if m.shape != (H, W):
                    m = cv2.resize(m.astype(np.float32), (W, H))
                yield m > 0.5 if m.dtype != bool else m

    times = (t0 + k / rate for k in range(10 ** 9))
    when, strength = motion_time_map(stream(), times, threshold, combine,
                                     masks=stream_masks() if mask is not None else None)
    if not np.isfinite(when).any():
        raise ValueError(
            f"no motion above threshold={threshold} was found in {video}; lower the "
            f"threshold, or check the mask")

    span = max(state["last"] - t0, 1e-9)
    colours = matplotlib.colormaps[cmap](np.nan_to_num((when - t0) / span))[..., :3] * 255
    positive = strength[strength > 0]
    alpha = np.clip(strength / max(float(np.percentile(positive, 99)), 1e-9), 0, 1) ** gamma
    alpha = np.where(np.isfinite(when), alpha, 0.0)[..., None]
    if background == "average":
        ground = np.repeat((state["sum"] / max(state["n"], 1) * background_dim)[..., None], 3, axis=2)
    elif background == "black":
        ground = np.zeros((H, W, 3))
    else:
        raise ValueError(f"background must be 'average' or 'black', not {background!r}")
    picture: np.ndarray = np.clip(colours * alpha + ground * (1 - alpha), 0, 255).astype(np.uint8)
    return {"picture": picture, "when": when, "strength": strength,
            "times": (t0, state["last"]), "fps": rate, "frames": state["n"],
            "cmap": cmap, "combine": combine}


def mg_time_composite(self: "musicalgestures.MgVideo", combine: str = "strongest",
                      threshold: float = 0.05, background: str = "average",
                      cmap: str = "plasma", width: int = 640, max_frames: int = 20000,
                      start: float | None = None, end: float | None = None, mask=None,
                      mask_object: int = 0, gamma: float = 0.5, background_dim: float = 0.4,
                      colorbar: bool = True, dpi: int = 150,
                      target_name: str | None = None, overwrite: bool = True) -> "MgFigure":
    """A time-coloured composite of this recording: where motion was, and by colour when.

    The method form of `time_composite`; see that function for the arguments and for the
    choice between `combine='strongest'` and `'latest'`. It answers the spatial question.

    Args:
        colorbar (bool): Draw the colour bar that maps hue to time, in seconds, or in
            minutes and seconds from two minutes on. Defaults to True.
        dpi (int): Output DPI. Defaults to 150.
        target_name (str, optional): Output name. Defaults to "_time_composite.png".
        overwrite (bool, optional): Overwrite or auto-increment. Defaults to True.

    Returns:
        MgFigure: the picture; `data` holds what `time_composite` returns.
    """
    import matplotlib
    import matplotlib.pyplot as plt

    target_name = resolve_filename(self.of, '_time_composite.png', target_name, overwrite)
    result = time_composite(self.filename, combine=combine, threshold=threshold,
                            background=background, cmap=cmap, width=width,
                            max_frames=max_frames, start=start, end=end, mask=mask,
                            mask_object=mask_object, gamma=gamma,
                            background_dim=background_dim)
    picture = result["picture"]
    h, w = picture.shape[:2]
    bar = 0.9 if colorbar else 0.0
    fig = plt.figure(figsize=(w / 100, h / 100 + bar), dpi=dpi)
    fig.patch.set_facecolor('white')
    total = h / 100 + bar
    ax = fig.add_axes((0, bar / total, 1, (h / 100) / total))
    ax.imshow(picture)
    ax.axis('off')
    if colorbar:
        t0, t1 = result["times"]
        cax = fig.add_axes((0.08, 0.55 / total, 0.84, 0.16 / total))
        scale = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(t0, t1), cmap=cmap)
        cb = fig.colorbar(scale, cax=cax, orientation='horizontal')
        if t1 >= 120:
            cb.ax.xaxis.set_major_formatter(
                matplotlib.ticker.FuncFormatter(lambda t, _: f"{int(t // 60)}:{int(t % 60):02d}"))
            cax.set_xlabel("time (min:s)")
        else:
            cax.set_xlabel("time (s)")
    fig.savefig(target_name, facecolor='white')
    plt.close(fig)
    mgf = MgFigure(figure=fig, figure_type='video.time_composite', data=result, layers=None,
                   image=target_name)
    self.time_composite_figure = mgf
    return mgf


# ---------------------------------------------------------------------------
# 4. 3D space-time silhouette volume
# ---------------------------------------------------------------------------

def mg_spacetime_volume(self: "musicalgestures.MgVideo", n_samples: int = 50, downsample: int = 8, method: str = 'auto', threshold: float = 0.1,
                        kernel_size: int = 5, keep_largest: bool = False, cmap: str = 'viridis', dpi: int = 200,
                        elev: float = 20, azim: float = -60, held: bool = False, target_name: str | None = None, overwrite: bool = True) -> "MgFigure":
    """
    Renders a 3D space-time scatter of the person's silhouette: points (x, y, t) where the
    silhouette is present, with time on the depth axis and colour, showing how the body
    occupies space through time.

    Args:
        n_samples (int, optional): Number of time samples (depth slices). Defaults to 50.
        downsample (int, optional): Spatial downsampling factor for the silhouette points. Defaults to 8.
        method (str, optional): Silhouette extraction: 'auto', 'mediapipe', or 'bgsub'. Defaults to 'auto'.
        threshold (float, optional): Foreground threshold (0–1). Higher rejects more background. Defaults to 0.1.
        kernel_size (int, optional): Morphological cleanup kernel for the silhouette (0 disables). Defaults to 5.
        keep_largest (bool, optional): Keep only the largest blob (the person). Defaults to False.
        cmap (str, optional): Matplotlib colormap for time. Defaults to 'viridis'.
        dpi (int, optional): Output DPI. Defaults to 200.
        elev (float, optional): 3D elevation angle. Defaults to 20.
        azim (float, optional): 3D azimuth angle. Defaults to -60.
        held (bool, optional): Include what the person holds, such as an instrument, in the
            silhouette (`held_silhouette`). Needs a fixed camera, since it compares each frame
            with the empty room. Defaults to False.
        target_name (str, optional): Output name. Defaults to None ("_spacetime_volume.png").
        overwrite (bool, optional): Overwrite or auto-increment the filename. Defaults to True.

    Returns:
        MgFigure: the 3D space-time figure (data holds the point cloud).
    """
    import matplotlib
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers 3d projection)

    target_name = resolve_filename(self.of, '_spacetime_volume.png', target_name, overwrite)

    avg = _average_frame(self)
    bg_gray = cv2.cvtColor(avg, cv2.COLOR_BGR2GRAY).astype(np.float32)
    seg_fn = _make_segmenter(method)
    room = _held_plate(self) if held else None

    total = int(self.length)
    sample_idx = set(np.linspace(0, total - 1, min(n_samples, total)).astype(int).tolist())

    xs, ys, ts = [], [], []
    pb = MgProgressbar(total=self.length, prefix='Building space-time volume:')
    i = 0
    for frame in _iter_frames(self):
        if i in sample_idx:
            mask = _silhouette(frame, seg_fn, bg_gray, threshold, kernel_size, keep_largest, plate=room)
            sub = mask[::downsample, ::downsample]
            yy, xx = np.nonzero(sub)
            xs.append(xx * downsample)
            ys.append(yy * downsample)
            ts.append(np.full(len(xx), i / max(self.fps, 1)))  # seconds
        i += 1
        pb.progress(i)
    pb.progress(self.length)

    xs = np.concatenate(xs) if xs else np.array([])
    ys = np.concatenate(ys) if ys else np.array([])
    ts = np.concatenate(ts) if ts else np.array([])

    fig = plt.figure(figsize=(10, 8), dpi=dpi)
    ax = fig.add_subplot(111, projection='3d')
    fig.patch.set_facecolor('white')
    if len(xs):
        ax.scatter(xs, ts, self.height - ys, c=ts, cmap=cmap, s=2, alpha=0.5, depthshade=True)
    ax.set_xlabel('x (px)')
    ax.set_ylabel('time (s)')
    ax.set_zlabel('y (px)')
    ax.set_title('Space-time silhouette volume')
    ax.view_init(elev=elev, azim=azim)
    fig.tight_layout()
    fig.savefig(target_name, facecolor='white')
    plt.close(fig)

    data = {'x': xs, 'y': ys, 't': ts, 'fps': self.fps}
    mgf = MgFigure(figure=fig, figure_type='video.spacetime_volume', data=data, layers=None, image=target_name)
    self.spacetime_volume_figure = mgf
    return mgf
