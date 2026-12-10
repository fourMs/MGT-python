"""Facial expression over time, from video alone.

MediaPipe's Face Landmarker (open model, runs locally on CPU) gives, per frame, 52
blendshape scores between 0 and 1 (the ARKit set: ``mouthSmileLeft``, ``browInnerUp``,
``eyeBlinkRight`` and so on) and a transformation matrix from which the head's yaw, pitch
and roll follow. `face_expressions()` reads them into one table per video.

**Blendshapes are facial actions, not emotions.** A score says how far a part of the face
has moved from the model's neutral face: the corners of the mouth pulled up, the inner
brows raised. Whether that is joy, concentration or a habit of the player is an
interpretation for the researcher, so nothing here names an emotion. The composites in
`FACE_COMPOSITES` are sums of related blendshapes on the same 0 to 1 scale, named for the
action (``smile`` is the mouth corners pulled up), as a short list to look at first.

**A face turned away is missing, not neutral.** Frames where no face is found carry
``face = 0`` and NaN scores, so that a musician looking down at the keys does not read as
an expressionless stretch.

Everything runs on the machine; no frame leaves it. Expression data of an identifiable
person is personal data and is handled as such.

`face_segments()` turns a channel into spans where it stays above a threshold, through
`_voice.spans_from_probabilities`. `face_events()` finds the actions of the face, each with an
onset and an end: blinks, stretches of gaze down, smiles, and movements of the head up, down
and to the sides. `_annotate.timeseries_to_elan` writes the table and the spans for ELAN.

**Levels.** A score at one frame is a posture of the face; an event with an onset and an end
is an action. Neither is a gesture or an emotion, which are the observer's readings: a blink
is not tiredness, a head moving down and up is not a nod of agreement. The names say what
moved.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np

from musicalgestures._actions import Action
from musicalgestures._exceptions import MgDependencyError
from musicalgestures._voice import spans_from_probabilities

__all__ = ["FACE_COMPOSITES", "get_face_model_path", "face_expressions", "face_segments",
           "face_events", "face_box", "head_angles"]

logger = logging.getLogger("musicalgestures")

_FACE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                   "face_landmarker/float16/1/face_landmarker.task")
_FACE_MODEL_NAME = "face_landmarker.task"

#: Composite channels: the mean of related blendshapes, so each stays on the 0 to 1 scale
#: of its parts. Named for the facial action, never for an emotion.
FACE_COMPOSITES = {
    "smile": ("mouthSmileLeft", "mouthSmileRight"),
    "brow_raise": ("browInnerUp", "browOuterUpLeft", "browOuterUpRight"),
    "brow_lower": ("browDownLeft", "browDownRight"),
    "eye_closure": ("eyeBlinkLeft", "eyeBlinkRight"),
    "eye_squint": ("eyeSquintLeft", "eyeSquintRight"),
    "jaw_open": ("jawOpen",),
    "mouth_press": ("mouthPressLeft", "mouthPressRight"),
    "lip_pucker": ("mouthPucker",),
    "mouth_frown": ("mouthFrownLeft", "mouthFrownRight"),
    "cheek_puff": ("cheekPuff",),
}


def get_face_model_path(models_dir: Path | str | None = None) -> Path:
    """The local MediaPipe face landmarker model, downloaded on first use (about 4 MB).

    Args:
        models_dir (Path or str, optional): Where to keep it. Defaults to None (the
            ``musicalgestures/models/`` folder of the installed package).

    Returns:
        Path: The model file.

    Raises:
        MgDependencyError: If the file is missing and cannot be downloaded.
    """
    if models_dir is None:
        import musicalgestures as mg
        models_dir = Path(mg.__file__).parent / "models"
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / _FACE_MODEL_NAME
    if path.exists():
        return path
    print(f"Downloading MediaPipe face model ({_FACE_MODEL_NAME}) …")
    try:
        import urllib.request
        urllib.request.urlretrieve(_FACE_MODEL_URL, path)
    except Exception as exc:  # network, permissions
        if path.exists():
            path.unlink()
        raise MgDependencyError(f"Could not download {_FACE_MODEL_URL}: {exc}") from exc
    return path


def head_angles(matrix) -> tuple[float, float, float]:
    """Yaw, pitch and roll in degrees from MediaPipe's 4 x 4 facial transformation matrix.

    Yaw is turning left and right (positive towards the camera's left), pitch nodding
    (positive chin up) and roll tilting the head towards a shoulder. Angles are relative to
    the camera, not to the room: the same head posture reads differently from another view.
    """
    r = np.asarray(matrix, float)[:3, :3]
    sy = math.hypot(r[0, 0], r[1, 0])
    if sy > 1e-6:
        pitch = math.atan2(r[2, 1], r[2, 2])
        yaw = math.atan2(-r[2, 0], sy)
        roll = math.atan2(r[1, 0], r[0, 0])
    else:  # gimbal lock, not reached by a human head facing a camera
        pitch = math.atan2(-r[1, 2], r[1, 1])
        yaw = math.atan2(-r[2, 0], sy)
        roll = 0.0
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


def _follow_boxes(follow, n_frames: int, width: int, height: int, size=None):
    """Square boxes ``(x, y, side)`` around a moving head, one per frame.

    `follow` is an array of ``(x, y)`` head centres in pixels, one per frame, or the dict
    `extract_pose_landmarks()` returns, whose nose (landmark 0) is used. Gaps are filled by
    interpolation and the path is smoothed over five frames, so that the crop does not shake.
    The side is `size`, or four times the median distance between the ears of the pose, or
    96 pixels; the box is kept inside the frame.
    """
    import pandas as pd
    ears = None
    if isinstance(follow, dict):
        lm = np.asarray(follow["landmarks"], float)
        centres = lm[:, 0, :2]
        if lm.shape[1] > 8:
            ears = np.linalg.norm(lm[:, 7, :2] - lm[:, 8, :2], axis=1)
    else:
        centres = np.asarray(follow, float).reshape(-1, 2)
    if not np.isfinite(centres).any():
        raise ValueError("follow holds no head position")
    if size is None:
        size = 4 * np.nanmedian(ears) if ears is not None and np.isfinite(ears).any() else 96
    side = int(round(min(max(16, size), width, height)))
    c = (pd.DataFrame(centres).interpolate(limit_direction="both")
         .rolling(5, center=True, min_periods=1).mean().to_numpy())
    idx = np.minimum(np.arange(n_frames), len(c) - 1)
    x0 = np.clip(np.round(c[idx, 0] - side / 2), 0, width - side).astype(int)
    y0 = np.clip(np.round(c[idx, 1] - side / 2), 0, height - side).astype(int)
    return np.column_stack([x0, y0, np.full(n_frames, side)])


def _affect_model():
    """HSEmotion's valence-arousal model through EmotiEffLib, or a clear error without it."""
    try:
        from emotiefflib.facial_analysis import EmotiEffLibRecognizer
    except ImportError as exc:
        raise MgDependencyError("face_expressions(affect=True) needs EmotiEffLib: pip install "
                                "'musicalgestures[affect]' or pip install emotiefflib") from exc
    return EmotiEffLibRecognizer(engine="onnx", model_name="enet_b0_8_va_mtl", device="cpu")


def face_box(landmarks, width: int, height: int, margin: float = 1.3):
    """The square box ``(x0, y0, x1, y1)`` around a face, from MediaPipe's normalised face
    landmarks: the landmarks' extent, enlarged by `margin`, kept inside the frame."""
    pts = np.array([[q.x, q.y] for q in landmarks]) * [width, height]
    lo, hi = pts.min(0), pts.max(0)
    c, half = (lo + hi) / 2, max(hi - lo) * margin / 2
    a = np.maximum(c - half, 0).astype(int)
    b = np.minimum(c + half, [width, height]).astype(int)
    return int(a[0]), int(a[1]), int(b[0]), int(b[1])


def _affect(recognizer, frame, landmarks) -> dict:
    """Valence and arousal of the face in one BGR frame, from a 224-pixel square crop."""
    import cv2
    x0, y0, x1, y1 = face_box(landmarks, frame.shape[1], frame.shape[0])
    if x1 - x0 < 8 or y1 - y0 < 8:
        return {}
    face = cv2.cvtColor(cv2.resize(frame[y0:y1, x0:x1], (224, 224)), cv2.COLOR_BGR2RGB)
    _, scores = recognizer.predict_emotions([face], logits=True)
    s = np.asarray(scores, float).reshape(-1)
    return {"valence": float(s[8]), "arousal": float(s[9])} if s.size >= 10 else {}


def face_expressions(video, crop=None, every: int = 1, min_confidence: float = 0.5,
                     models_dir=None, out=None, follow=None, follow_size=None,
                     enlarge_to: int = 360, affect: bool = False):
    """Blendshape scores, head angles and composites for every frame of a video.

    One face is followed: the first the model returns, which for a solo performer is the
    performer. A video with several people should be cropped to one first.

    Args:
        video: Path to the video. Sound is not read.
        crop (tuple, optional): ``(x, y, w, h)`` in pixels to analyse instead of the whole
            frame, for instance to leave out a burned-in timecode band or a second person.
            Defaults to None.
        follow (optional): Head positions to crop around in every frame, for a face that is
            small in the frame and moves about: the dict from `extract_pose_landmarks()` on
            the same video (its nose is used), or an array of ``(x, y)`` pixels per frame. The
            square crop is enlarged to `enlarge_to` pixels before the face landmarker sees it.
            Not together with `crop`. Defaults to None.
        follow_size (float, optional): Side of the square crop in pixels. Defaults to four
            times the median distance between the ears of the pose, or 96.
        enlarge_to (int): Side the crop is enlarged to, for `follow`. Defaults to 360. The face
            landmarker misses faces a few tens of pixels across, which enlarged it finds.
        affect (bool): Also estimate ``valence`` and ``arousal`` (-1 to 1) from the face with
            HSEmotion's ``enet_b0_8_va_mtl`` model (EmotiEffLib, ONNX on CPU; ``pip install
            'musicalgestures[affect]'``; the model, about 16 MB, is downloaded on first use).
            Unlike the blendshapes these are not movements but a model's reading of the face,
            learnt from people's judgements of photographs (AffectNet, whose licence covers
            non-commercial research only): an observer's attribution, one rung up from what
            moved, to be reported as such. Defaults to False.
        every (int): Analyse every n-th frame. Defaults to 1, every frame.
        min_confidence (float): Face detection and presence confidence for MediaPipe.
            Defaults to 0.5, the model's own default.
        models_dir (optional): Where the model is kept, see `get_face_model_path`.
        out (optional): Path of a CSV file to write the table to as well.

    Returns:
        pandas.DataFrame: One row per analysed frame: ``time_s``, ``face`` (1 found, 0 not),
        the 52 blendshapes, ``head_yaw``, ``head_pitch``, ``head_roll`` (degrees) and the
        composites of `FACE_COMPOSITES`, and with `affect` ``valence`` and ``arousal``. Scores
        are NaN where no face was found.

    Raises:
        MgDependencyError: If mediapipe is not installed.
        RuntimeError: If the video cannot be opened.
    """
    if crop is not None and follow is not None:
        raise ValueError("give crop or follow, not both")
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
    except ImportError as exc:
        raise MgDependencyError("face_expressions() needs mediapipe: pip install "
                                "'musicalgestures[pose]' or pip install mediapipe") from exc
    import cv2
    import pandas as pd

    recognizer = _affect_model() if affect else None
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    boxes = None
    if follow is not None:
        boxes = _follow_boxes(follow, max(total, 1), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                              int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), follow_size)
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(get_face_model_path(models_dir))),
        running_mode=vision.RunningMode.VIDEO, num_faces=1,
        min_face_detection_confidence=min_confidence,
        min_face_presence_confidence=min_confidence,
        min_tracking_confidence=min_confidence,
        output_face_blendshapes=True, output_facial_transformation_matrixes=True)
    rows, names = [], None
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        i = -1
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
            if i % every:
                continue
            if crop is not None:
                x, y, w, h = crop
                frame = frame[y:y + h, x:x + w]
            elif boxes is not None:
                x, y, side = boxes[min(i, len(boxes) - 1)]
                frame = cv2.resize(frame[y:y + side, x:x + side], (enlarge_to, enlarge_to),
                                   interpolation=cv2.INTER_CUBIC)
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            t = i / fps
            res = landmarker.detect_for_video(image, int(round(t * 1000)))
            row = {"time_s": round(t, 4)}
            if res.face_blendshapes:
                cats = res.face_blendshapes[0]
                if names is None:
                    names = [c.category_name for c in cats]
                row["face"] = 1
                row.update({c.category_name: float(c.score) for c in cats})
                yaw, pitch, roll = head_angles(res.facial_transformation_matrixes[0])
                row.update(head_yaw=yaw, head_pitch=pitch, head_roll=roll)
                if recognizer is not None:
                    row.update(_affect(recognizer, frame, res.face_landmarks[0]))
            else:
                row["face"] = 0
            rows.append(row)
    cap.release()
    df = pd.DataFrame(rows)
    names = [n for n in (names or []) if n != "_neutral"]
    for col in names + ["head_yaw", "head_pitch", "head_roll"]:
        if col not in df:
            df[col] = np.nan
    for comp, parts in FACE_COMPOSITES.items():
        present = [p for p in parts if p in df]
        df[comp] = df[present].mean(axis=1, skipna=False) if present else np.nan
    extra = ["valence", "arousal"] if affect else []
    for col in extra:
        if col not in df:
            df[col] = np.nan
    df = df[["time_s", "face"] + names + ["head_yaw", "head_pitch", "head_roll"]
            + list(FACE_COMPOSITES) + extra]
    found = int(df["face"].sum())
    print(f"face_expressions: face found in {found} of {len(df)} frames "
          f"({100 * found / max(len(df), 1):.1f}%), {total} frames in the video")
    if out is not None:
        df.to_csv(out, index=False, float_format="%.4f")
    return df


def face_segments(df, channel: str, threshold: float, min_dur_s: float = 0.3,
                  min_gap_s: float = 0.3, label: str | None = None) -> list[Action]:
    """Spans where a channel of `face_expressions()` stays at or above a threshold.

    Gaps shorter than `min_gap_s` are closed before spans shorter than `min_dur_s` are
    dropped, so a smile interrupted by a blink stays one smile. Frames without a face count
    as below the threshold.

    Args:
        df: The table from `face_expressions()`.
        channel (str): A column, such as ``smile`` or ``browInnerUp``.
        threshold (float): The level a frame must reach. Blendshape scores differ in range
            from face to face and camera to camera; choose it from the distribution of the
            recording, for instance a high percentile, not from a fixed value.
        min_dur_s (float): Shortest span kept. Defaults to 0.3.
        min_gap_s (float): Shortest gap kept. Defaults to 0.3.
        label (str, optional): The label written on each span. Defaults to the channel.

    Returns:
        list: Actions with ``labels[channel]`` set and the span's peak and mean in
        ``features``. Empty if the channel never reaches the threshold.
    """
    t = df["time_s"].to_numpy(float)
    if len(t) < 2:
        return []
    hop = float(np.median(np.diff(t)))
    v = df[channel].to_numpy(float)
    spans: list[Action] = spans_from_probabilities(np.nan_to_num(v, nan=-1.0), hop, threshold=threshold,
                                     min_speech_s=min_dur_s, min_silence_s=min_gap_s,
                                     source="face")
    for a in spans:
        m = (t >= a.start) & (t < a.end)
        seg = v[m]
        a.labels[channel] = label or channel
        if seg.size and np.isfinite(seg).any():
            a.features.update(peak=float(np.nanmax(seg)), mean=float(np.nanmean(seg)))
    return spans


def _rolling(v, n, how):
    import pandas as pd
    return getattr(pd.Series(v).rolling(max(1, int(n)), center=True, min_periods=1), how)().to_numpy()


def _mad(v):
    v = v[np.isfinite(v)]
    return float(np.median(np.abs(v - np.median(v)))) * 1.4826 if v.size else float("nan")


def face_events(df, blink_threshold: float | None = None, max_blink_s: float = 0.5,
                gaze_threshold: float | None = None, min_gaze_s: float = 0.4,
                smile_threshold: float = 0.3, min_smile_s: float = 0.3,
                head_threshold_deg: float = 6.0, max_head_s: float = 2.0) -> dict:
    """The actions of the face in a `face_expressions()` table, each with an onset and an end.

    Five kinds, each named for what moved rather than for what it might mean:

    - ``blink``: the eyelids close and open again within `max_blink_s`. A camera above the
      eyes sees a glance down as lowered lids too, so the blink score is taken against its
      own running median over one second: a glance down raises the baseline and is not
      counted, a brief closure on top of it is. The threshold is the rise above that
      baseline, and the peak must also stand that far above the level just before and just
      after it: the lids close and open again, which a step down onto a glance does not.
    - ``gaze down``: the eyes look down, held for at least `min_gaze_s`; for a musician,
      often a look at the instrument.
    - ``smile``: the mouth corners pulled up (the ``smile`` composite) for at least
      `min_smile_s`.
    - ``head down`` and ``head up``: the head's pitch moves at least `head_threshold_deg`
      from its running median over four seconds and comes back within `max_head_s`.
    - ``head left`` and ``head right``: the same for yaw, from the camera's view.

    Thresholds that are None are taken from the recording, since blendshape scores differ
    between faces and cameras: the blink threshold is eight robust standard deviations
    (1.4826 times the median absolute deviation) of the blink score above its baseline, and
    at least 0.1; the gaze threshold is midway between the 10th and 90th percentiles of the
    look-down score. Frames without a face end an event and never start one.

    Args:
        df: The table from `face_expressions()`.
        blink_threshold (float, optional): Rise of the blink score above its running median.
        max_blink_s (float): Longest closure counted as a blink. Defaults to 0.5.
        gaze_threshold (float, optional): Look-down score for ``gaze down``.
        min_gaze_s (float): Shortest gaze down kept. Defaults to 0.4.
        smile_threshold (float): Smile composite for ``smile``. Defaults to 0.3, which
            separated smiles from the rest on the two faces it was checked on; check it
            against the video.
        min_smile_s (float): Shortest smile kept. Defaults to 0.3.
        head_threshold_deg (float): Smallest head movement counted. Defaults to 6 degrees.
        max_head_s (float): Longest excursion counted as a movement rather than a change of
            posture. Defaults to 2.

    Returns:
        dict: Event kind to a list of Actions (`labels['face']` the kind, `features` its
        peak, and for blinks the look-down score at the peak), for every kind, empty where
        none was found. Pass it as `Hierarchy(levels=...)` to `timeseries_to_elan`.
    """
    from scipy.signal import find_peaks, peak_widths

    t = df["time_s"].to_numpy(float)
    out: dict = {k: [] for k in ("blink", "gaze down", "smile", "head down", "head up",
                                 "head left", "head right")}
    if len(t) < 3 or "eyeBlinkLeft" not in df:
        return out
    fps = 1.0 / float(np.median(np.diff(t)))
    seen = np.isfinite(df["eyeBlinkLeft"].to_numpy(float))

    def act(kind, a, b, **feat):
        out[kind].append(Action(float(t[a]), float(t[min(b, len(t) - 1)]), source="face",
                                labels={"face": kind}, features=feat))

    signal: dict = {}          # kind -> (signal, peak frames), to part overlapping neighbours

    def part(kind):
        """Two peaks close together can have half-height spans that overlap; they are cut at the
        lowest point of the signal between the peaks, so the events of one kind never overlap."""
        v, peaks = signal.pop(kind, (None, []))
        acts = out[kind]
        for k in range(1, len(acts)):
            prev, cur = acts[k - 1], acts[k]
            if cur.start < prev.end:
                a, b = sorted((peaks[k - 1], peaks[k]))
                cut = a + int(np.argmin(v[a:b + 1])) if b > a else a
                prev.end = cur.start = float(t[cut])

    # blinks: brief rises above the running baseline
    blink = df[["eyeBlinkLeft", "eyeBlinkRight"]].to_numpy(float).mean(axis=1)
    down = df[["eyeLookDownLeft", "eyeLookDownRight"]].to_numpy(float).mean(axis=1)
    rise = blink - _rolling(blink, fps, "median")
    thr = blink_threshold if blink_threshold is not None else max(0.1, 8 * _mad(rise))
    r0 = np.where(seen, rise, 0.0)
    pk, _ = find_peaks(r0, height=thr, distance=max(1, int(0.3 * fps)))   # one blink, one peak
    if pk.size:
        w, _, left, right = peak_widths(r0, pk, rel_height=0.5)
        gap, look = max(1, int(round(0.1 * fps))), max(2, int(round(0.3 * fps)))
        for i, wi, a, b in zip(pk, w, left, right):
            if wi / fps > max_blink_s:
                continue
            # closed and open again: the peak stands above the level on both sides, which a
            # step of the lids onto a glance down does not
            a, b = int(np.floor(a)), int(np.ceil(b))
            before = blink[max(0, a - gap - look):max(0, a - gap)]
            after = blink[b + gap:b + gap + look]
            if not (np.isfinite(before).any() and np.isfinite(after).any()):
                continue
            if blink[i] - max(np.nanmedian(before), np.nanmedian(after)) < thr:
                continue
            act("blink", a, b, peak=float(blink[i]), rise=float(rise[i]), gaze_down=float(down[i]))
            signal.setdefault("blink", (r0, []))[1].append(int(i))
        part("blink")

    # gaze down and smile: held spans
    def held(kind, v, threshold, min_s):
        on = np.where(seen, v, -1.0) >= threshold
        edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            if (b - a) / fps >= min_s:
                act(kind, a, b, peak=float(np.nanmax(v[a:b])), mean=float(np.nanmean(v[a:b])))

    gthr = gaze_threshold
    if gthr is None:
        lo, hi = np.nanpercentile(down[seen], [10, 90]) if seen.any() else (np.nan, np.nan)
        gthr = float((lo + hi) / 2)
    held("gaze down", _rolling(down, 0.1 * fps, "mean"), gthr, min_gaze_s)
    if "smile" in df:
        held("smile", df["smile"].to_numpy(float), smile_threshold, min_smile_s)

    # head movements: brief excursions from the running posture
    for col, (pos, neg) in (("head_pitch", ("head up", "head down")),
                            ("head_yaw", ("head left", "head right"))):
        if col not in df:
            continue
        v = df[col].to_numpy(float)
        dev = v - _rolling(v, 4 * fps, "median")
        for sign, kind in ((1, pos), (-1, neg)):
            x = np.where(seen, sign * dev, 0.0)
            pk, _ = find_peaks(x, height=head_threshold_deg, distance=max(1, int(0.3 * fps)))
            if not pk.size:
                continue
            w, _, left, right = peak_widths(x, pk, rel_height=0.5)
            for i, wi, a, b in zip(pk, w, left, right):
                if wi / fps <= max_head_s:
                    act(kind, int(np.floor(a)), int(np.ceil(b)), peak_deg=float(sign * dev[i]))
                    signal.setdefault(kind, (x, []))[1].append(int(i))
            part(kind)
    return out
