"""Per-object masks from SAM 2, and motion measured inside them.

The motion analyses work on the whole frame, so with two dancers, or a performer and an
instrument, they cannot tell whose motion they see. SAM 2 (Segment Anything Model 2, Meta,
Apache 2.0) follows an object from a box prompt through the video, through occlusion, and gives
one mask per object per frame. This module tracks such masks (`track_masks`), stores them
(`MaskTrack`), checks where they hold (`mask_holding`) and measures motion inside them
(`mask_motion`); `MgVideo.motion(mask=...)` restricts the existing motion analyses to one mask.

SAM 2 is not a pose estimator: it gives regions, not joints. It tells the analyses where to look.

What the masks were tested on (fourMs, November 2026): a group of five to seven dancers filmed by
one fixed camera, checked against each dancer's motion-capture head marker and wrist
accelerometers, and two hour-long dance recordings, one dancer alone and two dancers together.
With dancers apart, a mask stays on its dancer for an hour, and the motion inside it agrees with
that dancer's sensors about as well as the dancer's head and wrists agree with each other. When
bodies touch, masks merge and swap identity; `mask_holding` reports where.

SAM 2 is not on PyPI under its own name, so it is not an extra of this package. Install it from
the repository into the same environment, with a CUDA build of PyTorch:

    pip install huggingface_hub "git+https://github.com/facebookresearch/sam2.git"

(``huggingface_hub`` fetches the checkpoint on first use.)

Person prompts come from a YOLO detector (the ``yolo`` extra) when no boxes are given.
"""
from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["MaskTrack", "track_masks", "mask_holding", "mask_motion"]

SAM2_INSTALL = 'pip install huggingface_hub "git+https://github.com/facebookresearch/sam2.git"'


@dataclass
class MaskTrack:
    """One boolean mask per object per sample, on a reduced grid.

    Attributes:
        masks: ``(samples, objects, h, w)`` boolean array.
        fps: Samples per second of `masks`.
        boxes: ``(objects, 4)`` prompt boxes, ``x1, y1, x2, y2`` normalised to 0..1.
        start: Time of sample 0 in the video, in seconds.
        model: The SAM 2 model the masks came from.
        source: The video file.
        grid: How many decoded pixels one mask cell spans; ``grid`` times the mask width is the
            width the video was decoded at.
    """
    masks: np.ndarray
    fps: float
    boxes: np.ndarray
    start: float = 0.0
    model: str = ""
    source: str = ""
    grid: int = 4

    @property
    def n_objects(self) -> int:
        return int(self.masks.shape[1])

    @property
    def times(self) -> np.ndarray:
        """Time of each sample in the video, in seconds."""
        t: np.ndarray = self.start + np.arange(len(self.masks)) / self.fps
        return t

    def index(self, t: float) -> int:
        """The sample nearest to time `t` (seconds in the video), clipped to the track."""
        return int(np.clip(round((t - self.start) * self.fps), 0, len(self.masks) - 1))

    def at(self, t: float, obj: int, height: int, width: int) -> np.ndarray:
        """The mask of object `obj` nearest to time `t`, scaled to ``height x width`` pixels."""
        import cv2
        m: np.ndarray = self.masks[self.index(t), obj].astype(np.uint8)
        big: np.ndarray = cv2.resize(m, (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
        return big

    def area(self) -> np.ndarray:
        """``(samples, objects)`` share of the frame each mask covers."""
        a: np.ndarray = self.masks.reshape(*self.masks.shape[:2], -1).mean(axis=2)
        return a

    def centroid(self) -> tuple[np.ndarray, np.ndarray]:
        """``(samples, objects)`` x and y of each mask's centre, normalised to 0..1; NaN when empty."""
        h, w = self.masks.shape[2:]
        cnt = self.masks.sum(axis=(2, 3)).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            cx = (self.masks.sum(axis=2) * (np.arange(w) + 0.5)).sum(axis=2) / cnt / w
            cy = (self.masks.sum(axis=3) * (np.arange(h) + 0.5)).sum(axis=2) / cnt / h
        return cx, cy

    def overlap(self) -> np.ndarray:
        """``(samples, objects, objects)`` shared pixels over the smaller mask; 0 on the diagonal."""
        F, P = self.masks.shape[:2]
        flat = self.masks.reshape(F, P, -1)
        cnt = flat.sum(axis=2).astype(np.float32)
        out: np.ndarray = np.zeros((F, P, P), np.float32)
        for f in range(F):   # one sample at a time: a long track times its pixels does not fit in memory
            inter = flat[f].astype(np.float32) @ flat[f].T.astype(np.float32)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[f] = np.nan_to_num(inter / np.minimum.outer(cnt[f], cnt[f]))
            np.fill_diagonal(out[f], 0)
        return out

    def save(self, path: str | Path) -> Path:
        """Write the track as a compressed ``.npz`` (masks bit-packed)."""
        path = Path(path)
        np.savez_compressed(path, packed=np.packbits(self.masks, axis=-1), shape=np.array(self.masks.shape),
                            fps=self.fps, boxes=self.boxes, start=self.start, model=self.model, source=self.source,
                            grid=self.grid)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "MaskTrack":
        """Read a track written by `save`."""
        z = np.load(path, allow_pickle=False)
        shape = tuple(int(s) for s in z["shape"])
        masks = np.unpackbits(z["packed"], axis=-1, count=shape[-1]).astype(bool).reshape(shape)
        return cls(masks=masks, fps=float(z["fps"]), boxes=z["boxes"], start=float(z["start"]),
                   model=str(z["model"]), source=str(z["source"]), grid=int(z["grid"]))


def _frames(path, width, height, fps=None, gray=False, start=None, duration=None, crop=None):
    """Frames from ffmpeg as numpy arrays, scaled to ``width x height``."""
    vf = ([f"crop={crop}"] if crop else []) + [f"scale={width}:{height}"] + ([f"fps={fps}"] if fps else [])
    fmt, ch = ("gray", 1) if gray else ("rgb24", 3)
    cmd = ["ffmpeg", "-v", "error"] + (["-ss", str(start)] if start else []) + ["-i", str(path)]
    cmd += (["-t", str(duration)] if duration else []) + ["-vf", ",".join(vf), "-f", "rawvideo", "-pix_fmt", fmt, "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = width * height * ch
    try:
        while True:
            b = p.stdout.read(size)
            if len(b) < size:
                break
            a = np.frombuffer(b, np.uint8)
            yield a.reshape(height, width, ch) if ch == 3 else a.reshape(height, width)
    finally:
        if p.poll() is None:      # stopped early: end ffmpeg quietly rather than break its pipe
            p.kill()
        p.stdout.close()
        p.wait()


def _size(path, width, crop=None):
    from musicalgestures._utils import get_widthheight
    W, H = get_widthheight(str(path))
    if crop:
        W, H = (int(v) for v in crop.split(":")[:2])
    return width, max(2, int(round(width * H / W / 2)) * 2)


def _box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _yolo_people(model, min_score):
    def detect(img):
        r = model(img, classes=[0], conf=min_score, verbose=False)[0]
        b = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
        return b[np.argsort(b[:, 0])]
    return detect


def track_masks(filename, boxes=None, *, fps: float = 2.0, width: int = 960, grid: int = 4,
                chunk_s: float = 60.0, redetect: bool = True, probes=(20.0, 40.0, 60.0, 80.0),
                start: float | None = None, duration: float | None = None, crop: str | None = None,
                model: str = "facebook/sam2.1-hiera-small", detector="yolo11m.pt",
                min_score: float = 0.25, min_iou: float = 0.3, device: str = "cuda",
                target_name: str | None = None, verbose: bool = True) -> MaskTrack:
    """Follow each object (by default each person) through a video with SAM 2.

    Frames are decoded at `fps` samples per second and `width` pixels. Without `boxes`, people are
    detected on the frames at `probes` seconds and the frame with most detections prompts SAM 2.
    SAM 2 then follows each object forward and backward from that frame in chunks of `chunk_s`
    seconds. Each chunk starts from the last masks of the one before; with `redetect`, people are
    detected again at each chunk start and a detection that overlaps a carried box by `min_iou`
    (intersection over union) or more replaces it, which keeps masks from drifting onto the floor
    or a body part over a long recording. Masks are stored on a grid `grid` times coarser than
    the decoded frames.

    The defaults suit people filmed by a fixed camera: two samples a second follow dance, and the
    one-minute chunk keeps memory flat for recordings of an hour or more. A GPU is needed in
    practice: on a laptop RTX GPU the tracking ran at about six samples a second, so a minute of
    video in about 20 seconds at the default rate.

    Args:
        filename: The video.
        boxes: ``(objects, 4)`` prompt boxes ``x1, y1, x2, y2`` normalised to 0..1, on the frame
            at ``probes[0]`` seconds. ``None`` detects people instead.
        fps: Mask samples per second.
        width: Decoding width in pixels; height follows the aspect ratio.
        grid: Masks are stored at ``width / grid`` pixels wide.
        chunk_s: Seconds per tracking chunk.
        redetect: Refresh carried boxes from new detections at each chunk start.
        probes: Seconds (from `start`) at which to look for people to prompt from.
        start: Where the span of the video to track begins, in seconds.
        duration: Length of the span to track, in seconds.
        crop: An ffmpeg crop ``w:h:x:y`` in source pixels, applied before scaling (one view of a
            split-screen recording, for example).
        model: The SAM 2 checkpoint on Hugging Face.
        detector: The YOLO weights for person detection (the ``yolo`` extra), or a function
            that takes an RGB frame and returns ``(n, 4)`` pixel boxes ``x1, y1, x2, y2``.
        min_score: Lowest detection confidence counted as a person. The default is low because
            dancers in a dark room with stage lights score low; check the count printed at the
            start against the number of people present, and give `boxes` when it is wrong.
        min_iou: Lowest overlap for a new detection to replace a carried box.
        device: ``"cuda"``; SAM 2 on a CPU is too slow for video of any length.
        target_name: Where to save the track (``.npz``). Defaults to ``<video>_masks.npz``.
        verbose: Print progress.

    Returns:
        MaskTrack: the masks, also saved to `target_name`.
    """
    try:
        import torch
        import huggingface_hub  # noqa: F401  (SAM 2 fetches its checkpoint with it)
        from sam2.build_sam import build_sam2_video_predictor_hf
    except ImportError as e:
        raise ImportError(f"track_masks needs SAM 2 and PyTorch: {SAM2_INSTALL}") from e
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("track_masks needs a CUDA GPU; SAM 2 on a CPU is too slow for video.")
    from PIL import Image
    from scipy.optimize import linear_sum_assignment

    W, H = _size(filename, width, crop)
    h, w = H // grid, W // grid
    detect = None
    if callable(detector):
        detect = detector
    elif boxes is None or redetect:
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise ImportError("person detection needs the yolo extra: pip install musicalgestures[yolo]") from e
        detect = _yolo_people(YOLO(detector), min_score)
    step = int(round(chunk_s * fps))
    find = detect if detect is not None else (lambda img: np.zeros((0, 4)))

    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)
        for k, f in enumerate(_frames(filename, W, H, fps=fps, start=start, duration=duration, crop=crop)):
            Image.fromarray(f).save(tmp / f"{k:06d}.jpg", quality=92)
        jpgs = sorted(tmp.glob("*.jpg"))
        if not jpgs:
            raise ValueError(f"no frames decoded from {filename}")
        load = lambda k: np.array(Image.open(jpgs[k]))
        usable = [p for p in probes if p * fps < len(jpgs)] or [0.0]
        if boxes is None:
            k0, prompt = max(((int(p * fps), find(load(int(p * fps)))) for p in usable), key=lambda x: len(x[1]))
            if not len(prompt):
                raise ValueError(f"no person found at {usable} s; give boxes instead")
        else:
            k0 = int(usable[0] * fps)
            prompt = np.asarray(boxes, float) * [W, H, W, H]
        P = len(prompt)
        if verbose:
            print(f"track_masks: {P} objects at {k0 / fps:.0f} s; {len(jpgs)} samples at {fps} fps", flush=True)
        pred = build_sam2_video_predictor_hf(model, device=device)
        masks = np.zeros((len(jpgs), P, h, w), bool)

        def bbox(m, fallback):
            ys, xs = np.nonzero(m)
            return fallback if len(xs) < 4 else np.array([xs.min() * grid, ys.min() * grid,
                                                          (xs.max() + 1) * grid, (ys.max() + 1) * grid], float)

        refreshed = 0
        for direction in (1, -1):
            cur = prompt.copy()
            edges = range(k0, len(jpgs), step) if direction == 1 else range(k0, -1, -step)
            for c0 in edges:
                c1 = min(len(jpgs), c0 + step) if direction == 1 else max(-1, c0 - step)
                idx = list(range(c0, c1, direction))
                if not idx:
                    continue
                if redetect and c0 != k0:
                    det = find(load(idx[0]))
                    if len(det):
                        iou = np.array([[_box_iou(c, d) for d in det] for c in cur])
                        r, c = linear_sum_assignment(-iou)
                        ok = iou[r, c] >= min_iou
                        cur[r[ok]] = det[c[ok]]
                        refreshed += int(ok.sum())
                cdir = tmp / f"chunk{direction:+d}_{c0:06d}"
                cdir.mkdir()
                for j, k in enumerate(idx):
                    (cdir / f"{j:06d}.jpg").symlink_to(jpgs[k])
                with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
                    state = pred.init_state(str(cdir), offload_video_to_cpu=True, offload_state_to_cpu=True)
                    for j, b in enumerate(cur):
                        pred.add_new_points_or_box(state, frame_idx=0, obj_id=j, box=b)
                    for fi, ids, logits in pred.propagate_in_video(state, start_frame_idx=0):
                        m = (logits[:, 0] > 0).float()
                        m = torch.nn.functional.interpolate(m[:, None], size=(h, w), mode="area")[:, 0] > 0.5
                        for jj, oid in enumerate(ids):
                            masks[idx[fi], oid] = m[jj].cpu().numpy()
                    pred.reset_state(state)
                    del state
                if device == "cuda":
                    torch.cuda.empty_cache()
                cur = np.array([bbox(masks[idx[-1], j], cur[j]) for j in range(P)])
                if verbose:
                    print(f"track_masks: samples {min(idx)} to {max(idx)} done", flush=True)
    if verbose and redetect:
        print(f"track_masks: {refreshed} boxes refreshed from detections at chunk starts", flush=True)
    track = MaskTrack(masks=masks, fps=fps, boxes=prompt / [W, H, W, H], start=float(start or 0.0),
                      model=model, source=str(filename), grid=grid)
    if target_name is None:
        target_name = str(Path(filename).with_suffix("")) + "_masks.npz"
    track.save(target_name)
    return track


def mask_holding(track: MaskTrack, max_jump: float = 0.25, merged: float = 0.5, drift: float = 4.0) -> dict:
    """Where each mask can be trusted to be its object.

    A sample is counted bad for an object when its mask is empty (lost); when its centre moves
    more than `max_jump` of the frame width in one second, scaled to the sample interval (jump);
    when it shares half or more of its pixels with another mask (`merged`, where identities can
    swap); or when its area is under ``1/drift`` or over `drift` times the area of its prompt box
    (drift: a mask that has slid onto a foot or spread over the floor without becoming empty).
    The defaults are for people; the jump limit allows a dancer to cross a quarter of the frame in
    a second. Counts miss what a look does not: check a sheet of masks drawn over the video too.

    Returns:
        dict: per object, ``lost``, ``merged`` and ``drift`` (shares of samples), ``jumps`` (count),
        ``longest_clean_s`` (longest run of good samples, in seconds) and ``bad`` (the
        ``(samples, objects)`` boolean array behind them).
    """
    area = track.area()
    cx, cy = track.centroid()
    lost = area == 0
    jump = np.zeros_like(lost)
    jump[1:] = np.hypot(np.diff(cx, axis=0), np.diff(cy, axis=0) * (track.masks.shape[2] / track.masks.shape[3])) \
        > max_jump / track.fps
    jump &= ~np.isnan(cx)
    merge = track.overlap().max(axis=2) >= merged
    b = track.boxes
    box_area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    drifted = ~lost & ((area < box_area / drift) | (area > box_area * drift))
    bad = lost | jump | merge | drifted
    longest = []
    for p in range(bad.shape[1]):
        best = run = 0
        for x in bad[:, p]:
            run = 0 if x else run + 1
            best = max(best, run)
        longest.append(best / track.fps)
    return dict(lost=lost.mean(0), jumps=jump.sum(0), merged=merge.mean(0), drift=drifted.mean(0),
                longest_clean_s=np.array(longest), bad=bad)


def mask_motion(filename, track: MaskTrack, fps: float = 25.0, width: int | None = None,
                crop: str | None = None) -> dict:
    """Motion inside each object's mask: the mean absolute greyscale frame difference per frame.

    Frames are decoded at `fps` over the span the track covers, at `width` pixels (by default the
    width the masks were tracked at). Each frame difference uses the mask sample nearest in time. The whole-frame difference of the same pass is
    returned beside it, as the reference a per-object series is compared with.

    Returns:
        dict: ``times`` (seconds in the video, one per frame difference), ``motion``
        (``(frames, objects)``, NaN where a mask is empty) and ``whole`` (``(frames,)``).
    """
    width = width or track.masks.shape[3] * track.grid
    W, H = _size(filename, width, crop)
    duration = len(track.masks) / track.fps
    mot, whole, times, prev = [], [], [], None
    for n, g in enumerate(_frames(filename, W, H, fps=fps, gray=True, start=track.start or None,
                                  duration=duration, crop=crop)):
        g = g.astype(np.int16)
        if prev is not None:
            d = np.abs(g - prev)
            t = track.start + n / fps
            row = []
            for j in range(track.n_objects):
                m = track.at(t, j, H, W)
                row.append(float(d[m].mean()) if m.any() else np.nan)
            mot.append(row)
            whole.append(float(d.mean()))
            times.append(t)
        prev = g
    return dict(times=np.array(times), motion=np.array(mot, float).reshape(len(times), track.n_objects),
                whole=np.array(whole))
