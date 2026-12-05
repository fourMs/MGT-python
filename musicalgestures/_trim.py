"""Trim a recording to the performance: cut the start and the end, never the middle.

A recording of a performance usually starts before the playing (setting up, a few words to
the camera) and runs on after it. Some uses, such as an audition video that must be one
unedited take, allow cutting only those two ends. `performance_cut` decides where: from a
lead before the first active span (the first played note, the first step of a dance) to a
tail after the last one, never inside speech that comes before or after, and, for a cut
without re-encoding, on a keyframe. `trim_to_performance` makes the cut with FFmpeg.

What counts as active is the caller's: for a musician, the played notes of a pitch tracker;
for a dancer, motion above a noise floor. Speech spans come from any speech recogniser.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

__all__ = ["performance_cut", "keyframe_times", "trim_to_performance"]


def performance_cut(active, duration: float, avoid=None, keyframes=None, lead: float = 2.0,
                    tail: float = 3.0) -> dict:
    """Where to cut a recording so that it keeps the performance and nothing before or after.

    Args:
        active (list): `(start, end)` spans in seconds of what is performed (played notes).
        duration (float): Length of the recording in seconds.
        avoid (list, optional): `(start, end)` spans that must not be kept at either end
            (speech). The start falls after the last of them that ends before the first
            active span; the end falls before the first that starts after the last one.
        keyframes (array, optional): Keyframe times. With them, the start is the last
            keyframe in the allowed range, as a cut without re-encoding needs; without them,
            the start is exact.
        lead (float): Seconds kept before the first active span (a breath, a bow lift).
            Defaults to 2.
        tail (float): Seconds kept after the last active span (the decay). Defaults to 3.

    Returns:
        dict: `first_s`, `last_end_s`, `avoid_before_ends_s`, `avoid_after_starts_s`,
        `cut_start_s`, `cut_end_s`, `kept_s`, `lead_s`, `tail_s`.

    Raises:
        ValueError: With no active span, or with keyframes but none between the end of the
            speech and the lead, since a cut that keeps speech or clips the first note is
            not a trim of the performance.
    """
    act = [(float(a), float(b)) for a, b in (active or [])]
    if not act:
        raise ValueError("no active span: nothing is performed in this recording")
    first = min(a for a, _ in act)
    last = max(b for _, b in act)
    av = [(float(a), float(b)) for a, b in (avoid or [])]
    before = [b for a, b in av if b <= first]
    after = [a for a, b in av if a >= last]
    talk_end = max(before) if before else 0.0
    talk_next = min(after) if after else None
    # a recording that starts with the playing keeps its start: the lead cannot reach
    # before the first frame
    latest = max(first - float(lead), 0.0)
    if keyframes is not None:
        cands = [float(k) for k in keyframes if talk_end <= float(k) <= latest]
        if not cands:
            raise ValueError(f"no keyframe between the end of the speech ({talk_end:.2f} s) and "
                             f"{latest:.2f} s; lower the lead or re-encode")
        start = max(cands)
    else:
        start = max(talk_end, latest, 0.0)
    end = min(last + float(tail), float(duration))
    if talk_next is not None and end > talk_next:
        end = talk_next
    return dict(first_s=round(first, 2), last_end_s=round(last, 2),
                avoid_before_ends_s=talk_end, avoid_after_starts_s=talk_next,
                cut_start_s=round(start, 3), cut_end_s=round(end, 3),
                kept_s=round(end - start, 2), lead_s=float(lead), tail_s=float(tail))


def keyframe_times(video, start: float, end: float) -> np.ndarray:
    """Times of the video keyframes between `start` and `end` seconds (ffprobe)."""
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v", "-skip_frame", "nokey",
         "-show_entries", "frame=pts_time", "-read_intervals", f"{max(0.0, start)}%{end}",
         "-of", "csv=p=0", str(video)])
    return np.array([float(x) for x in out.split() if x.strip()])


def trim_to_performance(video, out, active, avoid=None, lead: float = 2.0, tail: float = 3.0,
                        precise: bool = False, dry_run: bool = False, search_s: float = 15.0) -> dict:
    """Cut a video to the performance, at the start and the end only.

    Args:
        video: Source video.
        out: Output path. Never the source.
        active (list): `(start, end)` spans of what is performed; see `performance_cut`.
        avoid (list, optional): Speech spans; see `performance_cut`.
        lead (float): Seconds kept before the first active span. Defaults to 2.
        tail (float): Seconds kept after the last one. Defaults to 3.
        precise (bool): Re-encode so the start is exact. Defaults to False: a stream copy,
            which keeps the original quality and starts on the keyframe before the lead.
        dry_run (bool): Decide the cut and return it without writing. Defaults to False.
        search_s (float): How far before the first active span to look for keyframes.
            Defaults to 15.

    Returns:
        dict: As `performance_cut`, plus `video`, `output`, `duration_s`, `removed_start_s`,
        `removed_end_s` and `mode`. Also written beside the output as `<stem>_trim.json`
        unless `dry_run`.
    """
    video, out = Path(video), Path(out)
    if out.resolve() == video.resolve():
        raise ValueError("the output must not be the source video")
    dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                         "-of", "csv=p=0", str(video)]))
    first = min(float(a) for a, _ in active)
    keys = None if precise else keyframe_times(video, first - search_s, first + 1)
    cut = performance_cut(active, dur, avoid=avoid, keyframes=keys, lead=lead, tail=tail)
    cut.update(video=video.name, output=out.name, duration_s=round(dur, 3),
               removed_start_s=round(cut["cut_start_s"], 2),
               removed_end_s=round(dur - cut["cut_end_s"], 2),
               mode="re-encode" if precise else "stream copy")
    if dry_run:
        return cut
    out.parent.mkdir(parents=True, exist_ok=True)
    a, b = cut["cut_start_s"], cut["cut_end_s"]
    if precise:
        cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{a:.3f}", "-i", str(video), "-t", f"{b - a:.3f}",
               "-c:v", "libx264", "-crf", "16", "-preset", "slow", "-c:a", "aac", "-b:a", "256k",
               "-movflags", "+faststart", str(out)]
    else:
        cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{a:.3f}", "-i", str(video), "-t", f"{b - a:.3f}",
               "-c", "copy", "-map", "0", "-avoid_negative_ts", "make_zero", "-movflags", "+faststart",
               str(out)]
    subprocess.run(cmd, check=True)
    (out.parent / f"{out.stem}_trim.json").write_text(json.dumps(cut, indent=1))
    return cut
