#!/usr/bin/env python
"""Figures for wiki chapters 12 (Segmentation and Annotation), 13 (Sound-Movement Analysis
Toolkit), 14 (Working with ambiscape), 16 (Eye Tracking, Events and the Canvas) and 18
(Surveying a Lot of Material).

Every figure comes from the real toolbox function, run on the two bundled examples
(``dancer.avi``, silent in content but with a sound track, and ``pianist.avi``, with
sound). Where an example cannot show a function, the input is synthetic, seeded and says
so in the figure itself: a stationary accelerometer, a respiration belt, a short strike,
a Pupil Labs export, a painted canvas and a score track. MGT writes beside its input, so
the examples are copied into a work folder first.

Outputs are PNG files named ``wiki_*.png`` in ``docs/images/examples/``. Run from the repo
root with the toolbox venv:

    .venv/bin/python scripts/generate_wiki_figures_annotation.py [--only NAME[,NAME...]]
        [--work DIR]

Names: tracks, segments, elan, scoretrack, plate, align, trim, soundscape, qom, accel,
audiofeatures, strikes, sway, respiration, joint, syncdelay, events, gaze, canvas, codecs.

MediaPipe (``qom``) runs in this process; ultralytics is never imported here. Nothing in
this script needs a GPU, the network or a package outside the toolbox venv.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "docs", "images", "examples")
WORK = os.environ.get("WIKI_ANNOTATION_WORK", os.path.join(REPO, "_wiki_annotation_tmp"))
EXAMPLES = os.path.join(REPO, "musicalgestures", "examples")

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"
BLUE = "#2a78d6"
AQUA = "#1baf7a"
YELLOW = "#eda100"
RED = "#e34948"
PURPLE = "#7b4fc4"
MAX_WIDTH = 1200
MAX_BYTES = 400 * 1024
SYNTH = "synthetic"


# ---------------------------------------------------------------------------
# Plumbing
# ---------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _style(ax, title=None):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)
    if title:
        ax.set_title(title, color=INK, fontsize=9, loc="left")


def _figure(w, h):
    fig = _plt().figure(figsize=(w, h), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    return fig


def _save(fig, name):
    path = os.path.join(WORK, f"_{name}")
    fig.savefig(path, facecolor=SURFACE, dpi=150, bbox_inches="tight")
    _plt().close(fig)
    publish_png(path, name)


def publish_png(src: str, name: str) -> None:
    """Copy a PNG to the docs, at most MAX_WIDTH px wide, quantised if above MAX_BYTES."""
    from PIL import Image
    dst = os.path.join(OUT, name)
    im = Image.open(src)
    im = im.convert("RGB") if im.mode not in ("RGB", "L") else im
    if im.width > MAX_WIDTH:
        im = im.resize((MAX_WIDTH, round(im.height * MAX_WIDTH / im.width)), Image.LANCZOS)
    im.save(dst, optimize=True)
    if os.path.getsize(dst) > MAX_BYTES:
        im.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) \
            .save(dst, optimize=True)
    w, h = Image.open(dst).size
    print(f"  -> {os.path.relpath(dst, REPO)} ({w}x{h}, {os.path.getsize(dst) / 1024:.0f} KB)")


def video(name: str) -> str:
    """The example copied into WORK (MGT writes beside its input)."""
    os.makedirs(WORK, exist_ok=True)
    dst = os.path.join(WORK, name)
    if not os.path.exists(dst):
        shutil.copy(os.path.join(EXAMPLES, name), dst)
    return dst


def audio_mono(name: str, sr: int, t0: float = 0.0, dur: float | None = None) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-ss", str(t0), "-i", video(name)]
    if dur:
        cmd += ["-t", str(dur)]
    cmd += ["-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32)


def frames_gray(name: str, fps: float, width: int) -> np.ndarray:
    import cv2
    cap = cv2.VideoCapture(video(name))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, int(round(src_fps / fps)))
    out, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            out.append(cv2.resize(g, (width, int(g.shape[0] * width / g.shape[1]))))
        i += 1
    cap.release()
    return np.array(out)


def tracks(name: str) -> dict:
    """extract_tracks on the copy, once; returns the dict plus qom and absolute dir."""
    from musicalgestures._tracks import extract_tracks, build_pyramid
    v = video(name)
    stem = os.path.splitext(os.path.basename(v))[0]
    adir = os.path.join(WORK, "analysis", stem)
    if not os.path.exists(os.path.join(adir, "tracks.json")):
        cwd = os.getcwd()
        os.chdir(WORK)
        try:
            extract_tracks(v, progress=False)
            build_pyramid(os.path.join("analysis", stem))
            build_pyramid(os.path.join("analysis", stem), which="motiongram_v")
        finally:
            os.chdir(cwd)
    import json
    info = json.load(open(os.path.join(adir, "tracks.json")))
    info["analysis_dir"] = adir
    info["qom_array"] = np.fromfile(os.path.join(adir, info["qom"]), dtype=np.float32)
    return info


def strip(info: dict, which: str, t0=0.0, t1=None, max_columns=1200):
    from musicalgestures._tracks import read_columns
    a, fs = read_columns(info["analysis_dir"], t0, t1, max_columns=max_columns, which=which)
    return a.T, fs


def spans_on(ax, spans, colour, alpha=0.35, y0=0.0, y1=1.0, label=None):
    for i, s in enumerate(spans):
        ax.axvspan(s.start, s.end, ymin=y0, ymax=y1, color=colour, alpha=alpha, lw=0,
                   label=label if i == 0 else None)


def lanes(ax, rows, t_max, colours=None):
    """Draw named lanes of (start, end) spans."""
    colours = colours or [BLUE, AQUA, YELLOW, RED, PURPLE]
    for i, (name, spans) in enumerate(rows):
        y = len(rows) - 1 - i
        for s, e in spans:
            ax.add_patch(_plt().Rectangle((s, y + 0.15), max(e - s, t_max / 700), 0.7,
                                          color=colours[i % len(colours)], lw=0, alpha=0.9))
    ax.set_ylim(0, len(rows))
    ax.set_yticks([len(rows) - 1 - i + 0.5 for i in range(len(rows))])
    ax.set_yticklabels([f"{n}  ({len(s)})" for n, s in rows])
    ax.set_xlim(0, t_max)
    ax.grid(axis="x", color=GRID, lw=0.5)


# ---------------------------------------------------------------------------
# Chapter 12
# ---------------------------------------------------------------------------
def make_tracks() -> None:
    from musicalgestures._tracks import check_tracks
    info = tracks("pianist.avi")
    chk = check_tracks(info["analysis_dir"])
    dur, fs = info["duration_s"], info["fps"]
    q = info["qom_array"]
    t = np.arange(len(q)) / fs
    vg, _ = strip(info, "videogram_v", max_columns=1400)
    mg_full, _ = strip(info, "motiongram_v", max_columns=1400)
    z0, z1 = 40.0, 50.0
    mg_zoom, _ = strip(info, "motiongram_v", z0, z1, max_columns=1400)
    vg_zoom, _ = strip(info, "videogram_v", z0, z1, max_columns=1400)

    fig = _figure(8, 7.4)
    gs = fig.add_gridspec(5, 1, height_ratios=[1.0, 1.0, 1.0, 0.25, 1.0], hspace=0.5)
    a = fig.add_subplot(gs[0]); _style(a, "pianist.avi: quantity of motion, one pass over the file")
    a.plot(t, q / q.max(), color=INK, lw=0.5); a.set_xlim(0, dur); a.set_ylabel("QoM")
    a.axvspan(z0, z1, color=YELLOW, alpha=0.4, lw=0)
    for k, (arr, ttl) in enumerate([(vg, "videogram (y): row means of the picture"),
                                    (mg_full, "motiongram (y): row means of the motion frame")]):
        ax = fig.add_subplot(gs[1 + k]); _style(ax, ttl)
        ax.imshow(arr, aspect="auto", cmap="gray" if k == 0 else "magma",
                  extent=[0, dur, arr.shape[0], 0], interpolation="nearest",
                  vmax=None if k == 0 else np.percentile(arr, 99.5))
        ax.set_ylabel("image row"); ax.set_xlim(0, dur)
        ax.axvspan(z0, z1, color=YELLOW, alpha=0.25, lw=0)
        if k == 0:
            ax.tick_params(labelbottom=False)
    a.tick_params(labelbottom=False)
    ax = fig.add_subplot(gs[3]); ax.axis("off")
    ax.text(0, 0.5, f"read_columns({z0:.0f} s to {z1:.0f} s): the same files, a different range, no further pass over the video",
            fontsize=8, color=MUTED, va="center")
    ax = fig.add_subplot(gs[4]); _style(ax, f"motiongram (y), {z0:.0f}-{z1:.0f} s, read from the pyramid at {mg_zoom.shape[1]} columns")
    ax.imshow(mg_zoom, aspect="auto", cmap="magma", extent=[z0, z1, mg_zoom.shape[0], 0],
              interpolation="nearest", vmax=np.percentile(mg_zoom, 99.5))
    ax.set_xlabel("time (s)"); ax.set_ylabel("image row")
    fig.suptitle(f"check_tracks: preallocated {chk['preallocated']} frames, last non-zero frame "
                 f"{chk['last_nonzero']}, marker gaps {len(chk['marker_gaps'])}", fontsize=8,
                 color=MUTED, y=0.94)
    _save(fig, "wiki_extract_tracks.png")


def _robust_spans(q, fs, **kw):
    from musicalgestures._actions import segment_actions
    return segment_actions(q, fs, **kw)


def make_segments() -> None:
    info = tracks("dancer.avi")
    q = info["qom_array"].astype(float)
    fs, dur = info["fps"], info["duration_s"]
    t = np.arange(len(q)) / fs
    from musicalgestures._actions import segment_actions
    mm = segment_actions(q, fs, threshold=0.15, min_duration=0.5, min_gap=0.3)
    rb = segment_actions(q, fs, threshold=0.15, min_duration=0.5, min_gap=0.3,
                         range_mode="robust", range_percentiles=(50.0, 99.0))
    coarse = segment_actions(q, fs, threshold=0.15, min_duration=3.0, min_gap=1.0,
                             range_mode="robust", range_percentiles=(50.0, 99.0))
    mg_full, _ = strip(info, "motiongram_v", max_columns=1400)
    lo, hi = np.percentile(q, 50), np.percentile(q, 99)
    lo1, hi1 = np.percentile(q, 1), np.percentile(q, 99)
    fig = _figure(8, 6)
    gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.5, 0.9], hspace=0.45)
    ax = fig.add_subplot(gs[0]); _style(ax, "dancer.avi: motiongram (y)")
    ax.imshow(mg_full, aspect="auto", cmap="magma", extent=[0, dur, mg_full.shape[0], 0],
              vmax=np.percentile(mg_full, 99.5), interpolation="nearest")
    ax.set_xlim(0, dur); ax.set_ylabel("image row"); ax.tick_params(labelbottom=False)
    ax = fig.add_subplot(gs[1]); _style(ax, "quantity of motion and the level a span must exceed (threshold 0.15 of the range)")
    ax.plot(t, q, color=INK, lw=0.6)
    ax.axhline(lo1 + 0.15 * (hi1 - lo1), color=MUTED, ls="--", lw=1, label="range from the 1st percentile (default)")
    ax.axhline(lo + 0.15 * (hi - lo), color=RED, ls="--", lw=1, label="range from the median, range_percentiles=(50, 99)")
    ax.set_xlim(0, dur); ax.set_ylabel("QoM"); ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax.tick_params(labelbottom=False)
    ax = fig.add_subplot(gs[2]); _style(ax, "segment_actions(): spans found")
    lanes(ax, [("1st-99th pct", [(s.start, s.end) for s in mm]),
               ("median-99th pct", [(s.start, s.end) for s in rb]),
               ("min_duration 3 s", [(s.start, s.end) for s in coarse])], dur,
          colours=[MUTED, RED, BLUE])
    ax.set_xlabel("time (s)")
    _save(fig, "wiki_segment_actions.png")


def pianist_hierarchy():
    """phrase, action and note levels on pianist.avi: motion spans at two scales and the
    note onsets heard in the audio."""
    import musicalgestures as mg
    from musicalgestures._actions import Action, segment_actions
    from musicalgestures._hierarchy import Hierarchy
    info = tracks("pianist.avi")
    q, fs = info["qom_array"].astype(float), info["fps"]
    kw = dict(range_mode="robust", range_percentiles=(50.0, 99.0))
    phrases = segment_actions(q, fs, threshold=0.15, min_duration=3.0, min_gap=1.0, **kw)
    actions = segment_actions(q, fs, threshold=0.15, min_duration=0.3, min_gap=0.1, **kw)
    y = audio_mono("pianist.avi", 22050)
    on = mg.energy_onsets(y, 22050)
    notes = [Action(start=float(t), end=float(t) + 0.15, source="energy_onsets") for t in on]
    return info, Hierarchy(levels={"phrase": phrases, "action": actions, "note": notes})


def _eaf_tiers(path):
    import xml.etree.ElementTree as ET
    root = ET.parse(path).getroot()
    return [(t.get("TIER_ID"), t.get("PARENT_REF"), t.get("LINGUISTIC_TYPE_REF"))
            for t in root.iter("TIER")]


def _eaf_excerpt(path, tier, n_lines):
    """The lines of one TIER element of the file as written, first annotation only."""
    lines = open(path, encoding="utf-8").read().splitlines()
    i = next(k for k, l in enumerate(lines) if f'TIER_ID="{tier}"' in l)
    j = next(k for k in range(i, len(lines)) if "</ANNOTATION>" in lines[k])
    return [l.rstrip() for l in lines[i:j + 1]][:n_lines] + [" ..."]


def make_elan() -> None:
    from musicalgestures._annotate import to_elan, from_elan
    from musicalgestures._hierarchy import Hierarchy
    info, h = pianist_hierarchy()
    flat = os.path.join(WORK, "pianist_flat.eaf")
    nested = os.path.join(WORK, "pianist_nested.eaf")
    to_elan(h, video("pianist.avi"), flat, nest=False,
            vocabularies={"quality": ["light", "heavy", "sudden", "sustained"]})
    to_elan(Hierarchy(levels={k: h.levels[k] for k in ("phrase", "action")}),
            video("pianist.avi"), nested, nest=True)
    back = from_elan(flat)           # what an ELAN user opens is what is read back here
    rows = [(k, [(a.start, a.end) for a in back.levels[k]]) for k in ("phrase", "action", "note")]
    z0, z1 = 36.0, 56.0
    mg_zoom, _ = strip(info, "motiongram_v", z0, z1, max_columns=1000)

    fig = _figure(10, 5.2)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1], height_ratios=[1, 1.15], hspace=0.3, wspace=0.06)
    a = fig.add_subplot(gs[0, 0]); _style(a, f"pianist.avi, {z0:.0f}-{z1:.0f} s: y-motiongram")
    a.imshow(mg_zoom, aspect="auto", cmap="magma", extent=[z0, z1, mg_zoom.shape[0], 0],
             vmax=np.percentile(mg_zoom, 99.5), interpolation="nearest")
    a.set_ylabel("image row"); a.tick_params(labelbottom=False)
    b = fig.add_subplot(gs[1, 0], sharex=a); _style(b, "tiers of the file, read back with from_elan")
    lanes(b, [(n, [(s0, e0) for s0, e0 in sp if e0 > z0 and s0 < z1]) for n, sp in rows], z1,
          colours=[BLUE, AQUA, YELLOW])
    b.set_xlim(z0, z1); b.set_xlabel("time (s)")
    b.set_yticklabels([f"{n}  ({len(sp)} in file)" for n, sp in rows])
    t = fig.add_subplot(gs[:, 1]); t.axis("off")
    txt = ["nest=False, tiers in the file:"]
    txt += [f"  {n}" + (f"  (parent {p})" if p else "") for n, p, _ in _eaf_tiers(flat)]
    txt += ["", "nest=True (phrase and action):"]
    txt += [f"  {n}" + (f"  (parent {p})" if p else "") for n, p, _ in _eaf_tiers(nested)]
    txt += ["", "first annotation of the phrase tier:"]
    txt += _eaf_excerpt(flat, "phrase", 7)
    t.text(0, 1, "\n".join(txt), family="monospace", fontsize=6.3, va="top", color=INK)
    _save(fig, "wiki_elan_export.png")


def make_scoretrack() -> None:
    """A synthetic score track: the point is where a threshold sits, not the audio."""
    from musicalgestures._voice import spans_from_probabilities
    rng = np.random.default_rng(7)
    hop, n = 1.0, 600
    base = rng.beta(1.2, 18.0, n)                      # low scores everywhere
    for c in (90, 210, 215, 330, 331, 332, 455, 520):  # a few real bursts, still low
        base[c:c + 3] += rng.uniform(0.12, 0.26, len(base[c:c + 3]))
    t = np.arange(n) * hop
    fixed = spans_from_probabilities(base, hop, threshold=0.6, min_speech_s=1.0)
    pct = float(np.percentile(base, 97))
    dist = spans_from_probabilities(base, hop, threshold=pct, min_speech_s=1.0)
    fig = _figure(8, 3.6)
    gs = fig.add_gridspec(2, 1, height_ratios=[2.2, 1], hspace=0.15)
    a = fig.add_subplot(gs[0]); _style(a, f"{SYNTH} score track: a fixed threshold of 0.6 against one taken from the distribution")
    a.plot(t, base, color=INK, lw=0.7)
    a.axhline(0.6, color=MUTED, ls="--", lw=1, label=f"fixed 0.6: {len(fixed)} spans")
    a.axhline(pct, color=RED, ls="--", lw=1, label=f"97th percentile ({pct:.2f}): {len(dist)} spans")
    a.set_ylim(0, 0.7); a.set_xlim(0, t[-1]); a.set_ylabel("score"); a.tick_params(labelbottom=False)
    a.legend(fontsize=7, frameon=False, loc="upper right")
    b = fig.add_subplot(gs[1], sharex=a); _style(b)
    lanes(b, [("fixed", [(s.start, s.end) for s in fixed]), ("percentile", [(s.start, s.end) for s in dist])],
          t[-1], colours=[MUTED, RED])
    b.set_xlabel("time (s)")
    _save(fig, "wiki_score_threshold.png")


def make_plate() -> None:
    import cv2
    from musicalgestures._plate import room_plate, occupancy_track, restless_regions
    v = video("dancer.avi")
    plate, used = room_plate(v)
    idx, occ = occupancy_track(v, plate, every_n=5)
    st = frames_gray("dancer.avi", 5, 320)
    mask = restless_regions(st)
    cap = cv2.VideoCapture(v)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(15 * fps))
    ok, f = cap.read(); cap.release()
    f = cv2.cvtColor(cv2.resize(f, (320, int(f.shape[0] * 320 / f.shape[1]))), cv2.COLOR_BGR2GRAY)
    fig = _figure(10, 3.2)
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.5], wspace=0.12)
    for k, (im, ttl) in enumerate([(f, "a frame (15 s)"), (plate, "room_plate(): per-pixel median"),
                                   (np.abs(f.astype(float) - plate), "difference")]):
        ax = fig.add_subplot(gs[k]); ax.imshow(im, cmap="gray", vmin=0, vmax=255 if k < 2 else 120)
        ax.set_axis_off(); ax.set_title(ttl, fontsize=8, color=INK, loc="left")
    ax = fig.add_subplot(gs[3]); _style(ax)
    ax.plot(np.asarray(idx) / fps, 100 * np.asarray(occ), color=BLUE, lw=1)
    ax.set_xlabel("time (s)"); ax.set_ylabel("% of frame")
    ax.set_title(f"occupancy_track(): how much of the frame is a person\nrestless_regions(): {100 * mask.mean():.1f}% of the pixels",
                 fontsize=8, color=INK, loc="left")
    _save(fig, "wiki_room_plate.png")


def make_align() -> None:
    from musicalgestures._alignment import align_by_audio, envelope_from_audio
    sr = 16000
    ref = audio_mono("pianist.avi", sr)
    t0, d = 20.0, 50.0
    rng = np.random.default_rng(3)
    cut = ref[int(t0 * sr):int((t0 + d) * sr)]
    # the shorter recording is a second device: quieter and noisier
    cut = 0.4 * cut + 0.02 * np.std(ref) * rng.standard_normal(len(cut))
    e_ref, fs = envelope_from_audio(ref, sr, hop_s=0.05)
    e_cut, _ = envelope_from_audio(cut, sr, hop_s=0.05)
    off, r, agree, tried = align_by_audio(e_cut, e_ref, fs=fs)
    fig = _figure(8, 3.2)
    ax = fig.add_subplot(111)
    _style(ax, f"align_by_audio(): a {d:.0f} s cut placed inside the full recording ({SYNTH} second device: quieter, with added noise)")
    tr = np.arange(len(e_ref)) / fs
    ax.plot(tr, e_ref / np.max(e_ref), color=MUTED, lw=0.6, label="long recording, envelope")
    tc = np.arange(len(e_cut)) / fs + off
    ax.plot(tc, -e_cut / np.max(e_cut), color=RED, lw=0.6, label=f"short recording, envelope (mirrored), shifted by {off:.2f} s")
    ax.axhline(0, color=GRID, lw=0.8)
    ax.set_xlabel("time in the long recording (s)"); ax.set_yticks([])
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax.set_xlim(0, tr[-1])
    ax.text(0.01, 0.04, f"{agree} of {tried} probes agree, mean r = {r:.2f}; the cut was taken from {t0:.1f} s",
            transform=ax.transAxes, fontsize=7, color=MUTED)
    _save(fig, "wiki_align_by_audio.png")


def make_trim() -> None:
    import musicalgestures as mg
    info, h = pianist_hierarchy()
    active = [(a.start, a.end) for a in h.levels["phrase"]]
    res = mg.trim_to_performance(video("pianist.avi"), os.path.join(WORK, "pianist_trimmed.mp4"),
                                 active=active, lead=2.0, tail=3.0, dry_run=True, precise=True)
    y = audio_mono("pianist.avi", 8000)
    t = np.arange(len(y)) / 8000
    dur = info["duration_s"]
    fig = _figure(8, 3)
    ax = fig.add_subplot(111)
    _style(ax, "trim_to_performance(): from a lead before the first active span to a tail after the last")
    ax.plot(t, y, color=INK, lw=0.3)
    for i, (s0, e0) in enumerate(active):
        ax.axvspan(s0, e0, color=BLUE, alpha=0.25, lw=0, label="active spans (motion phrases)" if i == 0 else None)
    ax.axvspan(0, res["cut_start_s"], color=RED, alpha=0.18, lw=0)
    ax.axvspan(res["cut_end_s"], dur, color=RED, alpha=0.18, lw=0, label="removed")
    for x in (res["cut_start_s"], res["cut_end_s"]):
        ax.axvline(x, color=RED, lw=1.2)
    ax.set_xlim(0, dur); ax.set_xlabel("time (s)"); ax.set_ylabel("waveform")
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    yt = ax.get_ylim()[1] * 0.92
    ax.text(res["cut_start_s"], yt, f" start {res['cut_start_s']:.1f} s", fontsize=7, color=RED, va="top")
    ax.text(res["cut_end_s"], yt, f"end {res['cut_end_s']:.1f} s ", fontsize=7, color=RED, ha="right", va="top")
    _save(fig, "wiki_trim_to_performance.png")


def make_soundscape() -> None:
    from musicalgestures._soundscape import soundscape_features
    f = soundscape_features(video("pianist.avi"))
    info = tracks("pianist.avi")
    q = info["qom_array"].astype(float)
    per_s = np.array([q[int(k * info["fps"]):int((k + 1) * info["fps"])].mean()
                      for k in range(int(info["duration_s"]))])
    oct_cols = [c for c in f.feature_names if "_oct" in c]
    O = np.array([f[c] for c in oct_cols])
    t = np.asarray(f.times, dtype=float)
    t = t - t[0]                     # seconds from the start of the recording
    fig = _figure(8, 6.2)
    gs = fig.add_gridspec(4, 1, height_ratios=[1, 1, 1.6, 1], hspace=0.3)
    a = fig.add_subplot(gs[0]); _style(a, "soundscape_features('pianist.avi'): level and spectral centroid")
    a.plot(t, f["aud_level_db"], color=BLUE, lw=1); a.set_ylabel("level (dB)", color=BLUE)
    a2 = a.twinx(); a2.plot(t, f["aud_centroid"], color=AQUA, lw=1); a2.set_ylabel("centroid (Hz)", color=AQUA)
    a2.tick_params(labelsize=8, colors=MUTED); a2.spines[["top"]].set_visible(False)
    a.tick_params(labelbottom=False)
    b = fig.add_subplot(gs[1], sharex=a); _style(b, "spectral flatness")
    b.plot(t, f["aud_flatness"], color=PURPLE, lw=1); b.set_ylabel("flatness"); b.tick_params(labelbottom=False)
    c = fig.add_subplot(gs[2], sharex=a); _style(c, f"{len(oct_cols)} octave bands (dB)")
    c.imshow(O, aspect="auto", origin="lower", cmap="magma", extent=[t[0], t[-1], -0.5, len(oct_cols) - 0.5])
    c.set_ylabel("octave band, low to high"); c.tick_params(labelbottom=False)
    d = fig.add_subplot(gs[3], sharex=a); _style(d, "quantity of motion per second, on the same clock")
    d.plot(np.arange(len(per_s)) + 0.5, per_s, color=INK, lw=1); d.set_ylabel("QoM"); d.set_xlabel("time (s)")
    d.set_xlim(0, info["duration_s"])
    _save(fig, "wiki_soundscape_features.png")



# ---------------------------------------------------------------------------
# Chapter 13
# ---------------------------------------------------------------------------
def dancer_pose() -> dict:
    """MediaPipe landmarks of dancer.avi, cached in WORK (MediaPipe only, never ultralytics)."""
    path = os.path.join(WORK, "dancer_pose.npz")
    if not os.path.exists(path):
        import musicalgestures as mg
        r = mg.extract_pose_landmarks(video("dancer.avi"), model_complexity=1)
        np.savez(path, time=r["time"], landmarks=r["landmarks"], fps=r["fps"])
    d = np.load(path)
    return dict(time=d["time"], landmarks=d["landmarks"], fps=float(d["fps"]))


def make_qom() -> None:
    import musicalgestures as mg
    d = dancer_pose()
    lm, fs, t = d["landmarks"][..., :2], d["fps"], d["time"]
    R_WR = 16
    wrist = lm[:, R_WR, :]
    sp, fo = mg.band_limited_qom(np.nan_to_num(wrist, nan=np.nanmean(wrist)), fs)
    groups = {"head": list(range(0, 11)), "arms": [11, 12, 13, 14, 15, 16], "legs": [25, 26, 27, 28]}
    gq = {k: mg.group_qom(np.nan_to_num(lm[:, idx, :], nan=float(np.nanmean(lm))), fs) for k, idx in groups.items()}
    lmf = np.where(np.isnan(lm), np.nanmean(lm), lm)
    pq_mean, pq, fq = mg.pose_qom(lmf, fs)           # (mean QoM, speed envelope, rate)
    nq_mean, nq, _ = mg.normalized_qom(lmf, fs)
    scale = float(mg.body_scale(lmf))
    z = mg.envelope(np.asarray(nq, float), fq, smooth=1.0)
    per_s = mg.bin_series(np.asarray(nq, float), fq, bin_s=1.0)

    fig = _figure(8, 8)
    gs = fig.add_gridspec(4, 1, hspace=0.45)
    a = fig.add_subplot(gs[0]); _style(a, "right wrist: raw position and band_limited_qom() (0.2-5 Hz)")
    a.plot(t, wrist[:, 0], color=BLUE, lw=0.8, label="x (px)"); a.plot(t, wrist[:, 1], color=AQUA, lw=0.8, label="y (px)")
    a.set_ylabel("position (px)"); a.legend(fontsize=7, frameon=False, loc="upper left", ncol=2)
    a2 = a.twinx(); a2.plot(np.arange(len(sp)) / fo, sp, color=RED, lw=0.8)
    a2.set_ylabel("speed (px/s)", color=RED); a2.tick_params(labelsize=8, colors=MUTED)
    a2.spines[["top"]].set_visible(False); a.tick_params(labelbottom=False)
    b = fig.add_subplot(gs[1], sharex=a); _style(b, "group_qom(): speed envelope of a group of landmarks")
    for (k, (qm, q, f_)), c in zip(gq.items(), [BLUE, RED, AQUA]):
        b.plot(np.arange(len(q)) / f_, q, color=c, lw=0.8, label=f"{k}, QoM {qm:.1f} px/s")
    b.set_ylabel("px/s"); b.legend(fontsize=7, frameon=False, ncol=3, loc="upper left"); b.tick_params(labelbottom=False)
    c_ = fig.add_subplot(gs[2], sharex=a)
    _style(c_, f"pose_qom() in px/s and normalized_qom() in body lengths per second (body_scale() = {scale:.0f} px)")
    c_.plot(np.arange(len(pq)) / fq, pq, color=MUTED, lw=0.8, label="pose_qom speed (px/s)")
    c_.set_ylabel("px/s"); c_.tick_params(labelbottom=False)
    c2 = c_.twinx(); c2.plot(np.arange(len(nq)) / fq, nq, color=INK, lw=0.8, label="normalized_qom speed")
    c2.set_ylabel("body lengths/s"); c2.tick_params(labelsize=8, colors=MUTED); c2.spines[["top"]].set_visible(False)
    d_ = fig.add_subplot(gs[3], sharex=a); _style(d_, "envelope() (z-scored) and bin_series() (one value per second) of normalized_qom()")
    d_.plot(np.arange(len(z)) / fq, z, color=PURPLE, lw=0.9, label="envelope, smooth = 1 s")
    zb = (per_s - per_s.mean()) / per_s.std()
    d_.step(np.arange(len(per_s)) + 0.5, zb, where="mid", color=INK, lw=0.8, alpha=0.7, label="bin_series, 1 s (z-scored here)")
    d_.set_ylabel("z"); d_.set_xlabel("time (s)"); d_.legend(fontsize=7, frameon=False, ncol=2, loc="upper left")
    a.set_xlim(0, t[-1])
    _save(fig, "wiki_qom_functions.png")


def make_accel() -> None:
    import musicalgestures as mg
    rng = np.random.default_rng(11)
    fs, n = 100.0, 6000
    t = np.arange(n) / fs
    g = 9.80665
    # one identical tiny motion, band-limited, seen by six devices that differ in calibration and tilt
    from scipy import signal
    sos = signal.butter(2, [0.3, 3.0], "band", fs=fs, output="sos")
    motion = signal.sosfiltfilt(sos, rng.standard_normal((n, 3)), axis=0)
    motion *= 0.05 / motion.std()                        # m/s^2
    gains = [-0.07, -0.04, 0.0, 0.04, 0.08, 0.13]     # each device's constant offset, in g
    raw, spd = [], []
    for k, gain in enumerate(gains):
        tilt = rng.uniform(-0.4, 0.4, 2)
        v = np.array([np.sin(tilt[0]), np.sin(tilt[1]), np.cos(tilt[0]) * np.cos(tilt[1])])
        v /= np.linalg.norm(v)
        acc = g * v * (1.0 + gain) + motion
        raw.append(np.linalg.norm(acc, axis=1).mean() / g)
        spd.append(1000 * mg.accel_to_speed(acc, fs).mean())
    fig = _figure(8, 3.4)
    gs = fig.add_gridspec(1, 2, wspace=0.3)
    a = fig.add_subplot(gs[0]); _style(a, "mean of the raw norm (g)")
    a.bar(range(len(gains)), raw, color=MUTED); a.axhline(1.0, color=RED, lw=1, ls="--")
    a.text(len(gains) - 0.5, 1.003, "1 g", color=RED, fontsize=7, ha="right")
    a.set_ylim(0.88, 1.17); a.set_ylabel("g"); a.set_xlabel("device")
    b = fig.add_subplot(gs[1]); _style(b, "accel_to_speed(), mean speed")
    b.bar(range(len(gains)), spd, color=BLUE); b.set_ylim(0, max(spd) * 1.3)
    b.set_ylabel("mm/s"); b.set_xlabel("device")
    fig.suptitle(f"{SYNTH}: six devices record the same still body; only a constant offset differs", fontsize=8.5, color=INK, y=1.02)
    _save(fig, "wiki_accel_trap.png")


def make_audiofeatures() -> None:
    import musicalgestures as mg
    sr = 22050
    t0, d = 30.0, 12.0
    y = audio_mono("pianist.avi", sr, t0, d)
    env, rate = mg.rms_envelope(y, sr)
    onsets = mg.energy_onsets(y, sr)
    flux, ft = mg.spectral_flux(y, sr)
    fon = mg.spectral_flux_onsets(y, sr)
    tt = np.arange(len(y)) / sr
    fig = _figure(8, 5.6)
    gs = fig.add_gridspec(3, 1, hspace=0.45)
    a = fig.add_subplot(gs[0]); _style(a, f"pianist.avi, {t0:.0f}-{t0 + d:.0f} s: waveform")
    a.plot(tt, y, color=INK, lw=0.3); a.set_xlim(0, d); a.tick_params(labelbottom=False)
    b = fig.add_subplot(gs[1], sharex=a); _style(b, f"rms_envelope() and energy_onsets() ({len(onsets)} onsets)")
    b.plot(np.arange(len(env)) / rate, env, color=BLUE, lw=0.9)
    b.vlines(onsets, 0, env.max(), color=RED, lw=0.7, alpha=0.8); b.set_ylabel("RMS")
    b.tick_params(labelbottom=False)
    c = fig.add_subplot(gs[2], sharex=a); _style(c, f"spectral_flux() and spectral_flux_onsets() ({len(fon)} onsets)")
    c.plot(ft, flux, color=AQUA, lw=0.9); c.vlines(fon, 0, flux.max(), color=RED, lw=0.7, alpha=0.8)
    c.set_ylabel("flux"); c.set_xlabel("time (s)")
    _save(fig, "wiki_audio_onsets.png")


def make_strikes() -> None:
    """Two synthetic strikes with a known decay, for t60_backward_decay and attack_spectral_centroid."""
    import musicalgestures as mg
    from scipy import signal
    sr, rng = 22050, np.random.default_rng(5)
    n = int(1.6 * sr)
    tt = np.arange(n) / sr
    t60_true = 0.6
    decay = np.exp(-6.9078 * tt / t60_true)
    out = {}
    for name, cutoff in (("damped strike (low centroid)", 800), ("open strike (high centroid)", 5000)):
        x = rng.standard_normal(n)
        sos = signal.butter(2, cutoff, "low", fs=sr, output="sos")
        x = signal.sosfilt(sos, x) * decay
        x = np.r_[np.zeros(int(0.1 * sr)), x[:n - int(0.1 * sr)]]
        out[name] = x / np.abs(x).max()
    fig = _figure(8, 3.6)
    gs = fig.add_gridspec(1, 2, wspace=0.28)
    for k, (name, x) in enumerate(out.items()):
        env, rate = mg.rms_envelope(x, sr)
        db = 20 * np.log10(env / env.max() + 1e-9)
        t60, span = mg.t60_backward_decay(x, sr)
        cen = mg.attack_spectral_centroid(x, sr)
        a = fig.add_subplot(gs[k]); _style(a, name)
        a.plot(np.arange(len(db)) / rate, db, color=BLUE, lw=1)
        a.axhline(span[0], color=GRID, lw=0.8); a.axhline(span[1], color=GRID, lw=0.8)
        a.set_ylim(-70, 3); a.set_xlabel("time (s)"); a.set_ylabel("level (dB re peak)")
        a.text(0.97, 0.95, f"t60_backward_decay: {t60:.2f} s (known: {t60_true:.1f} s)\n"
               f"fit between {span[0]} and {span[1]} dB\nattack_spectral_centroid: {cen:.0f} Hz",
               transform=a.transAxes, ha="right", va="top", fontsize=7, color=INK)
    fig.suptitle(f"{SYNTH} strikes: filtered noise with an exponential decay", fontsize=8.5, color=INK, y=1.02)
    _save(fig, "wiki_strike_features.png")


def _synthetic_cop(rng, n=15000, fs=50.0):
    """A centre-of-pressure path: slow anisotropic drift plus a sway rhythm."""
    from scipy import signal
    sos = signal.butter(2, 0.35, "low", fs=fs, output="sos")
    ap = signal.sosfilt(sos, rng.standard_normal(n)) * 6
    ml = signal.sosfilt(sos, rng.standard_normal(n)) * 3
    t = np.arange(n) / fs
    ap += 1.0 * np.sin(2 * np.pi * 0.25 * t)
    return np.c_[ml, ap], fs


def make_sway() -> None:
    import musicalgestures as mg
    from scipy import signal
    rng = np.random.default_rng(21)
    xy, fs = _synthetic_cop(rng)
    xy = xy - xy.mean(0)
    sda = mg.stabilogram_diffusion(xy, fs)
    pa = mg.principal_axis_projection(xy)
    alpha = mg.dfa(pa, fs=fs)
    se = mg.sample_entropy(pa[::5])
    edges = mg.spectral_edges(pa, fs)
    ori = mg.sway_orientation(xy)
    lags = np.unique(np.logspace(np.log10(2), np.log10(1500), 40).astype(int))
    msd = [np.mean(np.sum((xy[l:] - xy[:-l]) ** 2, axis=1)) for l in lags]
    f, p = signal.welch(pa, fs, nperseg=2048)

    fig = _figure(10, 3.6)
    gs = fig.add_gridspec(1, 3, wspace=0.32, width_ratios=[1, 1.1, 1.1])
    a = fig.add_subplot(gs[0]); _style(a, f"sway path ({SYNTH})")
    a.plot(xy[:, 0], xy[:, 1], color=INK, lw=0.4, alpha=0.8); a.set_aspect("equal")
    th = np.deg2rad(ori["angle_deg"]); r = np.abs(xy).max() * 0.9
    a.plot([-r * np.cos(th), r * np.cos(th)], [-r * np.sin(th), r * np.sin(th)], color=RED, lw=1.3)
    a.set_xlabel("ML"); a.set_ylabel("AP")
    a.text(0.02, 0.98, f"axis {ori['angle_deg']:.0f} deg\nanisotropy {ori['anisotropy']:.1f}", transform=a.transAxes,
           fontsize=7, va="top", color=RED)
    b = fig.add_subplot(gs[1]); _style(b, "stabilogram_diffusion()")
    b.loglog(lags / fs, msd, "o-", color=BLUE, ms=2.5, lw=0.8)
    b.set_xlabel("lag (s)"); b.set_ylabel("MSD")
    b.text(0.04, 0.96, f"H short = {sda['H_short']:.2f}\nH long = {sda['H_long']:.2f}", transform=b.transAxes,
           fontsize=7, va="top", color=INK)
    c = fig.add_subplot(gs[2]); _style(c, "spectral_edges()")
    c.semilogy(f, p, color=INK, lw=0.8); c.set_xlim(0, 3); c.set_ylim(1e-6, 1e2)
    c.axvline(edges["f50"], color=AQUA, lw=1.2, label=f"median {edges['f50']:.2f} Hz")
    c.axvline(edges["f95"], color=RED, lw=1.2, label=f"95% {edges['f95']:.2f} Hz")
    c.set_xlabel("frequency (Hz)"); c.set_ylabel("power"); c.legend(fontsize=7, frameon=False, loc="upper right")
    c.text(0.97, 0.80, f"dfa alpha = {alpha:.2f}\nsample_entropy = {se:.2f}", transform=c.transAxes, fontsize=7,
           ha="right", va="top", color=INK)
    _save(fig, "wiki_sway_measures.png")


def make_respiration() -> None:
    import musicalgestures as mg
    from scipy import signal
    rng = np.random.default_rng(31)
    fs = 25.0
    t = np.arange(0, 600, 1 / fs)
    rate_hz = 0.20 + 0.10 * (t / t[-1])                    # breathing quickens from 12 to 18 breaths per minute
    phase = 2 * np.pi * np.cumsum(rate_hz) / fs
    belt = np.sin(phase) + 0.15 * rng.standard_normal(len(t))
    r = mg.respiration_rate(belt, fs, window_s=30, step_s=15)
    # a chest QoM series with a cardiac artefact on top of a respiration component
    qom = 1.0 + 0.5 * np.sin(phase) + 0.25 * np.sin(2 * np.pi * 1.1 * t) + 0.1 * rng.standard_normal(len(t))
    bands = {"respiration": (0.12, 0.5), "cardiac": (0.9, 1.3)}
    fr = mg.spectral_band_fractions(qom, fs, bands)
    f, p = signal.welch(qom - qom.mean(), fs, nperseg=int(20 * fs))
    fig = _figure(9, 4.8)
    gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.28, height_ratios=[1, 1.1])
    a = fig.add_subplot(gs[0, :]); _style(a, f"{SYNTH} breathing waveform, first 120 s")
    a.plot(t[: int(120 * fs)], belt[: int(120 * fs)], color=BLUE, lw=0.7); a.set_xlabel("time (s)")
    b = fig.add_subplot(gs[1, 0]); _style(b, "respiration_rate(), 30 s windows")
    b.plot(r["times_s"], r["rate_bpm"], "o-", color=RED, ms=3, lw=0.9, label="estimated")
    b.plot(t, 60 * rate_hz, color=INK, lw=0.8, ls="--", label="rate that was put in")
    b.set_xlabel("time (s)"); b.set_ylabel("breaths per minute"); b.legend(fontsize=7, frameon=False)
    c = fig.add_subplot(gs[1, 1]); _style(c, "spectral_band_fractions() on a chest-motion signal")
    c.semilogy(f, p, color=INK, lw=0.8); c.set_xlim(0, 2)
    for (k, (lo, hi)), col in zip(bands.items(), [BLUE, RED]):
        c.axvspan(lo, hi, color=col, alpha=0.18, lw=0)
        c.text((lo + hi) / 2, 0.06, f"{k}\n{fr[k]:.2f}", ha="center", va="bottom", fontsize=7, color=col,
               transform=c.get_xaxis_transform())
    c.set_xlabel("frequency (Hz)"); c.set_ylabel("power")
    _save(fig, "wiki_respiration.png")



# ---------------------------------------------------------------------------
# Chapter 14
# ---------------------------------------------------------------------------
def make_joint() -> None:
    """Motion and audio on one wall clock, merged as in the chapter's example."""
    import datetime as dt
    import pandas as pd
    from musicalgestures._features import MgFeatures
    from musicalgestures._soundscape import soundscape_features
    from musicalgestures._timecode import filename_datetime, media_start_datetime
    name = "20260724_142731_pianist.avi"
    stamped = os.path.join(WORK, name)
    if not os.path.exists(stamped):
        shutil.copy(video("pianist.avi"), stamped)
    start = filename_datetime(stamped)
    aud = soundscape_features(stamped)
    info = tracks("pianist.avi")
    q = info["qom_array"].astype(float)
    n = int(info["duration_s"])
    per_s = np.array([q[int(k * info["fps"]):int((k + 1) * info["fps"])].mean() for k in range(n)])
    meta = {"start_datetime": media_start_datetime(stamped)}
    mot = MgFeatures({"qom": per_s}, times=np.arange(n) + 0.5, sr=1.0, metadata=meta)
    aud = MgFeatures({"aud_level_db": aud["aud_level_db"]}, times=np.arange(len(aud["aud_level_db"])) + 0.5,
                     sr=1.0, metadata=meta)
    motion_df = pd.DataFrame({"t": mot.absolute_times(), "qom": mot["qom"]})
    audio_df = pd.DataFrame({"t": aud.absolute_times(), "level": aud["aud_level_db"]})
    joint = pd.merge_asof(motion_df.sort_values("t"), audio_df.sort_values("t"), on="t", tolerance=0.5)
    clock = [dt.datetime.fromtimestamp(x) for x in joint["t"]]
    import matplotlib.dates as mdates
    fig = _figure(9, 4.2)
    gs = fig.add_gridspec(1, 2, width_ratios=[2.2, 1], wspace=0.6)
    a = fig.add_subplot(gs[0]); _style(a, f"filename_datetime() = {start:%Y-%m-%d %H:%M:%S}: one wall clock for both series")
    a.plot(clock, joint["qom"], color=INK, lw=0.9); a.set_ylabel("QoM (motion)")
    a2 = a.twinx(); a2.plot(clock, joint["level"], color=BLUE, lw=0.9); a2.set_ylabel("audio level (dB)", color=BLUE)
    a2.tick_params(labelsize=8, colors=MUTED); a2.spines[["top"]].set_visible(False)
    a.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S")); a.set_xlabel("wall-clock time")
    b = fig.add_subplot(gs[1]); _style(b, "pd.merge_asof(): one row per second")
    ok = joint.dropna()
    b.scatter(ok["level"], ok["qom"], s=8, color=BLUE, alpha=0.6, lw=0)
    b.set_xlabel("audio level (dB)"); b.set_ylabel("QoM")
    r = np.corrcoef(ok["level"], ok["qom"])[0, 1]
    b.text(0.04, 0.95, f"{len(ok)} joined rows\nr = {r:.2f}", transform=b.transAxes, fontsize=7, va="top", color=INK)
    _save(fig, "wiki_joint_clock.png")


def make_syncdelay() -> None:
    """align_recordings on the pianist and a second 'device' that starts later."""
    from musicalgestures._sync import align_recordings, _envelope
    a_path = video("pianist.avi")
    lag_true = 4.5
    b_path = os.path.join(WORK, "second_device.wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(lag_true), "-i", a_path, "-vn", "-ac", "1",
                    "-af", "volume=0.5,lowpass=f=6000,aresample=24000", b_path], check=True)
    res = align_recordings(a_path, b_path)
    ea, eb = _envelope(a_path, (200.0, 4000.0), 200), _envelope(b_path, (200.0, 4000.0), 200)
    fs = 200.0
    ta, tb = np.arange(len(ea)) / fs, np.arange(len(eb)) / fs
    z0, z1 = 20.0, 40.0
    fig = _figure(8, 4.2)
    gs = fig.add_gridspec(2, 1, hspace=0.45)
    ax = fig.add_subplot(gs[0]); _style(ax, f"two recordings of one scene, on their own clocks ({z0:.0f}-{z1:.0f} s)")
    ax.plot(ta, ea, color=INK, lw=0.6, label="device A (the video)")
    ax.plot(tb, eb - 4, color=RED, lw=0.6, label="device B (a copy of the sound, started later)")
    ax.set_xlim(z0, z1); ax.set_yticks([]); ax.legend(fontsize=7, frameon=False, loc="upper right", ncol=2)
    ax.tick_params(labelbottom=False)
    ax = fig.add_subplot(gs[1]); _style(ax, f"B shifted by lag_s = {res['lag_s']:.3f} s (peak {res['peak']:.2f})")
    ax.plot(ta, ea, color=INK, lw=0.6)
    ax.plot(tb + res["lag_s"], eb - 4, color=RED, lw=0.6)
    ax.set_xlim(z0, z1); ax.set_yticks([]); ax.set_xlabel("time on device A (s)")
    _save(fig, "wiki_align_recordings.png")


# ---------------------------------------------------------------------------
# Chapter 16
# ---------------------------------------------------------------------------
def make_events() -> None:
    import musicalgestures as mg
    from musicalgestures import event_alignment
    from musicalgestures._events import event_xcorr
    info = tracks("pianist.avi")
    q, fs, dur = info["qom_array"].astype(float), info["fps"], info["duration_s"]
    y = audio_mono("pianist.avi", 22050)
    reference = np.asarray(mg.energy_onsets(y, 22050), float)          # note onsets, from the sound
    peaks = np.asarray(mg.pick_peaks(q, fs=fs, min_interval=0.2), float)
    peaks = peaks / fs if peaks.size and peaks.max() > dur else peaks   # seconds either way
    ea = event_alignment(peaks, reference, dur)
    lags, r = event_xcorr(peaks, reference, dur, bin_s=0.05, max_lag_s=1.0)
    fig = _figure(10, 5)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.8, 1], hspace=0.6, wspace=0.25)
    ax = fig.add_subplot(gs[0, :]); _style(ax, "pianist.avi, first 20 s: note onsets from the sound and motion peaks from the video")
    ax.eventplot([reference, peaks], lineoffsets=[1, 0], linelengths=0.7, colors=[BLUE, AQUA], lw=1)
    ax.set_yticks([1, 0]); ax.set_yticklabels(["reference (note onsets)", "events (motion peaks)"])
    ax.set_xlim(0, 20); ax.set_xlabel("time (s)")
    a2 = fig.add_subplot(gs[1, 0]); _style(a2, f"event_alignment(): {ea.verdict}, p = {ea.p_closer:.3f}")
    a2.hist(ea.features["surrogate_medians"], bins=30, color=MUTED, alpha=0.7, label="random references")
    a2.axvline(ea.median_nearest_s, color=RED, lw=1.4, label="observed")
    a2.set_xlabel("median distance to the nearest reference (s)"); a2.set_ylabel("surrogates")
    a2.legend(fontsize=7, frameon=False)
    a3 = fig.add_subplot(gs[1, 1]); k = int(np.argmax(r)); _style(a3, f"event_xcorr(): peak at {lags[k]:+.2f} s")
    a3.plot(lags, r, color=INK, lw=1); a3.axvline(0, color=GRID, lw=0.8); a3.plot(lags[k], r[k], "o", color=RED, ms=5)
    a3.set_xlabel("lag (s)"); a3.set_ylabel("correlation")
    for a in (a2, a3):
        a.grid(color=GRID, lw=0.5)
    _save(fig, "wiki_events_pianist.png")


def synthetic_neon_export(folder: str, video_name: str = "dancer.avi", lead_s: float = 5.0) -> float:
    """Write a Pupil Cloud style export whose gaze follows where the dancer moves.

    The gaze is synthetic: a fixation is placed on the motion-weighted centroid of the frame difference at
    the moment it starts, with saccades between fixations. Nothing here is a measurement.
    Returns the recording length in seconds.
    """
    import json
    import pandas as pd
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(42)
    fr = frames_gray(video_name, 25, 160).astype(float)
    d = np.abs(np.diff(fr, axis=0))
    h, w = d.shape[1:]
    ys, xs = np.mgrid[0:h, 0:w]
    d3 = d ** 3                       # weights the fastest-moving pixels, usually a hand or an arm
    mass = d3.sum(axis=(1, 2)) + 1e-9
    cx = (d3 * xs).sum(axis=(1, 2)) / mass / w * 1600
    cy = (d3 * ys).sum(axis=(1, 2)) / mass / h * 1200
    still = mass < np.percentile(mass, 15)
    cx[still], cy[still] = np.nan, np.nan
    cx = pd.Series(cx).ffill().bfill().to_numpy(); cy = pd.Series(cy).ffill().bfill().to_numpy()
    vid_s = len(fr) / 25.0
    rec_s = lead_s + vid_s
    START = 1_700_000_000_000_000_000
    t = np.arange(0, rec_s, 0.005)
    ns = START + (t * 1e9).astype(np.int64)

    def target(tt):
        k = int(np.clip((tt - lead_s) * 25, 0, len(cx) - 1))
        return cx[k], cy[k]
    x, y = np.zeros_like(t), np.zeros_like(t)
    fid = np.full(len(t), np.nan)
    fixes, sacs = [], []
    tt, n_fix = 0.0, 0
    px, py = target(0)
    while tt < rec_s:
        dur = rng.uniform(0.25, 0.6)
        tx, ty = target(tt)
        tx += rng.normal(0, 25); ty += rng.normal(0, 25)
        i0, i1 = int(tt / 0.005), min(len(t), int((tt + dur) / 0.005))
        sac = int(0.04 / 0.005)
        ramp = np.linspace(0, 1, sac)
        x[i0:i0 + sac] = px + (tx - px) * ramp[: len(x[i0:i0 + sac])]
        y[i0:i0 + sac] = py + (ty - py) * ramp[: len(y[i0:i0 + sac])]
        x[i0 + sac:i1] = tx; y[i0 + sac:i1] = ty
        n_fix += 1
        fid[i0 + sac:i1] = n_fix
        fixes.append(dict(id=n_fix, a=tt + 0.04, b=tt + dur, x=tx, y=ty))
        sacs.append(dict(id=n_fix, a=tt, b=tt + 0.04, amp=float(np.hypot(tx - px, ty - py))))
        px, py, tt = tx, ty, tt + dur
    x += rng.normal(0, 3, len(t)); y += rng.normal(0, 3, len(t))
    blink_t = np.sort(rng.uniform(lead_s + 3, rec_s - 3, 9))
    blink = np.zeros(len(t), bool)
    for b in blink_t:
        blink |= (t >= b) & (t < b + 0.25)
    bid = np.full(len(t), np.nan)
    for k, b in enumerate(blink_t):
        bid[(t >= b) & (t < b + 0.25)] = k + 1
    az = (x - 800) / 1600 * 100; el = -(y - 600) / 1200 * 80
    pd.DataFrame({"section id": "s", "recording id": "r", "timestamp [ns]": ns, "gaze x [px]": x,
                  "gaze y [px]": y, "worn": 1.0, "fixation id": fid, "blink id": bid,
                  "azimuth [deg]": az, "elevation [deg]": el}).to_csv(os.path.join(folder, "gaze.csv"), index=False)
    pupil = 3.0 + 0.25 * np.sin(2 * np.pi * t / 40) + 0.15 * rng.standard_normal(len(t)).cumsum() / np.sqrt(np.arange(1, len(t) + 1))
    pd.DataFrame({"section id": "s", "recording id": "r", "timestamp [ns]": ns,
                  "pupil diameter left [mm]": np.where(blink, 0.5, pupil),
                  "pupil diameter right [mm]": np.where(blink, 0.5, pupil + 0.15)}).to_csv(
        os.path.join(folder, "3d_eye_states.csv"), index=False)
    ti = np.arange(0, rec_s, 0.01)
    head = np.clip(np.sin(2 * np.pi * ti / 23.0), 0, None) * 25
    pd.DataFrame({"section id": "s", "recording id": "r", "timestamp [ns]": START + (ti * 1e9).astype(np.int64),
                  "gyro x [deg/s]": 0.0, "gyro y [deg/s]": head * 0.3, "gyro z [deg/s]": head,
                  "acceleration x [g]": 0.0, "acceleration y [g]": -1.0, "acceleration z [g]": 0.0,
                  "roll [deg]": 0.0, "pitch [deg]": -10.0, "yaw [deg]": 90.0 + np.cumsum(head) * 0.01}).to_csv(
        os.path.join(folder, "imu.csv"), index=False)
    pd.DataFrame([{"section id": "s", "recording id": "r", "fixation id": f["id"],
                   "start timestamp [ns]": START + int(f["a"] * 1e9), "end timestamp [ns]": START + int(f["b"] * 1e9),
                   "duration [ms]": int((f["b"] - f["a"]) * 1000), "fixation x [px]": f["x"], "fixation y [px]": f["y"]}
                  for f in fixes]).to_csv(os.path.join(folder, "fixations.csv"), index=False)
    pd.DataFrame([{"section id": "s", "recording id": "r", "saccade id": s_["id"],
                   "start timestamp [ns]": START + int(s_["a"] * 1e9), "end timestamp [ns]": START + int(s_["b"] * 1e9),
                   "duration [ms]": 40, "amplitude [px]": s_["amp"], "amplitude [deg]": s_["amp"] / 16.0,
                   "mean velocity [px/s]": s_["amp"] / 0.04, "peak velocity [px/s]": 1.6 * s_["amp"] / 0.04}
                  for s_ in sacs]).to_csv(os.path.join(folder, "saccades.csv"), index=False)
    pd.DataFrame([{"section id": "s", "recording id": "r", "blink id": k + 1,
                   "start timestamp [ns]": START + int(b * 1e9), "end timestamp [ns]": START + int((b + 0.25) * 1e9),
                   "duration [ms]": 250} for k, b in enumerate(blink_t)]).to_csv(os.path.join(folder, "blinks.csv"), index=False)
    pd.DataFrame([{"recording id": "r", "timestamp [ns]": START, "name": "recording.begin", "type": "recording"},
                  {"recording id": "r", "timestamp [ns]": START + int(lead_s * 1e9), "name": "Music begins", "type": "cloud"},
                  {"recording id": "r", "timestamp [ns]": START + int(rec_s * 1e9), "name": "recording.end",
                   "type": "recording"}]).to_csv(os.path.join(folder, "events.csv"), index=False)
    json.dump({"start_time": START, "duration": int(rec_s * 1e9), "wearer_name": "synthetic", "gaze_frequency": 200},
              open(os.path.join(folder, "info.json"), "w"))
    return rec_s


def make_gaze() -> None:
    import musicalgestures as mg
    from musicalgestures._pupillabs import gazegram
    folder = os.path.join(WORK, "synthetic_neon_export")
    synthetic_neon_export(folder)
    v = mg.MgVideo(video("dancer.avi"))
    frames = v.eyetracking(folder, start="Music begins")
    info = tracks("dancer.avi")
    dur = info["duration_s"]
    gy = gazegram(frames, axis="y", bins=120)
    gx = gazegram(frames, axis="x", bins=120)
    my, _ = strip(info, "motiongram_v", max_columns=1000)       # image row against time
    mx, _ = strip(info, "motiongram_h", max_columns=1000)       # image column against time
    fig = _figure(9, 5.6)
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.12)
    for col, (g, m, nm) in enumerate([(gy, my, "y"), (gx, mx, "x")]):
        a = fig.add_subplot(gs[0, col]); _style(a, f"gazegram, axis='{nm}' ({SYNTH} gaze)")
        a.imshow(g, aspect="auto", cmap="magma", extent=[0, g.shape[1], g.shape[0], 0], interpolation="nearest")
        a.set_xlim(0, dur); a.tick_params(labelbottom=False); a.set_ylabel("scene position (bins)" if col == 0 else "")
        b = fig.add_subplot(gs[1, col]); _style(b, f"motiongram, orientation '{nm}' (dancer.avi)")
        b.imshow(m, aspect="auto", cmap="magma", extent=[0, dur, m.shape[0], 0], vmax=np.percentile(m, 99.5),
                 interpolation="nearest")
        b.set_xlabel("time (s)"); b.set_ylabel("image position (px)" if col == 0 else "")
    _save(fig, "wiki_gazegram_motiongram.png")
    v.eyetracking_timeline(title="eyetracking_timeline() on a synthetic Neon export (gaze follows the dancer's motion)",
                           target_name=os.path.join(WORK, "_timeline.png"), dpi=110)
    publish_png(os.path.join(WORK, "_timeline.png"), "wiki_eyetracking_timeline.png")


def synthetic_canvas(path: str, seconds=60, fps=10) -> None:
    """A synthetic canvas video: strokes accumulate, first warm, then cool, and a dark hand
    sweeps across now and then."""
    import cv2
    rng = np.random.default_rng(8)
    W, H = 480, 360
    canvas = np.full((H, W, 3), (235, 238, 240), np.uint8)
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    warm = [(40, 70, 220), (30, 140, 240), (50, 200, 245)]       # BGR: red, orange, yellow
    cool = [(200, 120, 40), (170, 160, 30), (120, 60, 180)]      # blue, teal, violet
    for f in range(seconds * fps):
        t = f / fps
        if t > 5 and f % 6 == 0:
            palette = warm if t < 30 else cool
            col = palette[rng.integers(len(palette))]
            p0 = (int(rng.integers(20, W - 20)), int(rng.integers(20, H - 20)))
            p1 = (int(np.clip(p0[0] + rng.integers(-90, 90), 5, W - 5)), int(np.clip(p0[1] + rng.integers(-60, 60), 5, H - 5)))
            cv2.line(canvas, p0, p1, col, int(rng.integers(4, 14)))
        frame = canvas.copy()
        if int(t) % 7 in (0, 1) and t > 5:                       # the hand, over the canvas for two seconds in seven
            hx = int(W * ((t % 7) / 2.0)); cv2.ellipse(frame, (hx, H // 2), (60, 25), 0, 0, 360, (30, 40, 60), -1)
        vw.write(frame)
    vw.release()


def make_canvas() -> None:
    import cv2
    import musicalgestures as mg
    path = os.path.join(WORK, "synthetic_canvas.mp4")
    synthetic_canvas(path)
    v = mg.MgVideo(path)
    fig_mg = v.painting(reference_s=5, title="painting() on a synthetic canvas video: strokes accumulate, warm first, then cool",
                        target_name=os.path.join(WORK, "_painting.png"), target_name_data=os.path.join(WORK, "_painting.csv"),
                        target_name_colourgram=os.path.join(WORK, "_colourgram.png"))
    cap = cv2.VideoCapture(path)
    shots = []
    for t in (10, 30, 59):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * 10)); ok, f = cap.read()
        shots.append((t, cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    cap.release()
    from PIL import Image
    big = np.array(Image.open(os.path.join(WORK, "_painting.png")).convert("RGB"))
    fig = _figure(10, 7)
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 2.6], hspace=0.05, wspace=0.05)
    for k, (t, im) in enumerate(shots):
        a = fig.add_subplot(gs[0, k]); a.imshow(im); a.set_axis_off()
        a.set_title(f"{SYNTH} canvas at {t} s", fontsize=8, color=INK, loc="left")
    a = fig.add_subplot(gs[1, :]); a.imshow(big); a.set_axis_off()
    _save(fig, "wiki_painting.png")



# ---------------------------------------------------------------------------
# Chapter 18
# ---------------------------------------------------------------------------
def make_codecs() -> None:
    """The same dance in five codecs: which ones carry motion vectors, and how well they track
    the quantity of motion from frame differencing of the same file."""
    import cv2
    import musicalgestures as mg
    src = video("dancer.avi")
    cases = [
        ("H.264", "dancer_h264.mp4", ["-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p"]),
        ("MPEG-4 Part 2", "dancer_mpeg4.mp4", ["-c:v", "mpeg4", "-q:v", "5", "-pix_fmt", "yuv420p"]),
        ("HEVC", "dancer_hevc.mp4", ["-c:v", "libx265", "-crf", "26", "-pix_fmt", "yuv420p", "-x265-params", "log-level=none"]),
        ("VP9", "dancer_vp9.webm", ["-c:v", "libvpx-vp9", "-crf", "32", "-b:v", "0", "-deadline", "realtime", "-cpu-used", "8", "-pix_fmt", "yuv420p"]),
        ("MJPEG", "dancer_mjpeg.avi", ["-c:v", "mjpeg", "-q:v", "4", "-pix_fmt", "yuvj420p"]),
    ]
    rows = []
    for label, fn, args in cases:
        path = os.path.join(WORK, fn)
        if not os.path.exists(path):
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-an", "-r", "25", *args, path], check=True)
        cap = cv2.VideoCapture(path)
        prev, qom = None, []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
            qom.append(0.0 if prev is None else float(np.abs(g - prev).mean()))
            prev = g
        cap.release()
        qom = np.array(qom)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d = mg.MgVideo(path).motionvectordata()
        mag, typ, tm = np.asarray(d.magnitude, float), np.asarray(d.picture_type), np.asarray(d.time, float)
        idx = np.clip(np.round(tm * 25).astype(int), 0, len(qom) - 1)
        has = bool(np.any(mag > 0))
        types = {k: int(np.sum(typ == k)) for k in "IPB"}
        p = typ == "P"
        r_p = float(np.corrcoef(mag[p], qom[idx][p])[0, 1]) if has and p.sum() > 10 and mag[p].std() > 0 else None
        r_all = float(np.corrcoef(mag, qom[idx])[0, 1]) if has and mag.std() > 0 else None
        rows.append(dict(label=label, tm=tm, mag=mag, typ=typ, qom=qom, idx=idx, has=has, r_p=r_p, r_all=r_all,
                         types=types))
    fig = _figure(9, 1.25 * len(rows) + 0.8)
    gs = fig.add_gridspec(len(rows), 1, hspace=0.35)
    for k, r in enumerate(rows):
        a = fig.add_subplot(gs[k]); _style(a)
        a.plot(np.arange(len(r["qom"])) / 25, r["qom"] / max(r["qom"].max(), 1e-9), color=MUTED, lw=0.8,
               label="frame differencing, same file")
        if r["has"]:
            p = r["typ"] == "P"
            a.plot(r["tm"][p], r["mag"][p] / r["mag"][p].max(), color=BLUE, lw=0.8, label="motion vectors, P-frames")
            msg = f"{r['label']}: r = {r['r_p']:.2f} on P-frames" + (f", {r['r_all']:.2f} with all picture types"
                                                                    if r["r_all"] is not None else "")
        else:
            msg = f"{r['label']}: no vectors exported"
        a.set_title(msg, fontsize=8, color=INK, loc="left")
        a.set_xlim(0, len(r["qom"]) / 25); a.set_yticks([])
        if k < len(rows) - 1:
            a.tick_params(labelbottom=False)
        if k == 0:
            a.legend(fontsize=6.5, frameon=False, loc="upper right", ncol=2)
    a.set_xlabel("time (s)")
    _save(fig, "wiki_motionvector_codecs.png")



# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--work", default=None)
    a = ap.parse_args()
    global WORK
    if a.work:
        WORK = a.work
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    STAGES = {k[5:]: v for k, v in globals().items() if k.startswith('make_')}
    names = [n for n in a.only.split(",") if n] or list(STAGES)
    for n in names:
        t0 = time.time()
        print(f"[{n}]")
        STAGES[n]()
        print(f"  {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
