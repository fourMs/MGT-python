#!/usr/bin/env python
"""Figures for chapters 02 to 06 of the wiki (loading, preprocessing, video-based processes,
filtering, results), made from the two example videos shipped with the toolbox.

Outputs land in ``docs/images/examples/`` with the prefix ``wiki_``. MGT writes its results
beside the input, so the videos are copied into a work folder first. Run from the repo root:

    python scripts/generate_wiki_figures_basics.py [--work DIR] [--only NAME ...]

Every number printed on a figure is read from the objects the toolbox returns.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "docs", "images", "examples")
EXAMPLES = os.path.join(REPO, "musicalgestures", "examples")

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"
BLUE = "#2a78d6"
YELLOW = "#eda100"

MAX_BYTES = 400 * 1024
MAX_WIDTH = 1200

WORK = None  # set in main


# ---------------------------------------------------------------- helpers

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def publish(src: str, name: str) -> None:
    """Copy a PNG into the docs, at most MAX_WIDTH wide and quantised when above MAX_BYTES."""
    from PIL import Image
    im = Image.open(src)
    if im.mode not in ("RGB", "L"):
        im = im.convert("RGB")
    if im.width > MAX_WIDTH:
        im = im.resize((MAX_WIDTH, round(im.height * MAX_WIDTH / im.width)), Image.LANCZOS)
    dst = os.path.join(OUT, name)
    im.save(dst, optimize=True)
    if os.path.getsize(dst) > MAX_BYTES:
        q = im.convert("RGB").quantize(colors=128, method=Image.Quantize.MEDIANCUT)
        q.save(dst, optimize=True)
    print(f"  -> {name} ({os.path.getsize(dst) / 1024:.0f} kB, {im.width}x{im.height})")


def save_fig(fig, name: str) -> None:
    path = os.path.join(WORK, "_" + name)
    fig.savefig(path, facecolor=SURFACE, dpi=150, bbox_inches="tight")
    _plt().close(fig)
    publish(path, name)


def new_fig(w, h):
    fig = _plt().figure(figsize=(w, h), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    return fig


def frame_at(path: str, t: float) -> np.ndarray:
    """RGB frame of a video at time t (seconds)."""
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"no frame at {t} s in {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def show_image(ax, arr, title=None):
    ax.imshow(arr, cmap="gray" if arr.ndim == 2 else None)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=8, color=INK)


def video(name: str):
    import musicalgestures as mg
    return mg.MgVideo(os.path.join(WORK, name))


def read_png(path: str) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"))


# ---------------------------------------------------------------- chapter 02

def make_loading() -> None:
    """One frame of each example video with the values info('summary') and the properties give."""
    fig = new_fig(9, 4.2)
    axes = fig.subplots(1, 2)
    for ax, name in zip(axes, ("dancer.avi", "pianist.avi")):
        mv = video(name)
        s = mv.info("summary")
        show_image(ax, frame_at(os.path.join(WORK, name), mv.duration / 2), name)
        ax.text(0.5, -0.04,
                f"{mv.width} x {mv.height} px, {mv.length} frames at {mv.fps:g} fps\n"
                f"duration {mv.duration:.2f} s, colour {mv.color}, video codec {s['video_codec']}",
                transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color=MUTED)
    fig.subplots_adjust(wspace=0.05)
    save_fig(fig, "wiki_loading_info.png")


# ---------------------------------------------------------------- chapter 03

def make_preprocessing_steps() -> None:
    """The same frame of dancer.avi after each preprocessing argument on its own."""
    import musicalgestures as mg
    src = os.path.join(WORK, "dancer.avi")
    t = 20.0
    variants = [
        ("as recorded", {}),
        ("rotate=5.31", dict(rotate=5.31)),
        ("contrast=100, brightness=20", dict(contrast=100, brightness=20)),
        ("crop='auto'", dict(crop="auto")),
        ("color=False", dict(color=False)),
    ]
    panels = []
    for label, kw in variants:
        sub = os.path.join(WORK, "pp")
        os.makedirs(sub, exist_ok=True)
        dst = os.path.join(sub, "dancer.avi")
        shutil.copy(src, dst)
        mv = mg.MgVideo(dst, **kw)
        panels.append((label, frame_at(mv.filename, min(t, mv.duration - 0.2)), mv))
        for f in os.listdir(sub):
            if f != "dancer.avi":
                os.remove(os.path.join(sub, f))
    fig = new_fig(11, 3.0)
    axes = fig.subplots(1, len(panels))
    for ax, (label, arr, mv) in zip(axes, panels):
        show_image(ax, arr, f"{label}\n{mv.width} x {mv.height} px")
    fig.subplots_adjust(wspace=0.04)
    save_fig(fig, "wiki_preprocessing_steps.png")


def make_trim_skip() -> None:
    """Which source frames survive starttime/endtime, skip and frames, with the counts the
    loaded MgVideo reports."""
    import musicalgestures as mg
    src = os.path.join(WORK, "dancer.avi")
    sub = os.path.join(WORK, "ts")
    os.makedirs(sub, exist_ok=True)

    def load(**kw):
        dst = os.path.join(sub, "dancer.avi")
        shutil.copy(src, dst)
        mv = mg.MgVideo(dst, **kw)
        n, fps, dur = mv.length, mv.fps, mv.duration
        for f in os.listdir(sub):
            os.remove(os.path.join(sub, f))
        return n, fps, dur

    full = mg.MgVideo(src)
    n0, fps0, dur0 = full.length, full.fps, full.duration
    n_trim, _, d_trim = load(starttime=5, endtime=15)
    n_skip, _, _ = load(skip=3)
    n_fix, _, _ = load(frames=100)

    rows = [
        ("as recorded", np.arange(n0), n0),
        ("starttime=5, endtime=15", np.arange(int(5 * fps0), int(5 * fps0) + n_trim), n_trim),
        ("skip=3", np.arange(0, n0, 4), n_skip),
        ("frames=100", np.linspace(0, n0 - 1, n_fix), n_fix),
    ]
    plt = _plt()
    fig = new_fig(9, 2.8)
    ax = fig.add_subplot(111)
    w0, w1 = 10.0, 12.0                      # a two-second window for the tick marks
    for i, (label, idx, n) in enumerate(rows):
        y = len(rows) - i
        ax.add_patch(plt.Rectangle((w0, y - 0.3), w1 - w0, 0.6, color=GRID, zorder=0))
        if idx is not None:
            tt = np.asarray(idx) / fps0
            tt = tt[(tt >= w0) & (tt < w1)]
            ax.vlines(tt, y - 0.3, y + 0.3, color=BLUE, lw=1.2)
        ax.text(w0 - 0.04, y, label, ha="right", va="center", fontsize=8, color=INK)
        ax.text(w1 + 0.04, y, f"{n} frames", ha="left", va="center", fontsize=8, color=MUTED)
    ax.text((w0 + w1) / 2, 0.15, f"source time, {w0:g} to {w1:g} s ({fps0:g} fps)",
            ha="center", va="top", fontsize=8, color=MUTED)
    ax.set_xlim(w0, w1)
    ax.set_ylim(0, len(rows) + 0.6)
    ax.set_axis_off()
    save_fig(fig, "wiki_trim_skip.png")


# ---------------------------------------------------------------- chapter 04

def _fresh(name: str, sub: str) -> str:
    """A private copy of an example video, so results of different calls do not mix."""
    d = os.path.join(WORK, sub)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    dst = os.path.join(d, name)
    shutil.copy(os.path.join(WORK, name), dst)
    return dst


def make_motion_plots() -> None:
    """The plots motionplots() draws (quantity of motion and centroid), here for dancer.avi."""
    import musicalgestures as mg
    mv = mg.MgVideo(_fresh("dancer.avi", "mp"))
    img = mv.motionplots()
    publish(img.filename, "wiki_motion_plots.png")
    mv2 = mg.MgVideo(_fresh("dancer.avi", "mp2"))
    img2 = mv2.motionplots(title="My Video - Motion")
    publish(img2.filename, "wiki_motion_plots_title.png")


def make_sonomotiongram() -> None:
    """The y-motiongram of the first 20 s of the dancer next to the spectrogram of its sonification."""
    import musicalgestures as mg
    import librosa
    mv = mg.MgVideo(_fresh("dancer.avi", "sono"), starttime=0, endtime=20)
    mgs = mv.motiongrams()
    ygram = read_png(mgs[1].filename)
    audio = mv.sonomotiongram(sonogram="horizontal")
    y, sr = librosa.load(audio.filename, sr=None)
    S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=1024)), ref=np.max)
    fig = new_fig(9, 4.2)
    a1, a2 = fig.subplots(2, 1, gridspec_kw=dict(hspace=0.3))
    a1.imshow(ygram, aspect="auto")
    a1.set_title("y-motiongram", fontsize=9, loc="left", color=INK)
    a1.set_axis_off()
    a2.imshow(S, origin="lower", aspect="auto", cmap="magma",
              extent=[0, len(y) / sr, 0, sr / 2 / 1000])
    a2.set_title("spectrogram of the sound made from it", fontsize=9, loc="left", color=INK)
    a2.set_xlabel("time (s)", fontsize=8)
    a2.set_ylabel("kHz", fontsize=8)
    save_fig(fig, "wiki_sonomotiongram_dancer.png")


def make_ssm() -> None:
    """Self-similarity matrix of the dancer's motiongrams."""
    import musicalgestures as mg
    mv = mg.MgVideo(_fresh("dancer.avi", "ssm"))
    res = mv.ssm()
    img = res[0] if hasattr(res, "__getitem__") and not hasattr(res, "filename") else res
    publish(img.filename, "wiki_ssm.png")


def make_spacetime() -> None:
    import musicalgestures as mg
    mv = mg.MgVideo(_fresh("dancer.avi", "st"))
    fig = mv.spacetime_volume(n_samples=40, keep_largest=True)
    img = fig.image
    publish(img if isinstance(img, str) else img.filename, "wiki_spacetime_volume.png")


def make_typical() -> None:
    import musicalgestures as mg
    r = mg.typical_frame(os.path.join(WORK, "dancer.avi"), 0, 60, width=518, n_frames=120)
    img = mg.draw_typical(r)
    fig = new_fig(5, 4.8)
    ax = fig.add_subplot(111)
    show_image(ax, img)
    save_fig(fig, "wiki_typical_frame.png")


def make_contact_sheet() -> None:
    import musicalgestures as mg
    dst = os.path.join(WORK, "cs")
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(dst)
    for n in ("dancer.avi", "pianist.avi"):
        shutil.copy(os.path.join(WORK, n), os.path.join(dst, n))
    vids = [os.path.join(dst, "dancer.avi"), os.path.join(dst, "pianist.avi")] * 3
    times = [10.0, 30.0, 50.0]
    at = [times[0], times[0], times[1], times[1], times[2], times[2]]
    res = mg.contact_sheet(vids, at=at, columns=2, tile_height=300,
                           labels=[f"{os.path.basename(v)}, {t:.0f} s" for v, t in zip(vids, at)],
                           target_name=os.path.join(dst, "sheet.png"))
    img = res[0] if isinstance(res, (list, tuple)) or hasattr(res, "__getitem__") and not hasattr(res, "filename") else res
    publish(img.filename, "wiki_contact_sheet.png")


# ---------------------------------------------------------------- chapter 05

def make_filtertypes() -> None:
    """One frame difference of the dancer, passed through the three filter types."""
    from musicalgestures._filter import filter_frame
    path = os.path.join(WORK, "dancer.avi")
    t = 36.0
    a = cv2.cvtColor(frame_at(path, t), cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(frame_at(path, t + 0.2), cv2.COLOR_RGB2GRAY)
    diff = cv2.absdiff(b, a)
    panels = [("absolute difference, no filter", diff)]
    for ft in ("Regular", "Binary", "Blob"):
        panels.append((f"filtertype='{ft}', threshold=0.05",
                       filter_frame(diff.copy(), ft, 0.05, 5)))
    fig = new_fig(11, 3.3)
    axes = fig.subplots(1, 4)
    for ax, (ttl, arr) in zip(axes, panels):
        arr = np.asarray(arr, dtype=np.float32)
        arr = arr / max(float(diff.max()), 1e-6)
        ax.imshow(np.clip(arr, 0, 1), cmap="gray", vmin=0, vmax=1)
        ax.set_axis_off()
        ax.set_title(ttl, fontsize=7.5, color=INK)
    fig.subplots_adjust(wspace=0.03)
    save_fig(fig, "wiki_filtertypes.png")


# ---------------------------------------------------------------- chapter 06

def make_motiongram_list() -> None:
    """The two items of the MgList motiongrams() returns."""
    import musicalgestures as mg
    mv = mg.MgVideo(_fresh("dancer.avi", "ml"), starttime=0, endtime=20)
    mgs = mv.motiongrams()
    fig = new_fig(9, 3.2)
    axes = fig.subplots(1, 2, gridspec_kw=dict(width_ratios=[1, 2]))
    for ax, i, label in zip(axes, (0, 1), ("motiongrams[0]: x-motiongram",
                                           "motiongrams[1]: y-motiongram")):
        arr = read_png(mgs[i].filename)
        ax.imshow(arr, aspect="auto")
        ax.set_title(label, fontsize=8, loc="left", color=INK)
        ax.set_axis_off()
    fig.subplots_adjust(wspace=0.05)
    save_fig(fig, "wiki_motiongram_list.png")


STEPS = {
    "loading": make_loading,
    "preprocessing": make_preprocessing_steps,
    "trimskip": make_trim_skip,
    "motionplots": make_motion_plots,
    "sono": make_sonomotiongram,
    "ssm": make_ssm,
    "spacetime": make_spacetime,
    "typical": make_typical,
    "contact": make_contact_sheet,
    "filtertypes": make_filtertypes,
    "motiongramlist": make_motiongram_list,
}


def main() -> int:
    global WORK
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", default=os.path.join(REPO, "_wiki_basics_tmp"))
    ap.add_argument("--only", nargs="*", choices=sorted(STEPS))
    args = ap.parse_args()
    WORK = os.path.abspath(args.work)
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    for n in ("dancer.avi", "pianist.avi"):
        if not os.path.exists(os.path.join(WORK, n)):
            shutil.copy(os.path.join(EXAMPLES, n), os.path.join(WORK, n))
    t0 = time.time()
    for name in (args.only or list(STEPS)):
        t1 = time.time()
        print(name)
        try:
            STEPS[name]()
        except Exception as e:  # keep going so one failure does not stop the batch
            import traceback
            traceback.print_exc()
            print(f"  !! {name} failed: {e}")
        print(f"  [{time.time() - t1:.0f} s]")
    print(f"Done in {time.time() - t0:.0f} s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
