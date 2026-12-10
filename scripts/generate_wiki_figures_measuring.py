#!/usr/bin/env python
"""Figures for chapters 09 to 11 of the wiki (audio, pose and motion capture, pulse and alignment).

Every figure comes from the toolbox functions run on copies of the bundled examples; where a
function draws its own figure that figure is not repeated here, only the pictures the wiki
lacked are made. Outputs, all prefixed ``wiki_``, land in ``docs/images/examples/``.

    python scripts/generate_wiki_figures_measuring.py [--only NAME[,NAME...]]

Names: face, sonomotiongram, peaks, alignment. ``face`` needs the ``mediapipe`` extra and runs
alone in its process (MediaPipe and ultralytics are never loaded together). Work copies of the
videos are made in the folder named by the environment variable WIKI_WORK, or in
``_wiki_measuring_tmp`` in the repository.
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
WORK = os.environ.get("WIKI_WORK", os.path.join(REPO, "_wiki_measuring_tmp"))

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"
BLUE = "#2a78d6"
AQUA = "#1baf7a"
YELLOW = "#eda100"
RED = "#e34948"
MAX_WIDTH = 1600
MAX_BYTES = 400 * 1024
FACE_CROP = (310, 30, 200, 160)     # x, y, w, h around the pianist's head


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


def _save(fig, name):
    from PIL import Image
    os.makedirs(WORK, exist_ok=True)
    path = os.path.join(WORK, f"_{name}")
    fig.savefig(path, facecolor=SURFACE, dpi=130, bbox_inches="tight")
    _plt().close(fig)
    im = Image.open(path).convert("RGB")
    if im.width > MAX_WIDTH:
        im = im.resize((MAX_WIDTH, round(im.height * MAX_WIDTH / im.width)), Image.LANCZOS)
    dst = os.path.join(OUT, name)
    im.save(dst, optimize=True)
    if os.path.getsize(dst) > MAX_BYTES:
        im.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) \
            .save(dst, optimize=True)
    w, h = Image.open(dst).size
    print(f"  -> {os.path.relpath(dst, REPO)} ({w}x{h}, {os.path.getsize(dst) / 1024:.0f} KB)")


def copy_of(name: str) -> str:
    """A copy of a bundled example in WORK: MGT writes its outputs beside the input."""
    import musicalgestures as mg
    os.makedirs(WORK, exist_ok=True)
    dst = os.path.join(WORK, f"{name}.avi")
    if not os.path.exists(dst):
        shutil.copy(getattr(mg.examples, name), dst)
    return dst


def decode_gray(video: str, fps: float, width: int) -> np.ndarray:
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
                            "stream=width,height", "-of", "csv=p=0", video],
                           capture_output=True, text=True, check=True)
    w0, h0 = map(int, probe.stdout.strip().split(",")[:2])
    h = int(round(h0 * width / w0 / 2) * 2)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-vf",
                          f"fps={fps},scale={width}:{h}", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, width)


def audio_of(video: str, sr: int = 22050) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-vn", "-ac", "1", "-ar", str(sr),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


def qom_of(gray: np.ndarray) -> np.ndarray:
    """Quantity of motion: the mean absolute difference between successive frames."""
    return np.abs(np.diff(gray.astype(np.float32), axis=0)).mean(axis=(1, 2))


def z(x):
    x = np.asarray(x, float)
    return (x - np.nanmean(x)) / (np.nanstd(x) or 1.0)


# ---------------------------------------------------------------------------
# Chapter 10: the face functions on a crop around the pianist's head
# ---------------------------------------------------------------------------
def make_face() -> None:
    import cv2
    import musicalgestures as mg
    from matplotlib.patches import Patch

    pianist = copy_of("pianist")
    table = mg.face_expressions(pianist, crop=FACE_CROP, out=os.path.join(WORK, "pianist_face.csv"))
    events = mg.face_events(table)
    t = table["time_s"].to_numpy()
    seen = table["face"].to_numpy() == 1
    found = 100 * seen.mean()
    counts = {k: len(v) for k, v in events.items()}
    print("  face found in %.1f%% of frames; events: %s" % (found, counts))

    cap = cv2.VideoCapture(pianist)
    first = int(np.flatnonzero(seen)[len(np.flatnonzero(seen)) // 3])
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    ok, frame = cap.read()
    cap.release()
    x, y, w, h = FACE_CROP
    crop = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2RGB)
    _face_figure(table, events, crop, first,
                 "face_expressions() and face_events() on a crop around the pianist's head "
                 "(face found in %.0f%% of frames)" % found, "wiki_face_pianist.png")


def _face_figure(table, events, crop, first, title, name, pose_angles=None) -> None:
    from matplotlib.patches import Patch
    t = table["time_s"].to_numpy()
    seen = table["face"].to_numpy() == 1
    counts = {k: len(v) for k, v in events.items()}

    plt = _plt()
    fig = plt.figure(figsize=(10, 7.2), dpi=130)
    fig.patch.set_facecolor(SURFACE)
    gs = fig.add_gridspec(5, 2, width_ratios=[1, 3.2], height_ratios=[1, 1, 1, 1, 1.15],
                          hspace=0.35, wspace=0.25)
    axi = fig.add_subplot(gs[0:2, 0])
    axi.imshow(crop)
    axi.set_axis_off()
    axi.set_title("Crop analysed, at %.1f s" % t[first], color=INK, fontsize=9, loc="left")

    axs = [fig.add_subplot(gs[i, 1]) for i in range(5)]
    curves = [("smile", "smile", BLUE, "score"), ("brow_raise", "brow_raise", AQUA, "score"),
              ("eye_closure", "eye_closure", YELLOW, "score")]
    for ax, (col, lab, colour, unit) in zip(axs[:3], curves):
        ax.plot(t, table[col], color=colour, lw=1)
        ax.set_ylabel(lab)
        _style(ax)
    axs[3].plot(t, table["head_pitch"], color=RED, lw=1, label="head_pitch")
    axs[3].plot(t, table["head_yaw"], color=INK, lw=1, label="head_yaw")
    if pose_angles is not None:
        for col, colour in (("head_pitch", RED), ("head_yaw", INK)):
            axs[3].plot(t[:len(pose_angles[col])], pose_angles[col], color=colour, lw=0.8, ls=":",
                        label=col + " from pose")
    lo, hi = np.nanpercentile(table[["head_pitch", "head_yaw"]].to_numpy(), [0.5, 99.5])
    axs[3].set_ylim(lo - 10, hi + 10)   # a single runaway pose frame does not set the scale
    axs[3].set_ylabel("degrees")
    axs[3].legend(fontsize=7, frameon=False, loc="lower left", ncol=4, bbox_to_anchor=(0, 1.0), borderaxespad=0)
    _style(axs[3])
    ev = axs[4]
    kinds = ["blink", "gaze down", "smile", "head up", "head down", "head left", "head right"]
    for i, k in enumerate(kinds):
        for a in events[k]:
            ev.axvspan(a.start, max(a.end, a.start + 0.1), ymin=(i + 0.1) / len(kinds),
                       ymax=(i + 0.9) / len(kinds), color=BLUE, alpha=0.8, lw=0)
    ev.set_ylim(0, len(kinds))
    ev.set_yticks(np.arange(len(kinds)) + 0.5)
    ev.set_yticklabels([f"{k} ({counts[k]})" for k in kinds], fontsize=7)
    ev.set_xlabel("time (s)")
    _style(ev)
    for ax in axs:
        ax.set_xlim(t[0], t[-1])
        # frames without a face, shown as grey bands behind every panel
        gap = ~seen
        edges = np.flatnonzero(np.diff(np.r_[0, gap.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            ax.axvspan(t[a], t[min(b, len(t) - 1)], color=GRID, alpha=0.7, lw=0, zorder=0)
    for ax in axs[:-1]:
        ax.set_xticklabels([])
    axs[0].legend(handles=[Patch(color=GRID, alpha=0.7, label="no face found")], fontsize=7,
                  frameon=False, loc="upper right")
    fig.suptitle(title, color=INK, fontsize=10, x=0.08, ha="left")
    _save(fig, name)


def make_face_dancer() -> None:
    """The dancer's face is small and moves about the stage, so `face_expressions(follow=pose)`
    crops around the nose from the pose in every frame and enlarges the crop. The head
    angles from the pose (nose against the ears, scaled to degrees by regression) are drawn
    dotted as a check that does not depend on the face model."""
    import cv2
    import pandas as pd
    import musicalgestures as mg
    from musicalgestures._posetools import extract_pose_landmarks

    dancer = copy_of("dancer")
    pose = extract_pose_landmarks(dancer, model_complexity=2)
    L, W, H = np.asarray(pose["landmarks"]), pose["width"], pose["height"]
    table = mg.face_expressions(dancer, follow=pose, out=os.path.join(WORK, "dancer_face.csv"))
    events = mg.face_events(table)
    seen = table["face"].to_numpy() == 1
    n = min(len(table), len(L))
    nz, le, re, ls, rs = (L[:n, j, :2] for j in (0, 7, 8, 11, 12))
    ear, shoulders = (le + re) / 2, np.linalg.norm(ls - rs, axis=1)
    pose_angles, rho = {}, {}
    for col, proxy in (("head_pitch", (nz[:, 1] - ear[:, 1]) / shoulders),
                       ("head_yaw", (nz[:, 0] - ear[:, 0]) / shoulders)):
        v = table[col].to_numpy()[:n]
        m = np.isfinite(v)
        a, b = np.polyfit(proxy[m], v[m], 1)
        # drawn only where the face model also sees the face: turned sideways, the shoulders
        # look narrow and the pose estimate runs away
        pose_angles[col] = np.where(m, a * proxy + b, np.nan)
        rho[col] = pd.Series(v[m]).corr(pd.Series(proxy[m]), method="spearman")
    print("  face found in %.1f%% of frames; events %s; Spearman with pose: pitch %.2f, yaw %.2f"
          % (100 * seen.mean(), {k: len(v) for k, v in events.items()}, rho["head_pitch"], rho["head_yaw"]))

    from musicalgestures._face import _follow_boxes
    first = int(np.flatnonzero(seen)[len(np.flatnonzero(seen)) // 3])
    cap = cv2.VideoCapture(dancer)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    ok, frame = cap.read()
    cap.release()
    x, y, side = _follow_boxes(pose, len(L), W, H)[first]
    frame = frame[y:y + side, x:x + side]
    _face_figure(table, events, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), first,
                 "face_expressions(follow=pose) and face_events() on the dancer: a crop that follows the head\n"
                 "(face found in %.0f%% of frames; head angles against pose, Spearman %.2f pitch, %.2f yaw)"
                 % (100 * seen.mean(), rho["head_pitch"], rho["head_yaw"]),
                 "wiki_face_dancer.png", pose_angles)


# ---------------------------------------------------------------------------
# Chapter 09: sonomotiongram
# ---------------------------------------------------------------------------
def make_sonomotiongram() -> None:
    import librosa
    import musicalgestures as mg
    from musicalgestures._motionanalysis import motiongram_data

    dancer = copy_of("dancer")
    mv = mg.MgVideo(dancer)
    wav = mv.sonomotiongram(sonogram="vertical").filename
    y, sr = librosa.load(wav, sr=None)
    S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=2048, hop_length=512)), ref=np.max)
    gram = motiongram_data(decode_gray(dancer, 25, 320), orientation="y")
    dur = len(y) / sr
    plt = _plt()
    fig, axs = plt.subplots(2, 1, figsize=(9, 5.4), dpi=100, sharex=True)
    fig.patch.set_facecolor(SURFACE)
    axs[0].imshow(gram, aspect="auto", origin="upper", cmap="magma", extent=[0, dur, 0, 1])
    axs[0].set_ylabel("vertical position (top to bottom)")
    axs[0].set_yticks([])
    _style(axs[0], "Motiongram of the dancer, vertical (y)")
    axs[1].imshow(S, aspect="auto", origin="lower", cmap="magma", extent=[0, dur, 0, sr / 2 / 1000],
                  vmin=-70, vmax=0)
    axs[1].set_ylabel("frequency (kHz)")
    axs[1].set_xlabel("time (s)")
    _style(axs[1], "Spectrogram of the sonomotiongram: the top of the image sounds high")
    fig.tight_layout()
    _save(fig, "wiki_sonomotiongram.png")


# ---------------------------------------------------------------------------
# Chapter 11: peak picking and the alignment measures, on the dancer
# ---------------------------------------------------------------------------
def dancer_signals(fps=25.0):
    """Quantity of motion (smoothed over 0.2 s, which also takes out the rhythm the video
    encoder adds to raw frame differences) and audio onset strength of the dancer, on one clock."""
    import librosa
    gray = decode_gray(copy_of("dancer"), fps, 320)
    qom = np.convolve(qom_of(gray), np.ones(5) / 5, mode="same")
    sr = 22050
    onset = librosa.onset.onset_strength(y=audio_of(copy_of("dancer"), sr), sr=sr,
                                         hop_length=int(round(sr / fps)))
    n = min(len(qom), len(onset))
    return gray, qom[:n], onset[:n], fps


def make_peaks() -> None:
    import musicalgestures as mg
    _, qom, _, fps = dancer_signals()
    t = np.arange(len(qom)) / fps
    idx = mg.pick_peaks(qom, fs=fps, rel_threshold=0.4, min_interval=0.5)
    onsets = mg.motion_onsets(qom, fs=fps)
    lo, hi = 20.0, 40.0
    plt = _plt()
    fig, axs = plt.subplots(2, 1, figsize=(9, 4.6), dpi=130, sharex=True)
    fig.patch.set_facecolor(SURFACE)
    for ax in axs:
        ax.plot(t, qom, color=BLUE, lw=1)
        ax.set_xlim(lo, hi)
        ax.set_ylabel("quantity of motion")
    axs[0].plot(t[idx], qom[idx], "o", color=RED, ms=4)
    _style(axs[0], "pick_peaks(qom, fs, rel_threshold=0.4, min_interval=0.5): %d peaks in the whole video" % len(idx))
    for o in onsets:
        axs[1].axvline(o, color=RED, lw=0.9, alpha=0.8)
    _style(axs[1], "motion_onsets(qom, fs): %d onsets in the whole video, at the steepest rises" % len(onsets))
    axs[1].set_xlabel("time (s)")
    fig.tight_layout()
    _save(fig, "wiki_peaks_onsets.png")


def make_alignment() -> None:
    import librosa
    import musicalgestures as mg
    gray, qom, onset, fps = dancer_signals()
    n = len(qom)
    t = np.arange(n) / fps
    lag, r = mg.xcorr_lag(z(onset), z(qom), fs=fps, max_lag=1.5)
    audio_t = librosa.frames_to_time(mg.pick_peaks(onset, fs=fps, rel_threshold=0.3, min_interval=0.2), sr=fps, hop_length=1)
    motion_t = mg.motion_onsets(qom, fs=fps)
    audio_w = onset[np.round(audio_t * fps).astype(int)]
    motion_w = qom[np.clip(np.round(motion_t * fps).astype(int), 0, n - 1)]
    offs = mg.anchor_and_match(audio_t, motion_t, weights_a=audio_w, weights_b=motion_w, window=0.15)
    stats = mg.offset_stats(offs)
    st, sr_ = mg.sliding_correlation(z(onset), z(qom), fs=fps, window=10.0, step=2.0)
    series, _ = mg.grid_qom(gray, grid=(2, 2))
    series = np.asarray(series)
    if series.shape[0] == n + 1 or series.shape[0] > series.shape[1]:
        series = series.T
    C, mean_r = mg.envelope_agreement(series, fs=fps)

    plt = _plt()
    fig = plt.figure(figsize=(10, 7), dpi=130)
    fig.patch.set_facecolor(SURFACE)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1], hspace=0.45, wspace=0.35)
    ax = fig.add_subplot(gs[0, :])
    lo, hi = 20, 40
    ax.plot(t, z(onset), color=BLUE, lw=0.9, label="audio onset strength")
    ax.plot(t, z(qom), color=RED, lw=0.9, alpha=0.85, label="quantity of motion")
    ax.set_xlim(lo, hi)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("z-score")
    _style(ax, "Two envelopes of the dancer; xcorr_lag: motion %s audio by %.2f s (r = %.2f)"
           % ("lags" if lag > 0 else "leads", abs(lag), r))
    ax = fig.add_subplot(gs[1, 0])
    ax.hist(offs, bins=np.linspace(-0.15, 0.15, 13), color=BLUE)
    ax.axvline(stats["median"], color=RED, lw=1.2)
    ax.set_xlabel("motion onset minus audio onset (s)")
    ax.set_ylabel("matched pairs")
    _style(ax, "anchor_and_match: %d pairs\nmedian %.3f s" % (stats["n"], stats["median"]))
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(st, sr_, color=BLUE, lw=1.2, marker="o", ms=3)
    ax.axhline(0, color=GRID, lw=1)
    ax.set_xlabel("window centre (s)")
    ax.set_ylabel("Pearson r")
    _style(ax, "sliding_correlation\n10 s windows")
    ax = fig.add_subplot(gs[1, 2])
    im = ax.imshow(C, vmin=-1, vmax=1, cmap="RdBu_r")
    labels = ["top left", "top right", "bottom left", "bottom right"]
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, "%.2f" % C[i, j], ha="center", va="center", fontsize=7)
    _style(ax, "envelope_agreement\nmean r = %.2f" % mean_r)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _save(fig, "wiki_alignment_measures.png")



def make_body_shape() -> None:
    """body_shape() on the dancer: four frames with the upper-body skeleton, chosen at the
    widest and narrowest arm extent, the most asymmetric arms and both hands highest, above the
    curves; frames turned away (shoulder_width below 0.5) are not picked."""
    import cv2
    import musicalgestures as mg
    from musicalgestures._posetools import extract_pose_landmarks

    dancer = copy_of("dancer")
    pose = extract_pose_landmarks(dancer, model_complexity=2)
    shape = mg.body_shape(pose)
    t = shape["time_s"].to_numpy()
    turned = shape["shoulder_width"].to_numpy() < 0.5
    ok = ~turned
    picks = [("widest arms", int(np.nanargmax(np.where(ok, shape.arm_extent, np.nan)))),
             ("narrowest arms", int(np.nanargmin(np.where(ok, shape.arm_extent, np.nan)))),
             ("arms most unlike", int(np.nanargmax(np.where(ok, shape.arm_asymmetry, np.nan)))),
             ("both hands highest", int(np.nanargmax(np.where(
                 ok, np.minimum(shape.hand_height_left, shape.hand_height_right), np.nan))))]
    print("  turned away in %.1f%% of frames; picks %s" % (100 * turned.mean(), [(k, round(t[i], 1)) for k, i in picks]))
    L = np.asarray(pose["landmarks"])
    bones = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (0, 11), (0, 12)]
    cap = cv2.VideoCapture(dancer)
    tiles = []
    for name, i in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        _, fr = cap.read()
        fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        for a, b in bones:
            pa, pb = L[i, a, :2], L[i, b, :2]
            if np.isfinite(pa).all() and np.isfinite(pb).all():
                cv2.line(fr, tuple(int(v) for v in pa), tuple(int(v) for v in pb), (255, 220, 60), 3)
        tiles.append((name, i, fr[20:420, 60:460]))
    cap.release()

    plt = _plt()
    fig = plt.figure(figsize=(10, 8.2), dpi=130)
    fig.patch.set_facecolor(SURFACE)
    gs = fig.add_gridspec(5, 4, height_ratios=[1.6, 1, 1, 1, 1], hspace=0.45, wspace=0.08)
    for k, (name, i, img) in enumerate(tiles):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title("%s, %.1f s" % (name, t[i]), color=INK, fontsize=8, loc="left")
    rows = [(["arm_extent", "hand_spread"], "shoulder widths", [BLUE, AQUA]),
            (["hand_height_left", "hand_height_right"], "above shoulder", [RED, INK]),
            (["arm_asymmetry"], "shoulder widths", [YELLOW]),
            (["shoulder_tilt_deg", "trunk_tilt_deg"], "degrees", [RED, INK])]
    axs = []
    for r, (cols, unit, colours) in enumerate(rows, start=1):
        ax = fig.add_subplot(gs[r, :])
        for c, colour in zip(cols, colours):
            ax.plot(t, shape[c], color=colour, lw=1, label=c)
        ax.set_ylabel(unit, fontsize=8)
        ax.legend(fontsize=7, frameon=False, loc="lower right", ncol=2, bbox_to_anchor=(1, 1.0),
                  borderaxespad=0)
        edges = np.flatnonzero(np.diff(np.r_[0, turned.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            ax.axvspan(t[a], t[min(b, len(t) - 1)], color=GRID, alpha=0.7, lw=0, zorder=0)
        for _, i, _ in tiles:
            ax.axvline(t[i], color=INK, lw=0.6, ls=":")
        ax.set_xlim(t[0], t[-1])
        _style(ax)
        axs.append(ax)
    for ax in axs[:-1]:
        ax.set_xticklabels([])
    axs[-1].set_xlabel("time (s)")
    fig.suptitle("body_shape() on dancer.avi: the shape of the upper body per frame "
                 "(grey: turned away, shoulder_width below 0.5; dotted: the frames above)",
                 color=INK, fontsize=10, x=0.08, ha="left")
    _save(fig, "wiki_body_shape.png")

STEPS = {"face": make_face, "body_shape": make_body_shape, "face_dancer": make_face_dancer, "sonomotiongram": make_sonomotiongram, "peaks": make_peaks,
         "alignment": make_alignment}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", default=",".join(STEPS))
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for name in args.only.split(","):
        t0 = time.time()
        print(f"[{name}]")
        STEPS[name]()
        print(f"  {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
