#!/usr/bin/env python
"""Regenerate the figures for user-guide sections that describe a picture but showed none.

Companion to ``generate_example_media.py`` (video-producing ``MgVideo`` methods) and
``generate_toolkit_media.py`` (the animated toolkit GIFs). Every figure here comes from the
real toolbox function on the bundled examples; where a function draws its own figure, that
figure is used, and where it returns data, the data is plotted plainly. The one exception is
``events``, whose two event streams are synthetic, seeded, and labelled as such.

Pose landmarks are extracted from ``dancer.avi`` once per run (MediaPipe, with world
landmarks) and cached in the work folder for every pose item.

Outputs land in ``docs/images/examples/``. Run from the repo root:

    python scripts/generate_guide_figures.py [--only NAME[,NAME...]] [--keep-work]

Names: hpss, ssm, beatstats, trajectories, mocapgram, heights, modes, functions, postures,
limbspeed, blend, subtract, warp, noisefloor, events, cameracuts, masks, pages.
``trajectories`` to ``limbspeed`` and ``pages`` need the ``mediapipe`` extra; ``masks``
needs SAM 2, a CUDA GPU and the ``yolo11n.pt`` weights in the repo root; ``pages`` needs
``google-chrome`` for the screenshots. ``--keep-work`` keeps the work folder (and its pose
cache) for a later run.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "docs", "images", "examples")
WORK = os.path.join(REPO, "_guide_media_tmp")

# Shared plot style (the light figure look of generate_toolkit_media.py).
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"
BLUE = "#2a78d6"
AQUA = "#1baf7a"
YELLOW = "#eda100"
RED = "#e34948"

MAX_WIDTH = 1600          # px, figures
MAX_BYTES = 400 * 1024    # figures above this are quantised

# MediaPipe-33 indices used below.
NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 0, 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 23, 24, 25, 26, 27, 28
SKELETON = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
            (23, 25), (25, 27), (24, 26), (26, 28), (0, 11), (0, 12)]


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
    plt = _plt()
    fig = plt.figure(figsize=(w, h), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    return fig


def _save(fig, name):
    path = os.path.join(WORK, f"_{name}")
    fig.savefig(path, facecolor=SURFACE, dpi=150, bbox_inches="tight")
    _plt().close(fig)
    publish_png(path, name)


def publish_png(src: str, name: str) -> None:
    """Copy a PNG to the docs, at most MAX_WIDTH px wide and quantised if above MAX_BYTES."""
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


def gif_from_video(src: str, dst: str, width: int = 320, fps: int = 10,
                   max_colors: int = 256) -> None:
    """Video -> palette-optimised looping GIF (the pipeline of generate_example_media.py)."""
    palette = os.path.join(WORK, "palette.png")
    vf = f"fps={fps},scale={width}:-1:flags=lanczos"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-vf",
                    f"{vf},palettegen=max_colors={max_colors}", palette], check=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-i", palette,
                    "-lavfi", f"{vf} [x]; [x][1:v] paletteuse", "-loop", "0", dst], check=True)
    print(f"  -> {os.path.relpath(dst, REPO)} ({os.path.getsize(dst) / 1024:.0f} KB)")


def decode_rgb(video: str, fps: float, width: int, t0: float = 0.0,
               duration: float | None = None) -> np.ndarray:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
         "stream=width,height", "-of", "csv=p=0", video],
        capture_output=True, text=True, check=True)
    w0, h0 = map(int, probe.stdout.strip().split(",")[:2])
    h = int(round(h0 * width / w0 / 2) * 2)
    cmd = ["ffmpeg", "-v", "error", "-ss", str(t0), "-i", video]
    if duration:
        cmd += ["-t", str(duration)]
    cmd += ["-vf", f"fps={fps},scale={width}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, width, 3)


def dancer_clip(t0: float, t1: float, name: str) -> str:
    import musicalgestures as mg
    from musicalgestures._utils import extract_subclip
    return extract_subclip(mg.examples.dance, t0, t1, target_name=os.path.join(WORK, name))


def dancer_pose() -> dict:
    """MediaPipe landmarks (pixels and world) of the whole dancer.avi, cached in WORK."""
    path = os.path.join(WORK, "dancer_pose.npz")
    if not os.path.exists(path):
        import musicalgestures as mg
        r = mg.extract_pose_landmarks(mg.examples.dance, world_landmarks=True,
                                      model_complexity=1)
        np.savez(path, time=r["time"], landmarks=r["landmarks"], world=r["world"],
                 fps=r["fps"], width=r["width"], height=r["height"],
                 names=np.array(r["names"]), detection_rate=r["detection_rate"])
    d = np.load(path)
    return dict(time=d["time"], landmarks=d["landmarks"], world=d["world"],
                fps=float(d["fps"]), width=int(d["width"]), height=int(d["height"]),
                names=[str(n) for n in d["names"]], detection_rate=float(d["detection_rate"]))


def dancer_still() -> np.ndarray:
    """The empty room behind the dancer, as RGB, from the toolbox's colour plate."""
    from musicalgestures._plate import room_plate_colour
    import musicalgestures as mg
    path = os.path.join(WORK, "dancer_plate.npy")
    if not os.path.exists(path):
        plate, _ = room_plate_colour(mg.examples.dance, width=518)
        np.save(path, plate[..., ::-1])
    return np.load(path)


def torso_px(lm) -> float:
    sh = np.nanmean(lm[:, [L_SH, R_SH], :2], axis=1)
    hp = np.nanmean(lm[:, [L_HIP, R_HIP], :2], axis=1)
    return float(np.nanmedian(np.linalg.norm(sh - hp, axis=1)))


# ---------------------------------------------------------------------------
# 1-3. Audio: HPSS, self-similarity, beat statistics (the methods' own figures)
# ---------------------------------------------------------------------------
def pianist_copy() -> str:
    """The pianist example copied into WORK: beat_statistics() also saves tempo()'s figure
    beside its input, whatever target_name says, and that must not land in the package."""
    import musicalgestures as mg
    dst = os.path.join(WORK, "pianist.avi")
    if not os.path.exists(dst):
        shutil.copy(mg.examples.pianist, dst)
    return dst


def make_hpss() -> None:
    import musicalgestures as mg
    src = os.path.join(WORK, "_audio_hpss.png")
    mg.MgAudio(pianist_copy()).hpss(dpi=150, autoshow=False, target_name=src)
    publish_png(src, "audio_hpss.png")


def make_ssm() -> None:
    import musicalgestures as mg
    src = os.path.join(WORK, "_audio_ssm.png")
    out = mg.MgAudio(pianist_copy()).ssm(features="tempogram",
                                              target_name=src)
    publish_png(out.filename if hasattr(out, "filename") else src, "audio_ssm.png")


def make_beatstats() -> None:
    import musicalgestures as mg
    src = os.path.join(WORK, "_audio_beat_statistics.png")
    mg.MgAudio(pianist_copy()).beat_statistics(dpi=150, autoshow=False, target_name=src)
    publish_png(src, "audio_beat_statistics.png")


# ---------------------------------------------------------------------------
# 4. Keypoint trajectories (the function's own figure)
# ---------------------------------------------------------------------------
def make_trajectories() -> None:
    from musicalgestures import keypoint_trajectories
    p = dancer_pose()
    src = os.path.join(WORK, "_traj.png")
    keypoint_trajectories(p["landmarks"], p["time"], names=p["names"],
                          markers=["left_wrist", "right_wrist", "left_ankle", "right_ankle"],
                          start=25, end=40, background=dancer_still(), target_name=src,
                          dpi=110)
    publish_png(src, "dancer_keypoint_trajectories.png")


# ---------------------------------------------------------------------------
# 5. Mocapgram from pose (data plotted: both variants and the hue key)
# ---------------------------------------------------------------------------
def make_mocapgram() -> None:
    from musicalgestures import pose_mocapgram, hue_key
    p = dancer_pose()
    pts = [NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN]
    labels = ["nose", "left shoulder", "right shoulder", "left elbow", "right elbow",
              "left wrist", "right wrist", "left hip", "right hip", "left knee", "right knee",
              "left ankle", "right ankle"]
    rgb = pose_mocapgram(p["world"], p["time"], points=pts, names=labels, variant="rgb")
    dep = pose_mocapgram(p["world"], p["time"], points=pts, names=labels, variant="depth")

    fig = _figure(10.5, 6.2)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 0.09], hspace=0.35, wspace=0.03)
    for row, g, ttl in ((0, rgb, "variant='rgb': x, y, z as red, green, blue about each "
                         "keypoint's own centre (grey is at rest)"),
                        (1, dep, "variant='depth': hue is the direction from the body's "
                         "centre in the image, brightness is nearness to the camera")):
        ax = fig.add_subplot(gs[row, 0])
        _style(ax, ttl)
        t = g["times"]
        ax.imshow(np.nan_to_num(g["image"], nan=1.0), aspect="auto", interpolation="nearest",
                  extent=(t[0], t[-1], len(labels) - 0.5, -0.5))
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(g["names"], fontsize=7)
        ax.set_xlabel("time (s)")
    kax = fig.add_subplot(gs[1, 1])
    kax.imshow(hue_key(64), extent=(-1, 1, -1, 1))
    kax.set_xticks([])
    kax.set_yticks([])
    for s in kax.spines.values():
        s.set_visible(False)
    kax.set_title("hue key", color=MUTED, fontsize=7)
    fig.add_subplot(gs[0, 1]).set_axis_off()
    _save(fig, "dancer_pose_mocapgram.png")


# ---------------------------------------------------------------------------
# 6. Marker heights and velocity (data plotted)
# ---------------------------------------------------------------------------
def make_heights() -> None:
    from musicalgestures import marker_heights, marker_velocity
    p = dancer_pose()
    lm = p["landmarks"]
    xy, score, t = lm[..., :2], lm[..., 2], p["time"]
    groups = {"right hand": [16, 18, 20, 22], "left hand": [15, 17, 19, 21], "head": [0],
              "knees": [25, 26]}
    torso = ([L_SH, R_SH], [L_HIP, R_HIP])
    frame = (p["width"], p["height"])
    h = marker_heights(xy, score, t, groups, ref=[L_HIP, R_HIP], torso=torso,
                       min_score={"default": 0.5, "knees": 0.3}, frame=frame)
    v = marker_velocity(xy, score, t, groups, torso=torso,
                        min_score={"default": 0.5, "knees": 0.3}, frame=frame)
    cols = {"right hand": BLUE, "left hand": AQUA, "head": INK, "knees": YELLOW}

    fig = _figure(10, 5.2)
    a1, a2 = fig.subplots(2, 1, sharex=True)
    fig.subplots_adjust(hspace=0.3)
    _style(a1, "marker_heights(): height above the hips")
    _style(a2, "marker_velocity(): speed, band-limited 0.2 to 5 Hz")
    for lab, c in cols.items():
        a1.plot(h["t"], h["heights"][lab], color=c, lw=0.9,
                label=f"{lab} ({h['missing_pct'][lab]:.0f}% missing)")
        a2.plot(v["t"], v["speed"][lab], color=c, lw=0.8, label=lab)
    a1.axhline(0, color=GRID, lw=0.8)
    a1.set_ylabel("height (torso lengths)")
    a2.set_ylabel("speed (torso lengths/s)")
    a2.set_xlabel("time (s)")
    a2.set_xlim(t[0], t[-1])
    a1.legend(fontsize=7, frameon=False, ncol=4, loc="upper left", bbox_to_anchor=(0, 1.0))
    for a in (a1, a2):
        a.grid(color=GRID, lw=0.5)
    _save(fig, "dancer_marker_heights.png")


# ---------------------------------------------------------------------------
# 7. Sway modes (data plotted: loadings on the median posture, and time series)
# ---------------------------------------------------------------------------
def make_modes() -> None:
    from musicalgestures import pose_modes
    p = dancer_pose()
    lm, t = p["landmarks"], p["time"]
    pts = [NOSE, L_SH, R_SH, L_HIP, R_HIP, L_AN, R_AN]
    names = ["nose", "left shoulder", "right shoulder", "left hip", "right hip",
             "left ankle", "right ankle"]
    m = pose_modes(lm, t, points=pts, names=names, scale=torso_px(lm), n_components=3)
    med = np.nanmedian(lm[:, :, :2], axis=0)
    cols = [BLUE, AQUA, YELLOW]

    fig = _figure(10, 5.6)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1], hspace=0.35, wspace=0.15)
    for j in range(3):
        ax = fig.add_subplot(gs[0, j])
        per = m["period_s"][j]
        per_txt = "no period found" if m["at_band_edge"][j] else f"period {per:.1f} s"
        ax.set_title(f"mode {j + 1}: {100 * m['explained'][j]:.0f}% of variance\n{per_txt}",
                     color=INK, fontsize=8)
        for a, b in SKELETON:
            ax.plot(med[[a, b], 0], med[[a, b], 1], color=GRID, lw=1.5)
        L = m["loadings"][j]
        k = 0.6 * torso_px(lm) / np.abs(L).max()
        for i, pi in enumerate(pts):
            ax.annotate("", xy=(med[pi, 0] + k * L[i, 0], med[pi, 1] + k * L[i, 1]),
                        xytext=(med[pi, 0], med[pi, 1]),
                        arrowprops=dict(arrowstyle="-|>", color=cols[j], lw=1.4))
            ax.plot(*med[pi], "o", color=INK, ms=2.5)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel(f"horizontal share {m['horizontal_share'][j]:.2f}, "
                      f"translation {m['translation'][j]:.2f}", fontsize=7)
    ax = fig.add_subplot(gs[1, :])
    _style(ax, "pose_modes(): how far into each mode the body is")
    for j in range(3):
        ax.plot(t, m["series"][:, j], color=cols[j], lw=0.8, label=f"mode {j + 1}")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("score (torso lengths)")
    ax.set_xlim(t[0], t[-1])
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper right")
    ax.grid(color=GRID, lw=0.5)
    _save(fig, "dancer_pose_modes.png")


# ---------------------------------------------------------------------------
# 8. Action functions (spans from a stated rule on the dancer's limb speeds)
# ---------------------------------------------------------------------------
def make_functions() -> None:
    from musicalgestures import function_spans, function_summary, limb_speed_from_landmarks
    p = dancer_pose()
    lm, t, fps = p["landmarks"], p["time"], p["fps"]
    unit = torso_px(lm)
    parts = {"arms": [L_WR, R_WR], "legs": [L_AN, R_AN]}
    fig = _figure(10, 4.6)
    axes = fig.subplots(len(parts), 1, sharex=True)
    fig.subplots_adjust(hspace=0.45)
    all_spans = []
    for ax, (part, idx) in zip(axes, parts.items()):
        speed = limb_speed_from_landmarks(lm[:, idx, :2], lm[:, idx, 2], fps) / unit
        thr = float(np.nanpercentile(speed, 60))
        labels = np.where(np.nan_to_num(speed) > thr, "sound-accompanying: dancing", "")
        spans = function_spans(t, labels, energy=speed, min_span=0.3, part=part)
        all_spans += spans
        _style(ax, f"{part}: {len(spans)} spans labelled sound-accompanying "
                   f"(rule: speed above its 60th percentile, {thr:.2f} torso lengths/s)")
        for s in spans:
            ax.axvspan(s["start"], s["end"], color=AQUA, alpha=0.25, lw=0)
        ax.plot(t, speed, color=INK, lw=0.6)
        ax.axhline(thr, color=RED, lw=0.7, ls="--")
        ax.set_ylabel("speed\n(torso lengths/s)")
        ax.set_ylim(0, np.nanpercentile(speed, 99.5) * 1.1)
    axes[-1].set_xlabel("time (s)")
    axes[-1].set_xlim(t[0], t[-1])
    summ = function_summary(all_spans, {"whole recording": (float(t[0]), float(t[-1]))})
    txt = "; ".join(f"{part}: {v['sound-accompanying']['time_pct']:.0f}% of the time"
                    for part, v in summ["whole recording"].items())
    fig.text(0.125, 0.0, f"function_summary(): {txt}", color=MUTED, fontsize=8)
    _save(fig, "dancer_function_spans.png")


# ---------------------------------------------------------------------------
# 9. Postures (held spans, grouped into recurring postures)
# ---------------------------------------------------------------------------
def make_postures() -> None:
    from musicalgestures._postures import segment_postures, key_postures
    p = dancer_pose()
    lm, t, fps = p["landmarks"], p["time"], p["fps"]
    postures = segment_postures(lm, fps)
    print(f"  {len(postures)} postures, {sum(q.duration for q in postures):.1f} s held")
    if not postures:
        raise RuntimeError("segment_postures found no held posture in dancer.avi")
    groups = key_postures(postures, radius=0.2)
    colours = [BLUE, AQUA, YELLOW, RED, "#7a5cc6", "#c65c9e", MUTED]
    gid = {}
    for g_i, g in enumerate(groups):
        for q in g["postures"]:
            gid[id(q)] = g_i
    n_show = min(len(groups), 4)
    fig = _figure(10, 2.6)
    gs = fig.add_gridspec(1, n_show + 1, width_ratios=[1] * n_show + [7], wspace=0.35)
    for g_i in range(n_show):
        ax = fig.add_subplot(gs[0, g_i])
        c = np.asarray(groups[g_i]["postures"][0].configuration)
        for a, b in SKELETON:
            ax.plot(c[[a, b], 0], c[[a, b], 1], color=colours[g_i % len(colours)], lw=2)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_axis_off()
        n = len(groups[g_i]["postures"])
        ax.set_title(f"posture {g_i + 1}\nheld {n} times,\n{groups[g_i]['total_duration']:.1f} s "
                     f"in all", fontsize=7.5, color=INK)
    ax = fig.add_subplot(gs[0, -1])
    held = sum(q.duration for q in postures)
    _style(ax, f"segment_postures(): {len(postures)} held postures, {held:.1f} s of "
               f"{t[-1]:.0f} s; key_postures() groups them")
    for q in postures:
        g_i = gid.get(id(q), len(colours) - 1)
        ax.axvspan(q.start, q.end, color=colours[min(g_i, len(colours) - 1)], alpha=0.35, lw=0)
    unit = torso_px(lm)
    hips = np.nanmean(lm[:, [L_HIP, R_HIP], 1], axis=1)
    for j, c, lab in ((R_WR, BLUE, "right wrist"), (L_WR, AQUA, "left wrist")):
        ax.plot(t, (hips - lm[:, j, 1]) / unit, color=c, lw=0.7, label=lab)
    ax.legend(fontsize=7, frameon=False, loc="upper right", ncol=2)
    ax.set_ylabel("height above hips\n(torso lengths)")
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel("time (s); shaded: a held posture")
    _save(fig, "dancer_postures.png")


# ---------------------------------------------------------------------------
# 10. Limb speed and impact candidates (data plotted)
# ---------------------------------------------------------------------------
def make_limbspeed() -> None:
    from musicalgestures import limb_speed_from_landmarks, impact_events
    p = dancer_pose()
    lm, t, fps = p["landmarks"], p["time"], p["fps"]
    wr = lm[:, [L_WR, R_WR], :2]
    speed = limb_speed_from_landmarks(wr, lm[:, [L_WR, R_WR], 2], fps)
    imp = impact_events(wr, fps)
    print(f"  {len(imp['time'])} impact candidates")
    fig = _figure(10, 4.4)
    a1, a2 = fig.subplots(2, 1, sharex=True)
    fig.subplots_adjust(hspace=0.35)
    _style(a1, "limb_speed_from_landmarks(): faster wrist, gated at visibility 0.5")
    a1.plot(t, speed, color=AQUA, lw=0.8)
    a1.set_ylabel("speed (px/s)")
    _style(a2, f"impact_events(): {len(imp['time'])} candidate impacts at acceleration "
               f"peaks above 0.12 of the maximum")
    acc = np.asarray(imp["accel"])
    a2.plot(t[:len(acc)], acc, color=INK, lw=0.6)
    a2.plot(imp["time"], imp["magnitude"], "v", color=RED, ms=4)
    a2.set_ylabel("acceleration (px/s²)")
    a2.set_xlabel("time (s)")
    a2.set_xlim(t[0], t[-1])
    for a in (a1, a2):
        a.grid(color=GRID, lw=0.5)
    for tt in imp["time"]:
        a1.axvline(tt, color=RED, lw=0.4, alpha=0.5)
    _save(fig, "dancer_limb_speed_impacts.png")


# ---------------------------------------------------------------------------
# 11-12. Blend (still images) and background subtraction (GIF)
# ---------------------------------------------------------------------------
def make_blend() -> None:
    import musicalgestures as mg
    from PIL import Image
    mv = mg.MgVideo(dancer_clip(30, 36, "clip_blend.avi"))
    ims = [("blend(component_mode='average')",
            mv.blend(component_mode="average", target_name=os.path.join(WORK, "b_avg.png"))),
           ("blend(component_mode='lighten')",
            mv.blend(component_mode="lighten", target_name=os.path.join(WORK, "b_lig.png"))),
           ("motionvideo().blend(component_mode='average')",
            mv.motionvideo().blend(component_mode="average",
                                   target_name=os.path.join(WORK, "b_mot.png")))]
    fig = _figure(10, 3.6)
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(wspace=0.04)
    for ax, (ttl, im) in zip(axes, ims):
        arr = np.asarray(Image.open(im.filename).convert("RGB"))
        if "motion" in ttl:   # the motion average is dark; stretch it to be visible
            arr = np.clip(arr.astype(float) / max(np.percentile(arr, 99.5), 1) * 255, 0, 255) \
                .astype(np.uint8)
        ax.imshow(arr)
        ax.set_axis_off()
        ax.set_title(ttl, fontsize=8, color=INK)
    _save(fig, "dancer_blend.png")


def make_subtract() -> None:
    import musicalgestures as mg
    from PIL import Image
    bg = os.path.join(WORK, "dancer_room.png")
    Image.fromarray(dancer_still()).save(bg)
    clip = dancer_clip(30, 33, "clip_sub.avi")
    target = os.path.join(WORK, "sub.avi")
    # subtract()'s ffmpeg graph feeds an endless colour source into maskedmerge, so it can
    # run forever (on 2026-12-06 it did on every try); it runs in its own process group
    # with a timeout, so a hang fails this item and stops its ffmpeg.
    code = ("import sys, musicalgestures as mg; "
            "mg.MgVideo(sys.argv[1]).subtract(bg_img=sys.argv[2], target_name=sys.argv[3])")
    child = subprocess.Popen([sys.executable, "-c", code, clip, bg, target],
                             start_new_session=True, stdin=subprocess.DEVNULL)
    try:
        if child.wait(timeout=60) != 0:
            raise RuntimeError(f"subtract() exited with {child.returncode}")
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, 15)
        child.wait()
        raise RuntimeError("subtract() did not finish within 60 s on a 3 s clip")
    gif_from_video(target, os.path.join(OUT, "dancer_subtract.gif"))


# ---------------------------------------------------------------------------
# 13. Beat-aligned warp: the warp curve, measured from the warped video
# ---------------------------------------------------------------------------
def make_warp() -> None:
    import librosa
    import musicalgestures as mg
    from musicalgestures._utils import audio_source
    clip = dancer_clip(20, 40, "clip_warp.avi")
    audio = os.path.join(WORK, "pianist.wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", mg.examples.pianist, "-vn",
                    "-acodec", "pcm_s16le", audio], check=True)
    mv = mg.MgVideo(clip)
    warped = mv.warp_audiomotion_beats(audio, target_name=os.path.join(WORK, "warped.avi"))
    # Which source frame does each output frame show? Match small grey thumbnails.
    src = decode_rgb(clip, 25, 96).mean(axis=3)
    out = decode_rgb(warped.filename, 25, 96).mean(axis=3)
    d = ((out[:, None] - src[None]) ** 2).mean(axis=(2, 3))
    src_idx = d.argmin(axis=1)
    y, sr = librosa.load(audio_source(audio), mono=True)
    _, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
    t_out = np.arange(len(out)) / 25
    fig = _figure(7, 5)
    ax = fig.add_subplot(111)
    _style(ax, "warp_audiomotion_beats(): source time shown at each output time")
    for b in beats[beats <= t_out[-1]]:
        ax.axvline(b, color=GRID, lw=0.7)
    ax.plot(t_out, src_idx / 25, ".", color=BLUE, ms=2)
    ax.plot([0, t_out[-1]], [0, t_out[-1]], color=MUTED, lw=0.7, ls="--")
    ax.set_xlabel("output time (s); grey lines are the audio beats")
    ax.set_ylabel("source video time (s)")
    _save(fig, "warp_curve.png")


# ---------------------------------------------------------------------------
# 14. Noise floor (the gate, and the distributions it was taken from)
# ---------------------------------------------------------------------------
def make_noisefloor() -> None:
    import musicalgestures as mg
    from musicalgestures._noisefloor import _sampled_frames
    from musicalgestures._plate import room_plate
    video = mg.examples.dance
    plate, _ = room_plate(video, width=320)
    floor = mg.frame_difference_floor(video, plate=plate)
    print(f"  floor: {floor}")
    plate = np.asarray(plate, np.float32)
    bg, fg, example = [], [], None
    pairs = _sampled_frames(video, 200, 320)
    for k, (prev, cur) in enumerate(pairs):
        diff = np.abs(cur - prev)
        occ = np.abs(cur - plate) > 12.0
        bg.append(diff[~occ])
        fg.append(diff[occ])
        if example is None or (occ.mean() > 0.05 and diff[occ].mean() > example[0].mean()):
            example = (diff, cur)
    bg, fg = np.concatenate(bg), np.concatenate(fg)
    thr = floor["threshold"]
    fig = _figure(10, 3.6)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.6, 1, 1], wspace=0.25)
    ax = fig.add_subplot(gs[0])
    title = ("frame_difference_floor(): refused" if floor["refused"] else
             f"frame_difference_floor(): gate {thr:.1f} grey levels, keeps "
             f"{100 * floor['foreground_kept']:.0f}% of the moving part")
    _style(ax, title)
    bins = np.arange(0, 80, 1)
    ax.hist(bg, bins=bins, color=MUTED, alpha=0.7, density=True, label="where the room is empty")
    ax.hist(fg, bins=bins, color=AQUA, alpha=0.6, density=True, label="where the dancer is")
    if thr is not None:
        ax.axvline(thr, color=RED, lw=1.2, label="gate (99th percentile of the empty room)")
    ax.set_yscale("log")
    ax.set_xlabel("frame-to-frame difference (grey levels)")
    ax.set_ylabel("share of pixels (log)")
    ax.legend(fontsize=7, frameon=False)
    diff, _ = example
    for i, (img, ttl) in enumerate(((diff, "frame difference, ungated"),
                                    (np.where(diff > (thr or 0), diff, 0),
                                     "the same, at the measured gate"))):
        a = fig.add_subplot(gs[i + 1])
        a.imshow(img, cmap="gray_r", vmin=0, vmax=40)
        a.set_axis_off()
        a.set_title(ttl, fontsize=8, color=INK)
    _save(fig, "dancer_noise_floor.png")


# ---------------------------------------------------------------------------
# 15. Event alignment (synthetic, seeded)
# ---------------------------------------------------------------------------
def make_events() -> None:
    from musicalgestures import event_alignment, event_xcorr
    rng = np.random.default_rng(2026)
    dur = 60.0
    reference = np.cumsum(rng.uniform(0.35, 1.2, 120))
    reference = reference[reference < dur]
    # strokes: most follow a reference event by about 0.12 s, a few fall anywhere
    follow = rng.choice(reference, size=int(0.6 * len(reference)), replace=False)
    events = np.sort(np.r_[follow + rng.normal(0.12, 0.04, len(follow)),
                           rng.uniform(0, dur, 10)])
    ea = event_alignment(events, reference, dur)
    lags, r = event_xcorr(events, reference, dur, bin_s=0.05, max_lag_s=1.0)

    fig = _figure(10, 5)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.8, 1], hspace=0.55, wspace=0.25)
    ax = fig.add_subplot(gs[0, :])
    _style(ax, "two synthetic event streams (first 20 s of 60)")
    ax.eventplot([reference, events], lineoffsets=[1, 0], linelengths=0.7,
                 colors=[BLUE, AQUA], lw=1)
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["reference (notes)", "events (strokes)"])
    ax.set_xlim(0, 20)
    ax.set_xlabel("time (s)")
    a2 = fig.add_subplot(gs[1, 0])
    _style(a2, f"event_alignment(): {ea.verdict}, p = {ea.p_closer:.3f}")
    a2.hist(ea.features["surrogate_medians"], bins=30, color=MUTED, alpha=0.7,
            label="random references")
    a2.axvline(ea.median_nearest_s, color=RED, lw=1.4, label="observed")
    a2.set_xlabel("median distance to the nearest reference (s)")
    a2.set_ylabel("surrogates")
    a2.legend(fontsize=7, frameon=False)
    a3 = fig.add_subplot(gs[1, 1])
    k = int(np.argmax(r))
    _style(a3, f"event_xcorr(): peak at {lags[k]:+.2f} s")
    a3.plot(lags, r, color=INK, lw=1)
    a3.axvline(0, color=GRID, lw=0.8)
    a3.plot(lags[k], r[k], "o", color=RED, ms=5)
    a3.set_xlabel("lag (s); negative: the reference comes first")
    a3.set_ylabel("correlation")
    for a in (a2, a3):
        a.grid(color=GRID, lw=0.5)
    _save(fig, "event_alignment.png")


# ---------------------------------------------------------------------------
# 16. Camera cuts on a two-shot clip
# ---------------------------------------------------------------------------
def make_cameracuts() -> None:
    import musicalgestures as mg
    from musicalgestures import camera_motion
    clip = os.path.join(WORK, "two_shots.mp4")
    norm = ("scale=640:480:force_original_aspect_ratio=decrease,"
            "pad=640:480:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=25")
    subprocess.run(["ffmpeg", "-y", "-v", "error",
                    "-ss", "30", "-t", "4", "-i", mg.examples.dance,
                    "-ss", "40", "-t", "4", "-i", mg.examples.pianist,
                    "-filter_complex", f"[0:v]{norm}[a];[1:v]{norm}[b];[a][b]concat=n=2:v=1[v]",
                    "-map", "[v]", "-c:v", "libx264", "-crf", "20", clip], check=True)
    cam = camera_motion(clip, proxy_path=os.path.join(WORK, "two_shots_proxy.mp4"), fps=5,
                        verbose=False)
    print(f"  cuts at {cam['cuts']} s, summary {cam['summary']}")
    frames = decode_rgb(clip, 1, 200)
    fig = _figure(10, 4)
    gs = fig.add_gridspec(2, len(frames), height_ratios=[1, 1.1], hspace=0.3, wspace=0.03)
    for i, f in enumerate(frames):
        a = fig.add_subplot(gs[0, i])
        a.imshow(f)
        a.set_axis_off()
        a.set_title(f"{i} s", fontsize=7, color=MUTED)
    ax = fig.add_subplot(gs[1, :])
    _style(ax, f"camera_motion(): {len(cam['cuts'])} cut detected at "
               f"{', '.join(f'{c:.1f}' for c in cam['cuts'])} s")
    t = np.asarray(cam["t"])
    st = np.asarray(cam["state"])
    ax.plot(t, cam["inliers"], color=INK, lw=1, marker="o", ms=3)
    for c in cam["cuts"]:
        ax.axvline(c, color=RED, lw=1.4)
    ax.axhline(15, color=MUTED, lw=0.7, ls="--")
    ax.text(4.15, 60, "below the dashed line, with a changed picture: a cut",
            color=MUTED, fontsize=7)
    mv = st == "moving"
    ax.plot(t[mv], np.asarray(cam["inliers"])[mv], "o", color=YELLOW, ms=4,
            label="labelled 'moving' (camera pan, tilt or zoom)")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.set_xlim(0, len(frames))
    ax.set_xlabel("time (s)")
    ax.set_ylabel("matched features (RANSAC inliers)")
    ax.grid(color=GRID, lw=0.5)
    _save(fig, "camera_cuts.png")


# ---------------------------------------------------------------------------
# 17. Per-person masks, on-stage count, motion inside the mask
# ---------------------------------------------------------------------------
def make_masks() -> None:
    import musicalgestures as mg
    from musicalgestures._masks import track_masks, mask_motion
    from musicalgestures._performers import detect_people, people_track
    weights = os.path.join(REPO, "yolo11n.pt")
    if not os.path.exists(weights):
        raise RuntimeError("yolo11n.pt is not in the repo root")
    video = mg.examples.dance
    track = track_masks(video, fps=2.0, width=512, detector=weights, probes=(5.0, 20.0, 40.0),
                        target_name=os.path.join(WORK, "dancer_masks.npz"), verbose=False)
    mm = mask_motion(video, track, fps=10.0)
    det = detect_people(video, fps=2.0, model=weights, verbose=False)
    tc, nc = people_track(det)
    times = [6.0, 18.0, 30.0, 42.0, 54.0]
    frames = [decode_rgb(video, 1, 512, t0=s, duration=0.5)[0] for s in times]
    H, W = frames[0].shape[:2]
    fig = _figure(10, 5.2)
    gs = fig.add_gridspec(3, len(times), height_ratios=[1.3, 0.7, 0.5], hspace=0.45,
                          wspace=0.03)
    for i, (s, f) in enumerate(zip(times, frames)):
        a = fig.add_subplot(gs[0, i])
        m = track.at(s, 0, H, W)
        img = f.astype(float) * 0.45
        img[m] = 0.45 * f[m] + 0.55 * np.array([27, 175, 122])
        a.imshow(img.astype(np.uint8))
        a.set_axis_off()
        a.set_title(f"{s:.0f} s", fontsize=7, color=MUTED)
    ax = fig.add_subplot(gs[1, :])
    _style(ax, "mask_motion(): motion inside the dancer's mask and over the whole frame")
    ax.plot(mm["times"], mm["motion"][:, 0], color=AQUA, lw=0.8, label="inside the mask")
    ax.plot(mm["times"], mm["whole"], color=MUTED, lw=0.8, label="whole frame")
    ax.set_ylabel("mean frame\ndifference")
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper right")
    ax.set_xlim(0, 63)
    a2 = fig.add_subplot(gs[2, :], sharex=ax)
    _style(a2, "detect_people() and people_track(): people counted on stage")
    a2.step(tc, nc, where="post", color=INK, lw=1)
    a2.set_ylim(-0.2, max(2, nc.max()) + 0.4)
    a2.set_yticks(range(0, max(2, int(nc.max())) + 1))
    a2.set_ylabel("count")
    a2.set_xlabel("time (s)")
    _save(fig, "dancer_people_masks.png")


# ---------------------------------------------------------------------------
# 18. Player page, zoom page (screenshots) and the coherent display (figure)
# ---------------------------------------------------------------------------
def screenshot(html: str, name: str, size=(1400, 900), preload_auto: bool = False) -> None:
    """Headless-Chrome screenshot of a page. With `preload_auto`, a copy of the page whose
    video preloads its data is shot instead, since headless Chrome paints no frame for a
    video with preload="metadata" until it plays."""
    if preload_auto:
        text = open(html, encoding="utf8").read().replace('preload="metadata"', 'preload="auto"') \
            .replace("preload = 'metadata'", "preload = 'auto'")
        html = os.path.join(os.path.dirname(html), "_shot_" + os.path.basename(html))
        with open(html, "w", encoding="utf8") as f:
            f.write(text)
    png = os.path.join(WORK, f"_{name}")
    profile = os.path.join(WORK, "chrome_profile")
    subprocess.run(["google-chrome", "--headless", "--disable-gpu", "--hide-scrollbars",
                    "--no-first-run", f"--user-data-dir={profile}",
                    "--allow-file-access-from-files", "--autoplay-policy=no-user-gesture-required",
                    "--virtual-time-budget=8000", f"--window-size={size[0]},{size[1]}",
                    f"--screenshot={png}", "file://" + html],
                   check=True, capture_output=True, timeout=120)
    publish_png(png, name)


def make_pages() -> None:
    import musicalgestures as mg
    from musicalgestures import limb_speed_from_landmarks, motiongram_data
    from musicalgestures._playerpage import player_page, player_proxy
    from musicalgestures._postures import segment_postures
    p = dancer_pose()
    lm, t, fps = p["landmarks"], p["time"], p["fps"]
    page_dir = os.path.join(WORK, "page")
    os.makedirs(page_dir, exist_ok=True)
    proxy = player_proxy(mg.examples.dance, os.path.join(page_dir, "dancer.mp4"), height=496)
    dur = float(t[-1] + 1 / fps)

    # --- player page
    gray = decode_rgb(mg.examples.dance, 10, 256).mean(axis=3).astype(np.float32)
    gram = motiongram_data(gray, orientation="y")
    speed = limb_speed_from_landmarks(lm[:, [L_WR, R_WR], :2], lm[:, [L_WR, R_WR], 2], fps)
    idx = [NOSE, L_WR, R_WR, L_AN, R_AN]
    xy = lm[:, idx, :2] / np.array([p["width"], p["height"]])
    notes = [dict(start=q.start, end=q.end, kind="posture", text="held posture",
                  detail=f"{q.duration:.1f} s") for q in segment_postures(lm, fps)]
    take = dict(label="Dancer", video=os.path.basename(proxy), duration=dur,
                sections=[dict(name="first half", start=0.0, end=dur / 2),
                          dict(name="second half", start=dur / 2, end=dur)],
                strips=[dict(name="y-motiongram", image=gram, start=0.0, end=dur,
                             cmap="magma", origin="upper")],
                curves=[dict(name="wrist speed", t=t, y=speed, unit="px/s", colour=AQUA)],
                keypoints=dict(names=["nose", "left wrist", "right wrist", "left ankle",
                                      "right ankle"], t=t, xy=xy),
                annotations=notes,
                summary=f"{len(notes)} held postures found by segment_postures().")
    html = player_page(os.path.join(page_dir, "player.html"), [take],
                       title="Dancer", description="The bundled dancer example with its "
                       "y-motiongram, wrist speed and held postures.")
    screenshot(str(html), "dancer_player_page.png", size=(1400, 1060), preload_auto=True)

    # --- zoom page, from an mp4 copy so the browser can play it
    zdir = os.path.join(WORK, "zoom")
    os.makedirs(zdir, exist_ok=True)
    zvid = player_proxy(mg.examples.dance, os.path.join(zdir, "dancer.mp4"), height=496)
    zhtml = mg.MgVideo(str(zvid)).zoompage()
    screenshot(str(zhtml), "dancer_zoom_page.png", preload_auto=True)

    # --- coherent display
    import librosa
    from musicalgestures._coherent import coherent_figure, cqt_rows, relative_loudness
    from musicalgestures._utils import audio_source
    y, sr = librosa.load(audio_source(mg.examples.dance), sr=22050, mono=True)
    cq = cqt_rows(y, sr, 36, 84)
    rms = librosa.feature.rms(y=y, hop_length=512)[0]
    rt = np.arange(len(rms)) * 512 / sr
    loud = relative_loudness(librosa.amplitude_to_db(rms + 1e-9), rt)
    unit = torso_px(lm)
    hips = np.nanmean(lm[:, [L_HIP, R_HIP], 1], axis=1)
    rows = [dict(kind="cqt", label="pitch (constant-Q)", height=2.0, **cq),
            dict(kind="line", label="loudness (dB re median)", t=loud["t"], y=loud["rel_db"],
                 ref=0.0, fill=True),
            dict(kind="motiongram", label="y-motiongram", height=1.4, image=gram[::-1],
                 extent=(0.0, dur), ends=("floor", "top")),
            dict(kind="lines", label="height above hips\n(torso lengths)", height=1.2,
                 lines=[dict(t=t, y=(hips - lm[:, R_WR, 1]) / unit, colour=BLUE,
                             label="right wrist"),
                        dict(t=t, y=(hips - lm[:, L_WR, 1]) / unit, colour=AQUA,
                             label="left wrist")], ref=0.0)]
    src = os.path.join(WORK, "_coherent.png")
    coherent_figure(rows, 0.0, dur, target_name=src, title="dancer.avi", width_in=10, dpi=150)
    publish_png(src, "dancer_coherent.png")


# ---------------------------------------------------------------------------
MAKERS = dict(hpss=make_hpss, ssm=make_ssm, beatstats=make_beatstats,
              trajectories=make_trajectories, mocapgram=make_mocapgram, heights=make_heights,
              modes=make_modes, functions=make_functions, postures=make_postures,
              limbspeed=make_limbspeed, blend=make_blend, subtract=make_subtract,
              warp=make_warp, noisefloor=make_noisefloor, events=make_events,
              cameracuts=make_cameracuts, masks=make_masks, pages=make_pages)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default=None,
                    help=f"comma-separated subset of: {', '.join(MAKERS)}")
    ap.add_argument("--keep-work", action="store_true",
                    help=f"keep {os.path.relpath(WORK, REPO)}/ and its pose cache")
    args = ap.parse_args()
    names = list(MAKERS) if not args.only else [n.strip() for n in args.only.split(",")]
    unknown = [n for n in names if n not in MAKERS]
    if unknown:
        ap.error(f"unknown name(s): {', '.join(unknown)}")
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(WORK, exist_ok=True)
    failed = []
    try:
        for name in names:
            print(f"{name}:")
            try:
                MAKERS[name]()
            except Exception as e:  # keep going so one failure doesn't abort the batch
                import traceback
                traceback.print_exc()
                print(f"  !! {name} failed: {e}")
                failed.append(name)
    finally:
        if not args.keep_work:
            shutil.rmtree(WORK, ignore_errors=True)
    print("Done." if not failed else f"Done; failed: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
