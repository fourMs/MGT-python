#!/usr/bin/env python
"""Build the README header collage: eight MGT visualisations of the bundled dancer.avi.

Every panel comes from a musicalgestures function run on a copy of ``dancer.avi``
(MGT writes its outputs beside the input, so the work happens in a scratch folder).
MediaPipe is the only pose backend used; ultralytics is never imported.

    python scripts/generate_readme_collage.py [--work DIR] [--frame N]

Writes ``docs/images/mgt_readme_collage.png`` (opaque dark background, about 1920 px wide).
"""
from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "musicalgestures", "examples", "dancer.avi")
OUT = os.path.join(REPO, "docs", "images", "mgt_readme_collage.png")

W = 1920          # canvas width
M = 24            # outer margin
G = 14            # gutter
BG = (11, 15, 26)
LABEL = (190, 198, 214)
TILE_H = 520      # height of the top row of square-ish tiles
STRIP_H = 156     # height of each full-width strip
BOX_W = 380       # install-command box, bottom right, beside the quantity-of-motion curve
INSTALL = "pip install musicalgestures"   # PyPI name, see pyproject.toml


def font(size: int):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def read_frame(path: str, index: int) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, f = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot read frame {index} of {path}")
    return cv2.cvtColor(f, cv2.COLOR_BGR2RGB)


def strongest_frame(path: str) -> int:
    """Index of the frame of the motion video with the most motion (mean brightness)."""
    cap = cv2.VideoCapture(path)
    best, best_i, i = -1.0, 0, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        m = float(f.mean())
        if m > best:
            best, best_i = m, i
        i += 1
    cap.release()
    return best_i


def fit(img: np.ndarray, w: int, h: int) -> Image.Image:
    """Scale to cover w x h, cropping the overflow around the centre."""
    im = Image.fromarray(img).convert("RGB")
    s = max(w / im.width, h / im.height)
    im = im.resize((max(w, round(im.width * s)), max(h, round(im.height * s))), Image.LANCZOS)
    x, y = (im.width - w) // 2, (im.height - h) // 2
    return im.crop((x, y, x + w, y + h))


def stretch(img: np.ndarray, w: int, h: int, crop_rows: float = 1.0) -> Image.Image:
    """Strips keep their whole time axis; the space axis is squeezed to the panel height."""
    im = Image.fromarray(img[: int(img.shape[0] * crop_rows)]).convert("RGB")
    return im.resize((w, h), Image.LANCZOS)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=None)
    ap.add_argument("--cmap", default="winter", help="colour map of the time composite")
    ap.add_argument("--reuse", action="store_true", help="reuse panels cached in --work (for layout iteration)")
    ap.add_argument("--frame", type=int, default=None, help="frame shown in the pose and motion panels")
    args = ap.parse_args()
    t0 = time.time()

    work = args.work or tempfile.mkdtemp(prefix="mgt_collage_")
    cache = os.path.join(work, "panels.npz")
    if args.reuse and os.path.exists(cache):
        z = np.load(cache)
        pose_img, motion_img, ms, tc, mgh, vgh, ss = (z[k] for k in
                                                     ("pose", "motion", "ms", "tc", "mgh", "vgh", "ss"))
    else:
        shutil.rmtree(work, ignore_errors=True)
        os.makedirs(work)
        dancer = os.path.join(work, "dancer.avi")
        shutil.copy(SRC, dancer)
        os.chdir(work)

        import musicalgestures as mg

        mv = mg.MgVideo(dancer)

        # the frame shown in the pose and motion panels: the strongest motion, unless --frame is given
        motion_video = mv.motion().filename
        frame = args.frame if args.frame is not None else strongest_frame(motion_video)

        # pose: MediaPipe skeleton rendered over the video (one frame)
        pose_video = mv.pose(model="mediapipe", device="cpu", overlay=True, save_data=False,
                             save_average_pose=False, save_trajectories=False).filename
        pose_img = read_frame(pose_video, frame)

        # motion history of the same frame: the dancer's trail over the last 25 frames
        history_video = mv.motionvideo().history(history_length=25, normalize=True).filename
        motion_img = read_frame(history_video, frame)

        # multishot (chronophotograph, returned as BGR) and the time-coloured composite
        ms, _plate = mg.multishot(dancer, n_bodies=7, start=5, end=40)
        ms = np.ascontiguousarray(ms[..., ::-1])
        tc = mg.time_composite(dancer, cmap=args.cmap)["picture"]

        # horizontal motiongram and horizontal videogram
        mv.motiongrams()
        mgh = np.array(Image.open(os.path.join(work, "dancer_mgh.png")).convert("RGB"))
        mv.videograms()
        vgh = np.array(Image.open(os.path.join(work, "dancer_vgh.png")).convert("RGB"))

        # slitscan (returned as BGR)
        ss, _ = mg.slitscan(dancer)
        ss = np.ascontiguousarray(ss[..., ::-1])
        np.savez(cache, pose=pose_img, motion=motion_img, ms=ms, tc=tc, mgh=mgh, vgh=vgh, ss=ss)

    # layout: a band of four tall tiles (the multishot widest), then three full-width strips
    # (the last one shortened to leave room for the install line)
    H = 1080
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    f = font(15)

    def place(im: Image.Image, x: int, y: int, name: str):
        canvas.paste(im, (x, y))
        tw_ = d.textlength(name, font=f)
        d.rectangle((x, y, x + tw_ + 20, y + 28), fill=BG)               # plain label chip
        d.text((x + 10, y + 6), name, font=f, fill=LABEL)

    inner = W - 2 * M - 3 * G
    wide = 690
    small = (inner - wide) // 3
    widths = [small, small, wide, inner - wide - 2 * small]
    tiles = [("pose", pose_img), ("history", motion_img), ("multishot", ms), ("time_composite", tc)]
    x = M
    for (name, img), w in zip(tiles, widths):
        place(fit(img, w, TILE_H), x, M, name)
        x += w + G

    sw = W - 2 * M
    y = M + TILE_H + G
    strips = [("motiongram", stretch(mgh, sw, STRIP_H, 0.72)),
              ("videogram", stretch(vgh, sw, STRIP_H, 0.72)),
              ("slitscan", stretch(ss, sw - BOX_W - G, STRIP_H, 0.8))]
    for name, im in strips:
        place(im, M, y, name)
        y += STRIP_H + G

    # install command, lightly set apart, aligned to the right margin, beside the slitscan
    by = y - STRIP_H - G
    bx = W - M - BOX_W
    d.rounded_rectangle((bx, by, bx + BOX_W, by + STRIP_H), radius=10, fill=(26, 34, 54), outline=(48, 60, 88))
    fb = font(19)
    text_w = d.textlength("$ " + INSTALL, font=fb)
    tx, ty = bx + (BOX_W - text_w) / 2, by + STRIP_H / 2 - 12
    d.text((tx, ty), "$", font=fb, fill=(110, 122, 148))
    d.text((tx + d.textlength("$ ", font=fb), ty), INSTALL, font=fb, fill=(226, 232, 244))

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    canvas.save(OUT, optimize=True)
    if os.path.getsize(OUT) > 1024 * 1024:   # 256-colour palette to bring the PNG under about 1 MB
        canvas.quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG).save(OUT, optimize=True)
    print(f"{OUT}: {canvas.size[0]}x{canvas.size[1]} px, {os.path.getsize(OUT) / 1024:.0f} kB, "
          f"{time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
