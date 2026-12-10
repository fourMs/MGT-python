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
TILE_H = 400      # height of the top row of square-ish tiles
STRIP_H = 104     # height of each full-width strip
QOM_COLOUR = (120, 190, 255)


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


def qom_panel(qom: np.ndarray, w: int, h: int) -> Image.Image:
    im = Image.new("RGB", (w, h), (18, 24, 40))
    d = ImageDraw.Draw(im)
    q = np.asarray(qom, float)
    k = max(1, len(q) // w)                       # light smoothing, then one value per pixel column
    q = np.convolve(q, np.ones(k * 3) / (k * 3), mode="same")
    xs = np.linspace(0, len(q) - 1, w).astype(int)
    v = q[xs] / q.max()
    pad = 14
    pts = [(x, h - pad - v[x] * (h - 2 * pad)) for x in range(w)]
    d.polygon([(0, h - pad)] + pts + [(w - 1, h - pad)], fill=(30, 52, 86))
    d.line(pts, fill=QOM_COLOUR, width=2)
    return im


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=None)
    ap.add_argument("--frame", type=int, default=700, help="frame shown in the pose and motion panels")
    args = ap.parse_args()
    t0 = time.time()

    work = args.work or tempfile.mkdtemp(prefix="mgt_collage_")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    dancer = os.path.join(work, "dancer.avi")
    shutil.copy(SRC, dancer)
    os.chdir(work)

    import musicalgestures as mg

    mv = mg.MgVideo(dancer)

    # 1. pose: MediaPipe skeleton rendered over the video (one frame)
    pose_video = mv.pose(model="mediapipe", device="cpu", overlay=True, save_data=False,
                         save_average_pose=False, save_trajectories=False).filename
    pose_img = read_frame(pose_video, args.frame)

    # 2. motion image: frame difference of the same frame
    motion_video = mv.motion().filename
    motion = read_frame(motion_video, args.frame).astype(float)
    motion_img = np.clip(motion * 6.0, 0, 255).astype(np.uint8)   # display gain only

    # 3. multishot (chronophotograph) and 4. time-coloured composite
    ms, _plate = mg.multishot(dancer, n_bodies=7, start=5, end=40)
    ms = ms[..., ::-1]                                              # returned as BGR
    tc = mg.time_composite(dancer)["picture"]

    # 5. horizontal motiongram and 6. horizontal videogram
    mv.motiongrams()
    mgh = np.array(Image.open(os.path.join(work, "dancer_mgh.png")).convert("RGB"))
    vgs = mv.videograms()
    vgh = np.array(Image.open(os.path.join(work, "dancer_vgh.png")).convert("RGB"))

    # 7. slitscan
    ss, _ = mg.slitscan(dancer)
    ss = ss[..., ::-1]                                              # returned as BGR

    # 8. quantity of motion
    qom, _fps = mg.quantity_of_motion(dancer)

    # layout
    cols = 4
    tw = (W - 2 * M - (cols - 1) * G) // cols
    sw = W - 2 * M
    n_strips = 4
    H = M + TILE_H + G + n_strips * STRIP_H + (n_strips - 1) * G + M
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    f = font(15)

    def place(im: Image.Image, x: int, y: int, name: str):
        canvas.paste(im, (x, y))
        d.text((x + 10, y + 8), name, font=f, fill=LABEL, stroke_width=2, stroke_fill=(0, 0, 0, ))

    tiles = [("pose", fit(pose_img, tw, TILE_H)),
             ("motion", fit(motion_img, tw, TILE_H)),
             ("multishot", fit(ms, tw, TILE_H)),
             ("time_composite", fit(tc, tw, TILE_H))]
    for i, (name, im) in enumerate(tiles):
        place(im, M + i * (tw + G), M, name)

    y = M + TILE_H + G
    strips = [("motiongram", stretch(mgh, sw, STRIP_H, 0.65)),
              ("videogram", stretch(vgh, sw, STRIP_H, 0.65)),
              ("slitscan", stretch(ss, sw, STRIP_H, 0.8)),
              ("quantity of motion", qom_panel(qom, sw, STRIP_H))]
    for name, im in strips:
        place(im, M, y, name)
        y += STRIP_H + G

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    canvas.save(OUT, optimize=True)
    print(f"{OUT}: {canvas.size[0]}x{canvas.size[1]} px, {os.path.getsize(OUT) / 1024:.0f} kB, "
          f"{time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
