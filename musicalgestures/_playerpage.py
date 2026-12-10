"""A player page: a video with its visualisations and timed notes, on one clock.

The zoomable page (`zoomable_page`) is for an analyst moving through a long session. This page
is for someone looking at their own recording, such as a musician choosing between two takes
or a dancer reviewing a rehearsal. It plays the video and runs a cursor over strips (a
spectrogram, a motiongram), curves (pitch, a tracked point) and a lane of annotations, and
lists the annotations as plain sentences beside the video. Clicking a strip, a curve, an
annotation or a section seeks the video there. Tracked keypoints can be drawn over the video
as short trails, so a hand or the tip of an instrument leaves a visible path while it plays.

Several takes can be shown side by side or one at a time. When the caller gives pairs of
matching times between two takes (for example from a dynamic time warping of their audio),
seeking in one take can move the other to the same place in the music.

**The video is referenced, never embedded.** The page names the video by a relative path, so
the page is small, the recording stays where its owner put it, and the folder can be sent on
as it is. Everything else (images, curves, annotations) is embedded, so the page needs no
server and no network. A browser plays H.264 in an MP4 everywhere; HEVC from a phone camera
plays only in some browsers, so `player_proxy` makes a playable copy beside the page.
"""
from __future__ import annotations

import base64
import io
import json
import subprocess
from pathlib import Path

import numpy as np

from musicalgestures._zoomview import _array_png

__all__ = ["player_page", "player_proxy", "resample_curve", "timeline_pairs"]

#: Annotation kinds that get their own colour; any other kind is drawn in grey.
KIND_COLOURS = {
    "note": "#d95f02", "pitch": "#d95f02", "error": "#c0392b", "listen": "#7570b3",
    "timing": "#1b9e77", "motion": "#1f78b4", "breath": "#66a61e", "section": "#888888",
    "info": "#999999", "good": "#2e8b57",
}


def resample_curve(t, y, max_points: int = 20000):
    """Thin a curve to at most `max_points` samples by keeping every k-th one.

    Not a min-max decimation, because a curve such as pitch is read for its value and a
    bucket's extremes would draw a jump that was not played. Gaps (NaN) stay gaps.

    Args:
        t: Sample times in seconds.
        y: Values.
        max_points (int): Ceiling on returned samples. Defaults to 20000.

    Returns:
        tuple: `(t, y)` as float arrays.
    """
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    if len(t) <= max_points:
        return t, y
    k = int(np.ceil(len(t) / max_points))
    return t[::k], y[::k]


def timeline_pairs(ta, tb, max_pairs: int = 400):
    """Matching times of two takes, made monotone and thinned for the page.

    Args:
        ta: Times in the first take, along an alignment path.
        tb: The matching times in the second take.
        max_pairs (int): Ceiling on pairs. Defaults to 400.

    Returns:
        list: `[t_a, t_b]` pairs, non-decreasing in both.
    """
    a = np.maximum.accumulate(np.asarray(ta, float))
    b = np.maximum.accumulate(np.asarray(tb, float))
    if len(a) > max_pairs:
        idx = np.unique(np.linspace(0, len(a) - 1, max_pairs).astype(int))
        a, b = a[idx], b[idx]
    return [[round(float(x), 3), round(float(y), 3)] for x, y in zip(a, b)]


def _rgb_png(img):
    """An RGB uint8 image as a base64 PNG."""
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    buf = io.BytesIO()
    plt.imsave(buf, np.asarray(img), format="png")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _num(v, nd=3):
    v = float(v)
    return None if not np.isfinite(v) else round(v, nd)


def _take_payload(tk, max_points):
    video = str(tk["video"])
    # a leading slash is absolute on every system, though Windows reads "/home/x" as relative
    if Path(video).is_absolute() or video.startswith(("/", "\\")) or ":" in video.split("/")[0]:
        raise ValueError(f"the video must be a relative path beside the page, not {video!r}")
    out = dict(label=str(tk.get("label", video)), video=video,
               duration=float(tk["duration"]), offset=float(tk.get("offset", 0.0)))
    out["sections"] = [dict(name=str(s["name"]), start=float(s["start"]), end=float(s["end"]))
                       for s in tk.get("sections", [])]
    strips = []
    for s in tk.get("strips", []):
        img = np.asarray(s["image"])
        if img.ndim == 3 and img.dtype == np.uint8:
            png = _rgb_png(img)
        else:
            png = _array_png(img, cmap=s.get("cmap", "magma"), origin=s.get("origin", "lower"))
        st = dict(name=str(s["name"]), png=png, start=float(s.get("start", 0.0)),
                  end=float(s.get("end", tk["duration"])),
                  height=int(s.get("height", 90)), note=str(s.get("note", "")))
        if s.get("toggle"):
            st["toggle"] = str(s["toggle"])           # hidden until its button is pressed
        if s.get("legend"):
            st["legend"] = [[str(a), str(b)] for a, b in s["legend"]]
        if s.get("ymin") is not None:
            # a strip with a value axis (a pitch spectrum) can carry a line and boxes on it
            st.update(ymin=float(s["ymin"]), ymax=float(s["ymax"]),
                      ticks=[[float(v), str(lab)] for v, lab in s.get("ticks", [])])
            ov = []
            for c in s.get("overlays", []):
                t, y = resample_curve(c["t"], c["y"], max_points)
                ov.append(dict(t=[_num(v, 3) for v in t], y=[_num(v, 3) for v in y],
                               colour=str(c.get("colour", "#1b6ca8"))))
            st["overlays"] = ov
            st["boxes"] = [[round(float(a), 3), round(float(b), 3), round(float(v), 2)]
                           for a, b, v in s.get("boxes", [])]
        strips.append(st)
    out["strips"] = strips
    curves = []
    for c in tk.get("curves", []):
        t, y = resample_curve(c["t"], c["y"], max_points)
        curves.append(dict(name=str(c["name"]), band=str(c.get("band", c["name"])),
                           kind=str(c.get("kind", "line")), unit=str(c.get("unit", "")),
                           colour=str(c.get("colour", "#9ecbff")),
                           t=[_num(v, 3) for v in t], y=[_num(v, 3) for v in y],
                           ymin=_num(c["ymin"]) if c.get("ymin") is not None else _num(np.nanmin(y)),
                           ymax=_num(c["ymax"]) if c.get("ymax") is not None else _num(np.nanmax(y)),
                           ticks=[[float(v), str(lab)] for v, lab in c.get("ticks", [])],
                           height=int(c.get("height", 90)), note=str(c.get("note", ""))))
    out["curves"] = curves
    kp = tk.get("keypoints")
    if kp is not None:
        t = np.asarray(kp["t"], float)
        xy = np.asarray(kp["xy"], float)                    # (N, K, 2), 0-1 of the frame
        if len(t) > max_points:
            k = int(np.ceil(len(t) / max_points))
            t, xy = t[::k], xy[::k]
        q = np.where(np.isfinite(xy), np.round(xy * 10000), -1).astype(int)
        out["keypoints"] = dict(names=[str(n) for n in kp["names"]],
                                connections=[[int(a), int(b)] for a, b in kp.get("connections", [])],
                                colours=list(kp.get("colours", [])),
                                trail=float(kp.get("trail", 1.5)),
                                t=[round(float(v), 3) for v in t],
                                xy=[q[:, j, :].ravel().tolist() for j in range(q.shape[1])])
    out["annotations"] = sorted(
        [dict(start=float(a["start"]), end=float(a.get("end", a["start"])),
              kind=str(a.get("kind", "info")), text=str(a["text"]),
              detail=str(a.get("detail", "")))
         for a in tk.get("annotations", [])], key=lambda a: a["start"])
    out["summary"] = str(tk.get("summary", ""))
    return out


def player_page(out: str | Path, takes, title: str = "Recording", description: str = "",
                sync=None, legend=None, max_points: int = 20000, pair=None,
                trails: bool = True, labels: dict | None = None, description_label: str | None = None,
                fold_over: int = 200, kind_colours: dict | None = None):
    """Write a self-contained page that plays videos with synchronised views and notes.

    Args:
        out: Path of the HTML file to write.
        takes (list): One dict per video, with keys
            `label`; `video` (path relative to the page; an absolute path is refused);
            `duration` (s);
            `sections`, a list of `{name, start, end}` that the page offers as jumps
            (the pieces of a programme, the parts of a lecture);
            `strips`, a list of `{name, image, start, end}` where `image` is a `(rows, time)`
            array drawn with a colour map (`cmap`, `origin`) or an RGB uint8 image, spanning
            `start` to `end` seconds; a strip with `ymin` and `ymax` (its value axis, such as
            MIDI pitch for a constant-Q spectrum) can also carry `ticks`, `overlays` (curves
            `{t, y, colour}` drawn on it) and `boxes` (`[[start, end, value], ...]`, drawn one
            unit high, such as the written notes of a score);
            `curves`, a list of `{name, t, y}` with optional `band` (curves with the same band
            share one panel), `kind` (`'line'` or `'points'`), `unit`, `colour`, `ymin`,
            `ymax` and `ticks` (`[[value, label], ...]`);
            `keypoints`, `{names, t, xy}` with `xy` as `(N, K, 2)` in fractions of the frame
            width and height, drawn as trails of `trail` seconds over the video, with the
            current position interpolated to the frame shown; optional `connections`
            (`[[i, j], ...]`) draw a skeleton between the points, behind its own button;
            a strip may carry `legend` (`[[label, colour], ...]`) and `toggle` (a button text:
            the strip is hidden until the button is pressed, for a research view);
            `annotations`, a list of `{start, end, kind, text, detail}`, listed beside the
            video and drawn on their own lane;
            `summary`, a short text shown above the annotation list.
        title (str): Page title.
        description (str): Plain-language introduction shown under the title; paragraphs
            separated by blank lines.
        sync (list, optional): `{a, b, pairs}` dicts: take indices and matching times from
            `timeline_pairs`. With one, the page offers to keep take `b` at the place in
            the music that take `a` is at when you seek or start playing. Each list covers
            the stretch between its first and last pair (one piece, say), so pieces played
            in a different order in two takes are given as one list each.
        legend (dict, optional): Annotation kind to the explanation shown in the key.
        kind_colours (dict, optional): Annotation kind to a CSS colour, added to and overriding
            `KIND_COLOURS`; kinds in neither are grey.
        max_points (int): Ceiling on samples per curve and keypoint track. Defaults to 20000.
        trails (bool): Whether the keypoint trails are drawn over the video when the page opens.
            A button turns them on and off either way. Defaults to True.
        description_label (str, optional): The title of the folded description. A description
            longer than `fold_over` is folded whether or not a label is given (the label then
            defaults to `labels['about']`, "About this page"); it is closed when the page opens.
        labels (dict, optional): Button texts in the page's language: `trails`, `skeleton`,
            `side`, `link`, and the titles of folded text, `about` and `summary`. Defaults to
            English.
        fold_over (int): Text longer than this many characters (the description, a take's
            summary) is folded into a closed section with a short title, so the video and the
            views are in view when the page opens; shorter text is shown as is. Defaults to 200.
        pair (tuple, optional): Indices of the two takes shown side by side when the page
            opens. With more than two takes the page has two pickers to choose any pair.
            Defaults to the first two.

    Returns:
        Path: The file written.
    """
    payload = dict(title=str(title), description=str(description),
                   takes=[_take_payload(tk, max_points) for tk in takes],
                   sync=[dict(a=int(s["a"]), b=int(s["b"]),
                              pairs=[[float(x), float(y)] for x, y in s["pairs"]])
                         for s in (sync or [])],
                   colours={**KIND_COLOURS, **(kind_colours or {})}, legend=dict(legend or {}),
                   pair=[int(i) for i in pair] if pair is not None else None,
                   trails=bool(trails), labels=dict(labels or {}),
                   description_label=str(description_label) if description_label else None,
                   fold_over=int(fold_over))
    html = (_TEMPLATE.replace("__TITLE__", _esc(title))
            .replace("__DATA__", json.dumps(payload, ensure_ascii=False, separators=(",", ":"))))
    out = Path(out)
    out.write_text(html, encoding="utf8")
    return out


def _esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def player_proxy(video, out: str | Path, height: int = 720, fps: float | None = None,
                 hwaccel: str | None = None, crf: int = 23) -> Path:
    """An H.264 and AAC copy of a video that every browser plays, for `player_page`.

    Args:
        video: Source video.
        out: Path of the copy, normally beside the page.
        height (int): Frame height; the width keeps the aspect ratio. Defaults to 720.
        fps (float, optional): Frame rate. Defaults to None, the source's own, since a
            player for motion should not drop the frames that show it.
        hwaccel (str, optional): `'cuda'` decodes on an NVIDIA GPU and encodes with NVENC.
        crf (int): Quality for the software encoder. Defaults to 23.

    Returns:
        Path: The copy. An existing file is kept, not rebuilt.
    """
    out = Path(out)
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y"]
    vf = [] if fps is None else [f"fps={fps}"]
    if hwaccel == "cuda":
        cmd += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-i", str(video)]
        vf.append(f"scale_cuda=-2:{height}")
        cmd += ["-vf", ",".join(vf), "-c:v", "h264_nvenc", "-preset", "p5", "-cq", str(crf)]
    else:
        cmd += ["-i", str(video)]
        vf.append(f"scale=-2:{height}")
        cmd += ["-vf", ",".join(vf), "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf)]
    cmd += ["-pix_fmt", "yuv420p"] if hwaccel != "cuda" else []
    cmd += ["-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True)
    return out


#: One string, not an asset beside the page, because the page has to work from a folder that
#: was sent on. A light ground, since the reader is a musician at a laptop rather than an
#: analyst in a dark room; strips keep their own colour maps. System fonts, no network.
_TEMPLATE = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
 :root{--bg:#fafaf7;--fg:#1d1d24;--dim:#6b6b78;--line:#dedee6;--card:#ffffff;--hl:#d95f02;--sel:#fff4e8}
 @media (prefers-color-scheme:dark){:root{--bg:#15151b;--fg:#e8e8ee;--dim:#9a9aa8;--line:#2c2c38;--card:#1d1d25;--sel:#33261a}}
 *{box-sizing:border-box}
 body{margin:0;background:var(--bg);color:var(--fg);
      font:14px/1.5 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
      font-variant-numeric:tabular-nums}
 header{padding:14px 16px 6px;max-width:1500px;margin:0 auto}
 h1{font-size:20px;margin:0 0 4px}
 .desc p{margin:4px 0;max-width:900px;color:var(--fg)}
 details.descfold summary{cursor:pointer;color:var(--hl);font-size:14px;margin:2px 0}
 #ctl{display:flex;gap:16px;flex-wrap:wrap;align-items:center;padding:6px 16px;max-width:1500px;margin:0 auto}
 #ctl label{color:var(--dim);font-size:13px}
 select{background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:4px;padding:2px 6px;font-size:13px}
 button{background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:4px;
        padding:3px 10px;font-size:13px;cursor:pointer}
 button.on{border-color:var(--hl);color:var(--hl)}
 #takes{display:grid;gap:14px;padding:8px 16px 24px;max-width:1500px;margin:0 auto}
 #takes.side{grid-template-columns:1fr 1fr}
 @media (max-width:900px){#takes.side{grid-template-columns:1fr}}
 .take{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:10px;min-width:0}
 .take h2{font-size:16px;margin:0 0 6px}
 .vw{position:relative;background:#000;border-radius:4px;overflow:hidden}
 video{width:100%;display:block;max-height:52vh;background:#000}
 .ov{position:absolute;left:0;top:0;pointer-events:none}
 .secs{display:flex;flex-wrap:wrap;gap:4px;margin:8px 0}
 .secs button{font-size:12px;padding:2px 8px}
 canvas.bands{width:100%;display:block;cursor:crosshair;margin-top:6px}
 .hint{color:var(--dim);font-size:12px;margin:4px 0}
 .summary{margin:8px 0;padding:6px 8px;border-left:3px solid var(--hl);background:var(--sel)}
 .summary p{margin:2px 0}
 ol.notes{list-style:none;margin:6px 0 0;padding:0;max-height:34vh;overflow:auto;border-top:1px solid var(--line)}
 ol.notes li{padding:5px 6px;border-bottom:1px solid var(--line);cursor:pointer;display:flex;gap:8px}
 ol.notes li:hover{background:var(--sel)}
 ol.notes li.now{background:var(--sel);outline:1px solid var(--hl)}
 .tm{color:var(--dim);min-width:52px}
 .kd{display:inline-block;min-width:62px;font-size:11px;padding:0 5px;border-radius:3px;color:#fff;height:18px;margin-top:1px;text-align:center}
 .det{color:var(--dim);font-size:12px}
 .key{display:flex;flex-wrap:wrap;gap:10px;font-size:12px;color:var(--dim);padding:0 16px;max-width:1500px;margin:0 auto}
 kbd{border:1px solid var(--line);border-radius:3px;padding:0 4px;font-size:11px}
</style>
<header><h1 id="ttl"></h1><div class="desc" id="desc"></div></header>
<div id="ctl"></div>
<div class="key" id="key"></div>
<div id="takes"></div>
<script>
const D = __DATA__;
const $ = (t, c, p) => { const e = document.createElement(t); if (c) e.className = c; if (p) p.appendChild(e); return e; };
document.getElementById('ttl').textContent = D.title;
const desc = document.getElementById('desc');
// with a label, the description folds away so the video is in view on opening; the choice is
// remembered per viewer when the browser allows it, and the page works when it does not
// long text is folded into a closed section, so the video is in view when the page opens
const fold = (parent, label, text) => { if (text.length <= D.fold_over && !label) return parent;
  const det = $('details', 'descfold', parent); const sm = $('summary', '', det);
  sm.textContent = label; det.open = false; return det; };
let descBox = desc;
if (D.description_label || D.description.length > D.fold_over){
  descBox = fold(desc, D.description_label || (D.labels.about || 'About this page'), D.description);
}
D.description.split(/\n\s*\n/).filter(s => s.trim()).forEach(s => { $('p', '', descBox).textContent = s; });
const fmt = t => { t = Math.max(0, t); const m = Math.floor(t / 60), s = t - 60 * m;
  return m + ':' + (s < 10 ? '0' : '') + s.toFixed(1); };
const kcol = k => D.colours[k] || '#999999';

// key of annotation kinds in use
const kinds = [...new Set(D.takes.flatMap(t => t.annotations.map(a => a.kind)))];
const key = document.getElementById('key');
kinds.forEach(k => { const s = $('span', '', key); const b = $('span', 'kd', s); b.textContent = k;
  b.style.background = kcol(k); if (D.legend[k]) s.append(' ' + D.legend[k]); });

// ---- one panel per take -------------------------------------------------------
const panels = D.takes.map((T, ti) => makePanel(T, ti));
function makePanel(T, ti){
  const P = {T, ti, t0: 0, t1: T.duration, drag: null};
  const box = $('section', 'take', document.getElementById('takes'));
  P.box = box;
  $('h2', '', box).textContent = T.label;
  const vw = $('div', 'vw', box);
  const v = $('video', '', vw); v.controls = true; v.preload = 'metadata'; v.src = T.video;
  v.setAttribute('playsinline', '');
  P.v = v;
  const ov = $('canvas', 'ov', vw); P.ov = ov; P.ovx = ov.getContext('2d');
  P.verr = $('div', 'hint', box);
  v.addEventListener('error', () => { P.verr.textContent =
    'The video ' + T.video + ' could not be played here. Put it in the same folder as this page; '
    + 'the views below still work.'; });
  const secs = $('div', 'secs', box);
  const all = $('button', '', secs); all.textContent = 'whole take';
  all.onclick = () => { P.t0 = 0; P.t1 = T.duration; draw(P); };
  T.sections.forEach(s => { const b = $('button', '', secs); b.textContent = s.name;
    b.title = fmt(s.start) + ' to ' + fmt(s.end);
    b.onclick = () => { P.t0 = s.start; P.t1 = s.end; seek(P, s.start); draw(P); }; });
  const c = $('canvas', 'bands', box); c.tabIndex = 0; P.c = c; P.ctx = c.getContext('2d');
  $('div', 'hint', box).innerHTML = 'Click to go there, scroll to zoom, drag to move, <kbd>0</kbd> for the whole take.';
  // images
  P.imgs = T.strips.map(s => { const i = new Image(); i.onload = () => draw(P);
    i.src = 'data:image/png;base64,' + s.png; return i; });
  // bands: strips, then one band per curve group, then annotations
  P.groups = []; const gi = {};
  T.curves.forEach(cv => { if (!(cv.band in gi)){ gi[cv.band] = P.groups.length;
    P.groups.push({name: cv.band, curves: [], height: cv.height}); } P.groups[gi[cv.band]].curves.push(cv); });
  if (T.summary){ const s0 = $('div', 'summary', box);
    const s = T.summary.length > D.fold_over ? fold(s0, D.labels.summary || 'Summary', T.summary) : s0;
    T.summary.split(/\n\s*\n/).filter(x => x.trim()).forEach(x => { $('p', '', s).textContent = x; }); }
  const ol = $('ol', 'notes', box); P.items = [];
  T.annotations.forEach(a => { const li = $('li', '', ol);
    const tm = $('span', 'tm', li); tm.textContent = fmt(a.start);
    const kd = $('span', 'kd', li); kd.textContent = a.kind; kd.style.background = kcol(a.kind);
    const tx = $('span', '', li); tx.textContent = a.text;
    if (a.detail){ const d = $('div', 'det', tx); d.textContent = a.detail; }
    li.onclick = () => { seek(P, Math.max(0, a.start - 1)); centre(P, a.start); };
    P.items.push(li); });
  // events
  c.addEventListener('wheel', e => { e.preventDefault();
    const w = c.clientWidth, t = x2t(P, e.offsetX, w), k = Math.exp(e.deltaY * 0.0015);
    let a = t - (t - P.t0) * k, b = t + (P.t1 - t) * k;
    if (b - a < 1){ const m = (a + b) / 2; a = m - 0.5; b = m + 0.5; }
    P.t0 = Math.max(0, a); P.t1 = Math.min(T.duration, b); draw(P); }, {passive: false});
  c.addEventListener('mousedown', e => { P.drag = {x: e.offsetX, t0: P.t0, t1: P.t1, moved: false}; });
  c.addEventListener('mousemove', e => { const d = P.drag; if (!d) return;
    if (Math.abs(e.offsetX - d.x) > 4) d.moved = true; if (!d.moved) return;
    const w = c.clientWidth, dt = (e.offsetX - d.x) / w * (d.t1 - d.t0);
    let a = d.t0 - dt, b = d.t1 - dt; if (a < 0){ b -= a; a = 0; }
    if (b > T.duration){ a -= b - T.duration; b = T.duration; }
    P.t0 = Math.max(0, a); P.t1 = b; draw(P); });
  c.addEventListener('mouseup', e => { const d = P.drag; P.drag = null;
    if (d && !d.moved){ seek(P, x2t(P, d.x, c.clientWidth)); } });
  c.addEventListener('mouseleave', () => { P.drag = null; });
  c.addEventListener('keydown', e => { if (e.key === '0'){ P.t0 = 0; P.t1 = T.duration; draw(P); } });
  let raf = null;
  const tick = () => { draw(P); overlay(P); if (!v.paused) raf = requestAnimationFrame(tick); };
  v.addEventListener('play', () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(tick); linkFrom(P, 'play'); });
  v.addEventListener('pause', () => { cancelAnimationFrame(raf); draw(P); overlay(P); linkFrom(P, 'pause'); });
  v.addEventListener('seeked', () => { draw(P); overlay(P); });
  v.addEventListener('loadedmetadata', () => { overlay(P); });
  return P;
}
const x2t = (P, x, w) => P.t0 + (x / w) * (P.t1 - P.t0);
const t2x = (P, t, w) => (t - P.t0) / (P.t1 - P.t0) * w;
function seek(P, t, fromLink){ P.v.currentTime = t; draw(P); overlay(P); if (!fromLink) linkFrom(P, 'seek'); }
function centre(P, t){ const span = P.t1 - P.t0; if (t < P.t0 || t > P.t1){
  P.t0 = Math.max(0, t - span / 2); P.t1 = Math.min(P.T.duration, P.t0 + span); } draw(P); }

const STRIP_H = 80, LANE = 22, AXIS = 22;
function layout(P){
  const dpr = window.devicePixelRatio || 1, w = P.c.clientWidth;
  const h = P.T.strips.reduce((s, x) => s + (shown(x) ? x.height : 0), 0) + P.groups.reduce((s, g) => s + g.height, 0) + LANE + AXIS;
  P.c.width = w * dpr; P.c.height = h * dpr; P.c.style.height = h + 'px';
  P.ctx.setTransform(dpr, 0, 0, dpr, 0, 0); return {w, h};
}
function draw(P){
  const {w, h} = layout(P), ctx = P.ctx, T = P.T, cs = getComputedStyle(document.body);
  const dim = cs.getPropertyValue('--dim'), line = cs.getPropertyValue('--line');
  ctx.clearRect(0, 0, w, h); let y = 0;
  ctx.font = '11px system-ui, sans-serif';
  // A line through samples a..b. Where several samples fall in one pixel column, the column
  // draws their minimum and maximum, so no peak is skipped and the picture does not depend on
  // the panel's width; with fewer samples than pixels every sample is drawn as it is.
  function envelopeLine(ctx, cv, a, b, w, P, Y){
    ctx.beginPath(); let pen = false, col = null, lo = 0, hi = 0, first = 0, last = 0;
    const flush = () => { if (col === null) return;
      if (pen) ctx.lineTo(col, Y(first)); else { ctx.moveTo(col, Y(first)); pen = true; }
      ctx.lineTo(col, Y(lo)); ctx.lineTo(col, Y(hi)); ctx.lineTo(col, Y(last)); col = null; };
    for (let i = a; i < b; i++){ const v = cv.y[i];
      if (v === null){ flush(); pen = false; continue; }
      const x = Math.round(t2x(P, cv.t[i], w));
      if (x !== col){ flush(); col = x; lo = hi = first = v; }
      if (v < lo) lo = v; if (v > hi) hi = v; last = v; }
    flush(); ctx.stroke(); }
  T.strips.forEach((s, i) => { const im = P.imgs[i];
    if (!shown(s)) return;
    if (im.complete && im.naturalWidth){
      const span = s.end - s.start, sx = (P.t0 - s.start) / span * im.naturalWidth,
            sw = (P.t1 - P.t0) / span * im.naturalWidth;
      ctx.drawImage(im, sx, 0, Math.max(1, sw), im.naturalHeight, 0, y, w, s.height); }
    if (s.ymin !== undefined){
      const Y = v => y + s.height - (v - s.ymin) / (s.ymax - s.ymin) * s.height;
      ctx.strokeStyle = '#e6a700'; ctx.lineWidth = 1;
      (s.boxes || []).forEach(([b0, b1, v]) => { if (b1 < P.t0 || b0 > P.t1) return;
        const xa = t2x(P, b0, w), xb = t2x(P, b1, w); ctx.strokeRect(xa, Y(v + 0.5), Math.max(1, xb - xa), Y(v - 0.5) - Y(v + 0.5)); });
      (s.overlays || []).forEach(cv => { ctx.strokeStyle = cv.colour; ctx.lineWidth = 1.4;
        const a = Math.max(0, lowerBound(cv.t, P.t0) - 1), b = Math.min(cv.t.length, lowerBound(cv.t, P.t1) + 1);
        envelopeLine(ctx, cv, a, b, w, P, Y); });
      ctx.lineWidth = 1; ctx.fillStyle = '#555';
      (s.ticks || []).forEach(([v, lab]) => { if (v >= s.ymin && v <= s.ymax) ctx.fillText(lab, w - 30, Y(v) + 3); });
    }
    label(ctx, s.name, y);
    if (s.legend){ let lx = w - 8; ctx.font = '11px system-ui, sans-serif';
      for (let k = s.legend.length - 1; k >= 0; k--){ const [lab, col] = s.legend[k];
        const tw = ctx.measureText(lab).width; lx -= tw + 22;
        ctx.fillStyle = 'rgba(255,255,255,0.85)'; ctx.fillRect(lx - 3, y + 3, tw + 20, 15);
        ctx.fillStyle = col; ctx.fillRect(lx, y + 9, 12, 3); ctx.fillStyle = '#222'; ctx.fillText(lab, lx + 15, y + 14); } }
    y += s.height; });
  P.groups.forEach(g => {
    const lo = Math.min(...g.curves.map(c => c.ymin)), hi = Math.max(...g.curves.map(c => c.ymax));
    const Y = v => y + g.height - 4 - (v - lo) / Math.max(1e-9, hi - lo) * (g.height - 8);
    ctx.strokeStyle = line; ctx.strokeRect(0.5, y + 0.5, w - 1, g.height - 1);
    const ticks = g.curves.flatMap(c => c.ticks);
    ctx.fillStyle = dim;
    ticks.forEach(([v, lab]) => { if (v < lo || v > hi) return; const yy = Y(v);
      ctx.globalAlpha = 0.35; ctx.beginPath(); ctx.moveTo(0, yy); ctx.lineTo(w, yy); ctx.stroke();
      ctx.globalAlpha = 1; ctx.fillText(lab, w - 34, yy - 2); });
    g.curves.forEach(cv => {
      ctx.strokeStyle = cv.colour; ctx.fillStyle = cv.colour; ctx.lineWidth = 1.3;
      let a = lowerBound(cv.t, P.t0) - 1, b = lowerBound(cv.t, P.t1) + 1;
      a = Math.max(0, a); b = Math.min(cv.t.length, b);
      const step = Math.max(1, Math.floor((b - a) / (3 * w)));
      if (cv.kind === 'points'){
        for (let i = a; i < b; i += step){ if (cv.y[i] === null) continue;
          ctx.beginPath(); ctx.arc(t2x(P, cv.t[i], w), Y(cv.y[i]), 2.2, 0, 7); ctx.fill(); }
      } else { envelopeLine(ctx, cv, a, b, w, P, Y); }
    });
    ctx.lineWidth = 1; label(ctx, g.name + (g.curves[0].unit ? ' (' + g.curves[0].unit + ')' : ''), y);
    y += g.height; });
  // annotation lane
  T.annotations.forEach(a => { if (a.end < P.t0 || a.start > P.t1) return;
    const xa = t2x(P, Math.max(a.start, P.t0), w), xb = t2x(P, Math.min(Math.max(a.end, a.start + 0.2), P.t1), w);
    ctx.fillStyle = kcol(a.kind); ctx.fillRect(xa, y + 4, Math.max(3, xb - xa), LANE - 8); });
  // sections, faint
  T.sections.forEach(s => { if (s.end < P.t0 || s.start > P.t1) return;
    ctx.fillStyle = dim; ctx.globalAlpha = 0.12;
    const xa = t2x(P, Math.max(s.start, P.t0), w), xb = t2x(P, Math.min(s.end, P.t1), w);
    ctx.fillRect(xa, 0, xb - xa, y); ctx.globalAlpha = 1; });
  y += LANE;
  // axis
  ctx.fillStyle = dim; ctx.strokeStyle = dim;
  const span = P.t1 - P.t0, st = Math.pow(10, Math.floor(Math.log10(span / 6)));
  const nice = [1, 2, 5, 10].map(m => m * st).find(v => span / v <= 9) || st;
  for (let t = Math.ceil(P.t0 / nice) * nice; t <= P.t1; t += nice){ const x = t2x(P, t, w);
    ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x, y + 4); ctx.stroke();
    ctx.fillText(fmt(t).replace(/\.0$/, ''), x + 2, y + 15); }
  // playhead
  const pt = P.v.currentTime || 0;
  if (pt >= P.t0 && pt <= P.t1){ const x = t2x(P, pt, w);
    ctx.strokeStyle = '#e4002b'; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, y); ctx.stroke(); ctx.lineWidth = 1; }
  else if (!P.v.paused && !P.drag && pt > P.t1){ const sp = P.t1 - P.t0;
    P.t0 = Math.min(pt, P.T.duration - sp); P.t1 = P.t0 + sp; }
  // the annotation under the playhead
  let cur = -1; T.annotations.forEach((a, i) => { if (pt >= a.start - 0.3 && pt <= Math.max(a.end, a.start + 1.5)) cur = i; });
  P.items.forEach((li, i) => li.classList.toggle('now', i === cur));
  // follow the current comment inside its own list only; the page stays where the reader put it
  if (cur >= 0 && cur !== P.cur && !P.v.paused){ const li = P.items[cur], ol = li.parentElement;
    const r = li.getBoundingClientRect(), q = ol.getBoundingClientRect();
    if (r.top < q.top || r.bottom > q.bottom) ol.scrollTop += r.top - q.top - q.height / 3; }
  P.cur = cur;
}
function label(ctx, s, y){ ctx.save(); ctx.font = '11px system-ui, sans-serif';
  const w = ctx.measureText(s).width + 8; ctx.fillStyle = 'rgba(0,0,0,0.55)'; ctx.fillRect(2, y + 2, w, 15);
  ctx.fillStyle = '#fff'; ctx.fillText(s, 6, y + 13); ctx.restore(); }
function lowerBound(a, x){ let lo = 0, hi = a.length; while (lo < hi){ const m = (lo + hi) >> 1; if (a[m] < x) lo = m + 1; else hi = m; } return lo; }

// keypoint trails over the video
const TRAIL_COLOURS = ['#ff3b30', '#ffcc00', '#34c759', '#0a84ff', '#bf5af2', '#ff9f0a', '#64d2ff'];
let showTrails = D.trails !== false, showSkeleton = false;
const toggles = {};
const shown = s => !s.toggle || toggles[s.toggle];
function kpAt(K, j, t){ const i = lowerBound(K.t, t); if (i <= 0 || i >= K.t.length) return null;
  const xy = K.xy[j], a = i - 1, f = (t - K.t[a]) / Math.max(1e-9, K.t[i] - K.t[a]);
  const X0 = xy[2 * a], Y0 = xy[2 * a + 1], X1 = xy[2 * i], Y1 = xy[2 * i + 1];
  if (X0 < 0 || Y0 < 0 || X1 < 0 || Y1 < 0) return null;
  return [X0 + f * (X1 - X0), Y0 + f * (Y1 - Y0)]; }
function overlay(P){
  const K = P.T.keypoints, v = P.v, ov = P.ov, ctx = P.ovx;
  const W = v.clientWidth, H = v.clientHeight; ov.width = W; ov.height = H;
  ov.style.width = W + 'px'; ov.style.height = H + 'px';
  ctx.clearRect(0, 0, W, H);
  if (!K || !showTrails || !v.videoWidth) return;
  const s = Math.min(W / v.videoWidth, H / v.videoHeight), dw = v.videoWidth * s, dh = v.videoHeight * s;
  const ox = (W - dw) / 2, oy = (H - dh) / 2, t = v.currentTime;
  const b = lowerBound(K.t, t), a = lowerBound(K.t, t - K.trail);
  K.names.forEach((n, j) => { const xy = K.xy[j], col = K.colours[j] || TRAIL_COLOURS[j % TRAIL_COLOURS.length];
    ctx.strokeStyle = col; ctx.lineWidth = 2.5; ctx.lineCap = 'round';
    let px = null;
    for (let i = a; i < Math.min(b + 1, K.t.length); i++){
      const X = xy[2 * i], Y = xy[2 * i + 1]; if (X < 0 || Y < 0){ px = null; continue; }
      const x = ox + X / 10000 * dw, y = oy + Y / 10000 * dh;
      if (px){ ctx.globalAlpha = 0.2 + 0.8 * (i - a) / Math.max(1, b - a);
        ctx.beginPath(); ctx.moveTo(px[0], px[1]); ctx.lineTo(x, y); ctx.stroke(); }
      px = [x, y]; }
    ctx.globalAlpha = 1;
    // the point now, interpolated to the frame on screen rather than the last pose sample
    const cur = kpAt(K, j, t);
    if (cur){ const x = ox + cur[0] / 10000 * dw, y = oy + cur[1] / 10000 * dh;
      if (px){ ctx.beginPath(); ctx.moveTo(px[0], px[1]); ctx.lineTo(x, y); ctx.stroke(); }
      px = [x, y]; }
    if (px){ ctx.fillStyle = col; ctx.beginPath(); ctx.arc(px[0], px[1], 4, 0, 7); ctx.fill();
      ctx.font = '12px system-ui'; ctx.fillText(n, px[0] + 6, px[1] - 6); } });
  if (showSkeleton && K.connections && K.connections.length){
    ctx.strokeStyle = 'rgba(255,255,255,0.8)'; ctx.lineWidth = 2;
    K.connections.forEach(([i, j]) => { const a = kpAt(K, i, t), b = kpAt(K, j, t); if (!a || !b) return;
      ctx.beginPath(); ctx.moveTo(ox + a[0] / 10000 * dw, oy + a[1] / 10000 * dh);
      ctx.lineTo(ox + b[0] / 10000 * dw, oy + b[1] / 10000 * dh); ctx.stroke(); }); }
}

// ---- controls -------------------------------------------------------------------
const ctl = document.getElementById('ctl'), wrap = document.getElementById('takes');
let mode = D.takes.length > 1 ? 'side' : 'one', which = 0, link = D.sync.length > 0;
// side by side shows two takes, chosen in the two pickers; with two takes, both
let pair = [D.pair ? D.pair[0] : 0, D.pair ? D.pair[1] : Math.min(1, D.takes.length - 1)];
function applyMode(){ wrap.className = mode === 'side' ? 'side' : '';
  panels.forEach((P, i) => { P.box.hidden = mode === 'one' ? i !== which : !pair.includes(i);
    if (P.box.hidden) P.v.pause(); });
  if (mode === 'side'){ wrap.appendChild(panels[pair[0]].box); wrap.appendChild(panels[pair[1]].box); }
  panels.forEach(P => { if (!P.box.hidden){ draw(P); overlay(P); } }); refreshButtons(); }
const btns = [];
function button(txt, fn, on){ const b = $('button', '', ctl); b.textContent = txt; b.onclick = () => { fn(); refreshButtons(); }; btns.push([b, on]); return b; }
function refreshButtons(){ btns.forEach(([b, on]) => b.classList.toggle('on', on())); }
if (D.takes.length > 1){
  button('side by side', () => { mode = 'side'; applyMode(); }, () => mode === 'side');
  if (D.takes.length > 2){
    [0, 1].forEach(k => { const sel = $('select', '', ctl); sel.setAttribute('aria-label', k ? 'right take' : 'left take');
      D.takes.forEach((T, i) => { const o = $('option', '', sel); o.value = i; o.textContent = T.label; });
      sel.value = pair[k];
      sel.onchange = () => { const v = +sel.value; if (v === pair[1 - k]) pair[1 - k] = pair[k]; pair[k] = v;
        mode = 'side'; document.querySelectorAll('#ctl select').forEach((x, j) => x.value = pair[j]); applyMode(); }; });
  }
  D.takes.forEach((T, i) => button(T.label, () => { mode = 'one'; which = i; applyMode(); }, () => mode === 'one' && which === i));
}
const L = Object.assign({trails: 'trails on the video', skeleton: 'skeleton', link: 'keep the takes at the same place'}, D.labels || {});
if (D.takes.some(T => T.keypoints)) button(L.trails, () => { showTrails = !showTrails; panels.forEach(overlay); }, () => showTrails);
if (D.takes.some(T => T.keypoints && T.keypoints.connections && T.keypoints.connections.length))
  button(L.skeleton, () => { showSkeleton = !showSkeleton; panels.forEach(overlay); }, () => showSkeleton);
[...new Set(D.takes.flatMap(T => T.strips.map(s => s.toggle).filter(Boolean)))].forEach(name =>
  button(name, () => { toggles[name] = !toggles[name]; panels.forEach(P => draw(P)); }, () => !!toggles[name]));
if (D.sync.length) button(L.link, () => { link = !link; }, () => link);

// matching places between takes
function mapTime(pairs, t, fwd){ const A = pairs.map(p => p[fwd ? 0 : 1]), B = pairs.map(p => p[fwd ? 1 : 0]);
  if (t <= A[0]) return B[0] + (t - A[0]); if (t >= A[A.length - 1]) return B[B.length - 1] + (t - A[A.length - 1]);
  const i = lowerBound(A, t); const f = (t - A[i - 1]) / Math.max(1e-9, A[i] - A[i - 1]);
  return B[i - 1] + f * (B[i] - B[i - 1]); }
function linkFrom(P, what){
  if (!link || P.linking) return;
  const t = P.v.currentTime, done = new Set();
  D.sync.forEach(s => { let other = null, fwd = true;
    if (s.a === P.ti) other = panels[s.b]; else if (s.b === P.ti){ other = panels[s.a]; fwd = false; }
    if (!other || other.box.hidden || done.has(other)) return;
    // a list of pairs covers one stretch (a piece); outside it, this list says nothing
    const col = s.pairs.map(p => p[fwd ? 0 : 1]);
    if (t < col[0] - 2 || t > col[col.length - 1] + 2) return;
    done.add(other);
    other.linking = true;
    if (what === 'seek' || what === 'play') seek(other, Math.max(0, mapTime(s.pairs, P.v.currentTime, fwd)), true);
    if (what === 'play') other.v.play().catch(() => {});
    if (what === 'pause') other.v.pause();
    setTimeout(() => { other.linking = false; }, 300); });
}
addEventListener('resize', () => panels.forEach(P => { draw(P); overlay(P); }));
applyMode();
window.__player = {panels, D};
</script>
</html>
"""
