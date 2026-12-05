"""One display of a performance on a shared time axis: pitch, intonation, tempo, loudness, motion.

A musician reading an analysis wants to see the same moment in every view at once: the note in
the spectrum, how far it was from the target pitch, whether the tempo pushed there, how loud it
was relative to the rest, and what the body did. This module holds the rows that are general
and a figure function that stacks any of them on one time axis:

- `cqt_rows`: a constant-Q spectrum over an instrument's range, in semitone bins (three per
  semitone by default) with note names on the axis, on which a pitch line and the written
  notes of a score (as boxes) can be drawn, so a slip is a line outside its box;
- `relative_tempo`: the tempo of one recording relative to another of the same music, from
  the slope of their alignment path, smoothed over a few seconds; it returns nothing when the
  two recordings do not match well enough to be the same music;
- `relative_loudness`: a short-term level in dB relative to the recording's own median while
  playing, since a phone's automatic gain makes absolute levels meaningless; and
  `phrase_contrast`, the peak-to-trough range per phrase;
- `coherent_figure`: the stacked figure, one row per view, for A4 and for a laptop screen,
  including a motiongram row with the positions of tracked points drawn on it.

The rows that are specific to an instrument (intonation by partial, slide position) are the
caller's; `coherent_figure` draws any row given as data.
"""
from __future__ import annotations

import numpy as np

__all__ = ["cqt_rows", "relative_tempo", "relative_loudness", "phrase_contrast",
           "coherent_figure", "NOTE_NAMES"]

NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def _name(m):
    m = int(round(m))
    return NOTE_NAMES[m % 12] + str(m // 12 - 1)


def cqt_rows(y, sr: int, midi_lo: int, midi_hi: int, hop: int = 512,
             bins_per_semitone: int = 3, start: float = 0.0) -> dict:
    """A constant-Q spectrum in dB over a pitch range, for a pitch view.

    Args:
        y (np.ndarray): Mono audio.
        sr (int): Sample rate.
        midi_lo (int): Lowest note (MIDI) shown, the bottom of the instrument's range.
        midi_hi (int): Highest note shown.
        hop (int): Hop in samples. Defaults to 512 (23 ms at 22050 Hz).
        bins_per_semitone (int): Frequency bins per semitone. Defaults to 3, so a note sits in
            the middle bin of its three and a quarter-tone deviation is visible.
        start (float): Time of the first sample, s, for the returned times.

    Returns:
        dict: `db` `(bins, frames)` in dB relative to the loudest bin, `times` (s, frame
        centres), `midi` (the pitch of each bin) and `ticks` (`[[midi, name], ...]` at each C
        and F within the range).
    """
    import librosa

    n_bins = int((midi_hi - midi_lo + 1) * bins_per_semitone)
    fmin = librosa.midi_to_hz(midi_lo - (bins_per_semitone // 2) / bins_per_semitone)
    C = np.abs(librosa.cqt(np.asarray(y, float), sr=sr, hop_length=hop, fmin=fmin, n_bins=n_bins,
                           bins_per_octave=12 * bins_per_semitone))
    db = librosa.amplitude_to_db(C, ref=np.max)
    times = start + np.arange(C.shape[1]) * hop / sr
    midi = midi_lo + (np.arange(n_bins) - bins_per_semitone // 2) / bins_per_semitone
    ticks = [[m, _name(m)] for m in range(midi_lo, midi_hi + 1) if m % 12 in (0, 5)]
    return dict(db=db, times=times, midi=midi, ticks=ticks)


def relative_tempo(ta, tb, window_s: float = 4.0, step_s: float = 0.5, cost=None,
                   max_cost: float = 0.15, min_span_s: float = 10.0) -> dict:
    """Tempo of recording A relative to recording B of the same music, from their alignment path.

    Over each window of `window_s` seconds of A, the slope of B's time against A's time (a
    robust straight-line fit) is how much faster A goes: 1.1 means A plays the music in 10%
    less time than B there. Stretches where either recording pauses make the path run flat or
    steep; the fit is robust to short ones, and a window whose slope is outside 0.5 to 2 is
    left out.

    Args:
        ta (np.ndarray): Times in A along the path (non-decreasing).
        tb (np.ndarray): Matching times in B.
        window_s (float): Smoothing window, about a bar. Defaults to 4 s.
        step_s (float): Step between windows. Defaults to 0.5 s.
        cost (np.ndarray, optional): The local distance along the path (for chroma, cosine
            distance from 0 to 1). With it, a path whose median cost exceeds `max_cost` means
            the two recordings are not the same music, and nothing is returned.
        max_cost (float): See `cost`. Defaults to 0.15: a time-stretched copy of the bundled
            pianist aligns at a median of 0.01, the pianist against the dancer at 0.26.
        min_span_s (float): Shorter alignments return nothing. Defaults to 10 s.

    Returns:
        dict: `t` (window centres in A, s), `ratio`, and `reason` (empty when a curve is
        returned; otherwise why there is none). An empty curve is returned rather than a
        plausible one when the recordings do not match.
    """
    ta = np.asarray(ta, float)
    tb = np.asarray(tb, float)
    if len(ta) < 3 or ta[-1] - ta[0] < min_span_s:
        return dict(t=np.array([]), ratio=np.array([]), reason="alignment too short")
    if cost is not None and np.nanmedian(np.asarray(cost, float)) > max_cost:
        return dict(t=np.array([]), ratio=np.array([]),
                    reason=f"median alignment cost {np.nanmedian(cost):.2f} above {max_cost}: not the same music")
    out_t, out_r = [], []
    for c in np.arange(ta[0] + window_s / 2, ta[-1] - window_s / 2 + 1e-9, step_s):
        m = (ta >= c - window_s / 2) & (ta <= c + window_s / 2)
        if m.sum() < 5 or np.ptp(ta[m]) <= 0:
            continue
        x, yb = ta[m], tb[m]
        # Theil-Sen on a thinned set: median of pairwise slopes, robust to pause steps
        idx = np.linspace(0, len(x) - 1, min(len(x), 40)).astype(int)
        xs, ys = x[idx], yb[idx]
        dx = xs[None, :] - xs[:, None]
        dy = ys[None, :] - ys[:, None]
        ok = dx > 1e-6
        if not ok.any():
            continue
        slope = float(np.median(dy[ok] / dx[ok]))
        if 0.5 <= slope <= 2.0:
            out_t.append(c)
            out_r.append(slope)
    return dict(t=np.array(out_t), ratio=np.array(out_r), reason="" if out_t else "no stable slope")


def relative_loudness(db, times, playing=None, smooth_s: float = 0.4) -> dict:
    """Short-term level relative to the recording's own median while playing.

    Args:
        db (np.ndarray): Level per frame in dB (any reference).
        times (np.ndarray): Frame times, s.
        playing (np.ndarray, optional): Boolean per frame; the median is taken over these.
            Defaults to all frames.
        smooth_s (float): Moving-average window. Defaults to 0.4 s.

    Returns:
        dict: `t`, `rel_db` (NaN where not playing) and `median_db` (the reference). The
        values compare moments within one recording, never two recordings, because automatic
        gain changes the absolute level.
    """
    db = np.asarray(db, float)
    t = np.asarray(times, float)
    pl = np.ones(len(db), bool) if playing is None else np.asarray(playing, bool)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    w = max(1, int(round(smooth_s / dt)))
    sm = np.convolve(db, np.ones(w) / w, mode="same")
    med = float(np.median(sm[pl])) if pl.any() else float(np.median(sm))
    rel = np.where(pl, sm - med, np.nan)
    return dict(t=t, rel_db=rel, median_db=med)


def phrase_contrast(rel_db, times, phrases) -> list:
    """Peak-to-trough range of the relative level within each phrase.

    Args:
        rel_db (np.ndarray): From `relative_loudness`.
        times (np.ndarray): Its times.
        phrases (list): `(start, end)` seconds.

    Returns:
        list: dicts with `start`, `end`, `peak_t`, `contrast_db` (95th minus 10th percentile,
        so a single click does not set it); phrases with too few values are left out.
    """
    t = np.asarray(times, float)
    v = np.asarray(rel_db, float)
    out = []
    for a, b in phrases:
        m = (t >= a) & (t < b) & np.isfinite(v)
        if m.sum() < 5:
            continue
        x = v[m]
        out.append(dict(start=float(a), end=float(b), peak_t=float(t[m][np.argmax(x)]),
                        contrast_db=float(np.percentile(x, 95) - np.percentile(x, 10))))
    return out


#: Colours used across rows, few and consistent: one for measured lines, one for the score,
#: one diverging pair for deviations, grey for references.
COL = dict(line="#1b6ca8", score="#e6a700", sharp="#c0392b", flat="#2471a3", ok="#2e8b57",
           ref="#9a9a9a", motion="#1b9e77")


def coherent_figure(rows, t0: float, t1: float, target_name: str | None = None,
                    title: str | None = None, width_in: float = 7.8, dpi: int = 150, ax_list=None,
                    xlabel: str = "time in the recording (min:s)", marks=None):
    """Stack views of one performance on a shared time axis.

    Args:
        rows (list): One dict per row, drawn top to bottom. Keys: `kind`, `label`, `height`
            (relative), and per kind:
            `'cqt'`: `db`, `times`, `midi` from `cqt_rows`, with optional `pitch` (`t`, `midi`
            arrays), `boxes` (`[[t_start, t_end, midi], ...]`, written notes) and `ticks`;
            `'points'`: `t`, `y`, optional `band` (`(lo, hi)` shaded as the target zone),
            `limit` (values beyond it are drawn at the edge), `colour_by_sign` (True colours
            above zero and below zero apart), `ylim`, `ticks`;
            `'line'`: `t`, `y`, optional `ref` (a horizontal reference value), `ylim`,
            `marks` (`[[t, text], ...]`), `fill` (shade between the line and `ref`);
            `'band'`: `image` (RGB uint8, rows by time) spanning `extent` `(t_start, t_end)`,
            optional `yticklabels`;
            `'spec'`: `db` `(bins, frames)`, `times`, `freqs` (Hz), drawn on a log axis;
            `'motiongram'`: `image` `(positions, time)` (a motiongram, position 0 at the bottom)
            spanning `extent` `(t_start, t_end)`, optional `crop` `(lo, hi)` as fractions of the
            positions, `tracks` (`{t, x, colour, label}` with `x` as a fraction, drawn as lines
            on it with a legend) and `ends` (labels for the two ends of the position axis);
            `'lines'`: several curves on one axis, `lines` (`{t, y, colour, label}`), with
            optional `ref`, `ylim`, and a legend; gaps (NaN) stay gaps;
            `'matrix'`: any `(rows, time)` array such as a chromagram or a tempogram, with
            `matrix`, `times`, `y` (row values), optional `log`, `ticks`, `cmap`, `vmin`.
        t0 (float): Start of the shared axis, s.
        t1 (float): End, s.
        target_name (str, optional): Save to this path.
        title (str, optional): Figure title.
        width_in (float): Figure width in inches. Defaults to 7.8 (A4 portrait with margins).
        dpi (int): Defaults to 150.
        ax_list (list, optional): Draw into these axes instead of a new figure (one per row).
        xlabel (str): Label of the time axis, for a page in another language.
        marks (list, optional): `[[t, label], ...]` drawn as thin vertical lines through every
            row, with the label above the first (section boundaries).

    Returns:
        MgFigure: the figure, with the row labels in `.data`.
    """
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    from musicalgestures._utils import MgFigure

    heights = [float(r.get("height", 1.0)) for r in rows]
    own = ax_list is None
    if own:
        fig, axs = plt.subplots(len(rows), 1, figsize=(width_in, 0.9 * sum(heights) + 0.6), dpi=dpi,
                                sharex=True, gridspec_kw=dict(height_ratios=heights, hspace=0.12))
        axs = np.atleast_1d(axs)
    else:
        axs = ax_list
        fig = axs[0].figure
    for ax, r in zip(axs, rows):
        k = r["kind"]
        if k == "cqt":
            tt, mm = np.asarray(r["times"]), np.asarray(r["midi"])
            sel = (tt >= t0) & (tt <= t1)
            if sel.any():
                ax.imshow(r["db"][:, sel], origin="lower", aspect="auto", cmap="Greys", vmin=-70, vmax=0,
                          extent=(tt[sel][0], tt[sel][-1], mm[0], mm[-1]), interpolation="nearest")
            for b0, b1, m in r.get("boxes", []):
                if b1 < t0 or b0 > t1:
                    continue
                ax.add_patch(plt.Rectangle((b0, m - 0.5), b1 - b0, 1.0, fill=False, lw=0.8, ec=COL["score"]))
            if r.get("pitch") is not None:
                pt, pm = np.asarray(r["pitch"][0]), np.asarray(r["pitch"][1])
                m_ = (pt >= t0) & (pt <= t1)
                ax.plot(pt[m_], pm[m_], lw=0.9, color=COL["line"])
            tk = r.get("ticks") or []
            ax.set_yticks([x[0] for x in tk], [x[1] for x in tk], fontsize=6)
            ax.set_ylim(mm[0], mm[-1])
        elif k == "points":
            t, y = np.asarray(r["t"], float), np.asarray(r["y"], float)
            m_ = (t >= t0) & (t <= t1) & np.isfinite(y)
            lim = r.get("limit")
            yy = np.clip(y[m_], -lim, lim) if lim else y[m_]
            if r.get("band"):
                ax.axhspan(*r["band"], color=COL["ok"], alpha=0.12, lw=0)
            ax.axhline(0, color=COL["ref"], lw=0.5)
            if r.get("colour_by_sign"):
                c = np.where(yy > 0, COL["sharp"], COL["flat"])
                inside = r.get("band") and (yy >= r["band"][0]) & (yy <= r["band"][1])
                if r.get("band") is not None:
                    c = np.where(inside, COL["ok"], c)
                ax.scatter(t[m_], yy, s=5, c=c, lw=0)
            else:
                ax.scatter(t[m_], yy, s=5, color=COL["line"], lw=0)
            if r.get("ylim"):
                ax.set_ylim(*r["ylim"])
            if r.get("ticks"):
                ax.set_yticks(r["ticks"])
        elif k == "line":
            t, y = np.asarray(r["t"], float), np.asarray(r["y"], float)
            m_ = (t >= t0) & (t <= t1)
            ax.plot(t[m_], y[m_], lw=0.9, color=r.get("colour", COL["line"]))
            if r.get("ref") is not None:
                ax.axhline(r["ref"], color=COL["ref"], lw=0.5)
                if r.get("fill"):
                    ax.fill_between(t[m_], r["ref"], y[m_], color=r.get("colour", COL["line"]), alpha=0.15, lw=0)
            for mt, txt in r.get("marks", []):
                if t0 <= mt <= t1:
                    ax.annotate(txt, (mt, ax.get_ylim()[1]), fontsize=5, ha="center", va="top", color=COL["ref"])
            if r.get("ylim"):
                ax.set_ylim(*r["ylim"])
            if not m_.any() or not np.isfinite(y[m_]).any():
                ax.text(0.5, 0.5, r.get("empty", "no data"), transform=ax.transAxes, ha="center",
                        va="center", fontsize=6, color=COL["ref"])
        elif k == "band":
            a, b = r["extent"]
            img = np.asarray(r["image"])
            ax.imshow(img, aspect="auto", extent=(a, b, img.shape[0], 0), interpolation="nearest")
            labels = r.get("yticklabels") or []
            if labels:
                step = img.shape[0] / len(labels)
                ax.set_yticks([(i + 0.5) * step for i in range(len(labels))], labels, fontsize=5)
            else:
                ax.set_yticks([])
        elif k == "motiongram":
            a, b = r["extent"]
            img = np.asarray(r["image"], float)            # (positions, time), position 0 at the bottom
            lo, hi = r.get("crop", (0.0, 1.0))
            n = img.shape[0]
            i0, i1 = int(np.floor(lo * n)), int(np.ceil(hi * n))
            ax.imshow(img[i0:i1], origin="lower", aspect="auto", cmap="Greys", extent=(a, b, i0 / n, i1 / n),
                      vmin=0, vmax=np.nanpercentile(img, 99.5) or 1.0, interpolation="nearest")
            for tr in r.get("tracks", []):
                tt, xx = np.asarray(tr["t"], float), np.asarray(tr["x"], float)
                m_ = (tt >= t0) & (tt <= t1)
                ax.plot(tt[m_], xx[m_], lw=0.8, color=tr["colour"], label=tr.get("label"))
            if any(tr.get("label") for tr in r.get("tracks", [])):
                ax.legend(fontsize=5, loc="upper right", ncol=len(r["tracks"]), frameon=True, framealpha=0.8,
                          handlelength=1.2, borderpad=0.2)
            ax.set_ylim(i0 / n, i1 / n)
            if r.get("ends"):
                ax.set_yticks([i0 / n, i1 / n], list(r["ends"]), fontsize=5)
            else:
                ax.set_yticks([])
        elif k == "lines":
            for ln in r["lines"]:
                tt, yy = np.asarray(ln["t"], float), np.asarray(ln["y"], float)
                m_ = (tt >= t0) & (tt <= t1)
                ax.plot(tt[m_], yy[m_], lw=0.7, color=ln["colour"], label=ln.get("label"))
            if r.get("ref") is not None:
                ax.axhline(r["ref"], color=COL["ref"], lw=0.5)
            if r.get("ylim"):
                ax.set_ylim(*r["ylim"])
            if any(ln.get("label") for ln in r["lines"]):
                ax.legend(fontsize=5, loc="upper right", ncol=min(4, len(r["lines"])), frameon=True,
                          framealpha=0.8, handlelength=1.2, borderpad=0.2)
        elif k == "matrix":
            M = np.asarray(r["matrix"], float)
            tt, yy = np.asarray(r["times"], float), np.asarray(r["y"], float)
            sel = (tt >= t0) & (tt <= t1)
            if sel.any():
                vmax = np.nanpercentile(M[:, sel], r.get("vmax_pct", 99)) if np.isfinite(M[:, sel]).any() else 1
                ax.pcolormesh(tt[sel], yy, M[:, sel], cmap=r.get("cmap", "magma"), shading="auto",
                              vmin=r.get("vmin", np.nanpercentile(M[:, sel], 2)), vmax=vmax)
            if r.get("log"):
                ax.set_yscale("log")
            tk = r.get("ticks")
            if tk:
                ax.set_yticks([x[0] for x in tk], [x[1] for x in tk], fontsize=5)
                ax.minorticks_off()
            ax.tick_params(axis="y", labelsize=5)
        elif k == "spec":
            tt, ff = np.asarray(r["times"]), np.asarray(r["freqs"], float)
            sel = (tt >= t0) & (tt <= t1)
            if sel.any():
                ax.pcolormesh(tt[sel], ff, r["db"][:, sel], cmap="magma", shading="auto",
                              vmin=np.nanpercentile(r["db"], 5), vmax=np.nanmax(r["db"]))
            ax.set_yscale("log")
            ax.set_ylim(max(ff[ff > 0].min(), 50), ff.max())
            ax.tick_params(axis="y", labelsize=5)
        ax.set_xlim(t0, t1)
        ax.set_ylabel(r.get("label", ""), fontsize=6, rotation=0, ha="right", va="center")
        ax.tick_params(axis="both", labelsize=6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for mt, txt in (marks or []):
        if t0 <= mt <= t1:
            for ax in axs:
                ax.axvline(mt, color="#e4002b", lw=0.5, alpha=0.6)
            axs[0].annotate(txt, (mt, 1.0), xycoords=("data", "axes fraction"), fontsize=5, rotation=30,
                            ha="left", va="bottom", color="#e4002b")
    axs[-1].set_xlabel(xlabel, fontsize=6)
    axs[-1].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{int(v // 60)}:{int(v % 60):02d}"))
    if title and own:
        fig.suptitle(title, fontsize=8)
    if target_name and own:
        fig.savefig(target_name, bbox_inches="tight")
        plt.close(fig)
    return MgFigure(figure=None if own else fig, figure_type="audio.coherent",
                    data=dict(rows=[r.get("label", r["kind"]) for r in rows], t0=t0, t1=t1),
                    image=target_name)
