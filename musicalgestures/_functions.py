"""Action functions: segments of body motion labelled by what the motion is for.

The taxonomy of music-related body motion in performers (Jensenius, Wanderley, Godøy and
Leman 2010, "Musical gestures: concepts and methods in research", in Godøy and Leman (eds),
*Musical Gestures: Sound, Movement, and Meaning*, Routledge) has four functions, ordered from
the closest to the loosest link to the sound:

- sound-producing: movements that directly generate sound, divided into excitation
  (striking, plucking, bowing, blowing) and modification (altering pitch or timbre, such as
  fingering or moving a trombone slide);
- sound-facilitating: movements that support sound production without making sound
  themselves, such as a pianist's arm movement for dynamics, breath support, phrasing
  motion of the trunk, or a foot keeping time;
- sound-accompanying: motion that follows or traces the sound without producing it, such
  as a hand rising with the pitch, air guitar or dancing;
- communicative: actions that convey meaning, emotion or instructions to other performers
  or the audience, such as a nod to cue an entrance or a bow.

The categories overlap in practice, and a function is an interpretation, not something a
recording marks. This module holds what is general: turning per-frame labels of one body
part into spans, and summarising the share of time and of motion in each function per
time window. The rules that decide a label from the sound and the motion belong to the
instrument and are the caller's; state them with their limits.
"""
from __future__ import annotations

import numpy as np

__all__ = ["ACTION_FUNCTIONS", "function_spans", "function_summary"]

#: The four functions, in the order of the taxonomy, with one-line definitions.
ACTION_FUNCTIONS = {
    "sound-producing": "movements that directly generate sound (excitation) or change it (modification)",
    "sound-facilitating": "movements that support sound production without making sound (support, phrasing, entrainment)",
    "sound-accompanying": "motion that follows or traces the sound without producing it",
    "communicative": "actions that convey meaning or instructions to others (looks, nods, cues, bows)",
}


def function_spans(times, labels, energy=None, min_span: float = 0.3, part: str = "") -> list:
    """Per-frame labels of one body part as spans.

    Args:
        times (np.ndarray): `(F,)` seconds.
        labels (array): `(F,)` label per frame; an empty string or None is no label (still,
            or not classified).
        energy (np.ndarray, optional): `(F,)` motion per frame (speed); summed per span.
        min_span (float): Shorter runs are merged into their neighbour when it has the same
            label on both sides, or dropped. Defaults to 0.3 s.
        part (str): Body part name stored with each span.

    Returns:
        list: dicts with `part`, `function`, `detail` (the text after a colon in the label,
        for example `phrasing` in `sound-facilitating: phrasing`), `start`, `end` and
        `energy`.
    """
    t = np.asarray(times, float)
    lab = np.array(["" if x is None else str(x) for x in labels], dtype=object)
    e = np.zeros(len(t)) if energy is None else np.nan_to_num(np.asarray(energy, float))
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    runs = []
    i = 0
    while i < len(lab):
        j = i
        while j < len(lab) and lab[j] == lab[i]:
            j += 1
        runs.append([lab[i], i, j])
        i = j
    # bridge short gaps between equal labels, then drop short runs
    k = 1
    while k < len(runs) - 1:
        a, b, c = runs[k - 1], runs[k], runs[k + 1]
        if (b[2] - b[1]) * dt < min_span and a[0] == c[0] and a[0]:
            runs[k - 1] = [a[0], a[1], c[2]]
            del runs[k:k + 2]
        else:
            k += 1
    out = []
    for lb, a, b in runs:
        if not lb or (b - a) * dt < min_span:
            continue
        fn, _, det = lb.partition(":")
        out.append(dict(part=part, function=fn.strip(), detail=det.strip(), start=float(t[a]),
                        end=float(t[b - 1] + dt), energy=float(e[a:b].sum() * dt)))
    return out


def function_summary(spans, windows) -> dict:
    """Share of time and of motion per function, per window and body part.

    Args:
        spans (list): From `function_spans`, any number of body parts.
        windows (dict): Name to `(start, end)` seconds (the pieces of a programme).

    Returns:
        dict: window name to `{part: {function: {time_pct, energy_pct}}}`, where `time_pct` is
        the share of the window's duration and `energy_pct` the share of that part's labelled
        motion in the window.
    """
    out = {}
    for name, (a, b) in windows.items():
        res: dict = {}
        dur = float(b - a)
        for s in spans:
            lo, hi = max(a, s["start"]), min(b, s["end"])
            if hi <= lo:
                continue
            frac = (hi - lo) / max(s["end"] - s["start"], 1e-9)
            d = res.setdefault(s["part"], {}).setdefault(s["function"], dict(time=0.0, energy=0.0))
            d["time"] += hi - lo
            d["energy"] += s["energy"] * frac
        for part, fns in res.items():
            tot = sum(v["energy"] for v in fns.values()) or 1.0
            res[part] = {fn: dict(time_pct=round(100 * v["time"] / dur, 1),
                                  energy_pct=round(100 * v["energy"] / tot, 1)) for fn, v in fns.items()}
        out[name] = res
    return out
