"""The levels of a motion signal: every periodicity in it, from the slow to the fast.

**Music runs at several temporal levels at the same time**, and that is how it is made,
not a fault of the measurement. A pianist's hands move faster than the beat, the beat is
grouped in bars, bars in phrases, and a passage may come round again after half a minute.
A motion signal carries all of these together. `motion_levels` lists them, each with its
period, its strength against a stated null, its steadiness over time and a flag when it
falls on the encoder's frame lattice, and groups those that stand at a small whole-number
ratio into one metrical family. It promotes no level to "the tempo": `motiontempo()`
reports one level among these, the strongest in most windows of the beat range.

Two estimators are used, the two the tempo functions use. Above `min_rate` (20 per
minute, a period of 3 s) the signal is read in windows of 12 s (`_fold.window_spectra`),
as `motiontempo()` reads it. Below it a window holds too few cycles, and a repetition is
read from the autocorrelation of the smoothed signal (`_fold.slow_candidates`), as
`estimate_period(search='slow')` reads it.

`motion_tempogram` is the picture of the same windowed spectra: time along one axis, rate
on a logarithmic axis, wide enough for the repetition of a passage and the hands at once.
"""
from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:                              # pragma: no cover - typing only
    import musicalgestures
    from musicalgestures._utils import MgFigure

__all__ = ["motion_levels", "sound_levels", "motion_tempogram", "motion_tempogram_view",
           "mg_motion_levels", "mg_motion_tempogram"]

#: The range of musical pulse in which `motiontempo()` looks for a tempo, per minute.
BEAT_RANGE = (40.0, 240.0)
#: Ratios at which two levels are taken to be one metre counted at two levels.
RATIOS = (1.5, 2.0, 3.0, 4.0)


def _prominence(magnitude: np.ndarray) -> np.ndarray:
    from musicalgestures._motiontempo import _local_prominence
    return _local_prominence(magnitude)


def _null_signals(x: np.ndarray, spread: float, count: int, seed: int = 0):
    """Signals with the broad spectrum of `x` and none of its order.

    The power spectrum of the whole signal is averaged over a band of `spread` to each
    side of every frequency (a share of it: the same width on a logarithmic axis), which
    keeps its slope (motion has more energy the slower it is) and its broad bumps (the
    smoothness of a gesture), and spreads its lines, which a periodicity makes, also one
    that moves by `tolerance`. Random amplitudes and phases are then drawn around it, as
    `_fold.slow_candidates` does.
    """
    rng = np.random.default_rng(seed)
    n = len(x)
    power = np.abs(np.fft.rfft(x - x.mean())) ** 2
    k = np.arange(len(power))
    low = np.clip(np.floor(k / (1 + spread)).astype(int), 0, len(power) - 1)
    high = np.clip(np.ceil(k * (1 + spread)).astype(int) + 1, 1, len(power))
    total = np.concatenate([[0.0], np.cumsum(power)])
    spectrum = np.sqrt((total[high] - total[low]) / np.maximum(high - low, 1))
    for _ in range(int(count)):
        draw = (rng.normal(size=len(spectrum)) + 1j * rng.normal(size=len(spectrum))) / np.sqrt(2)
        yield np.fft.irfft(spectrum * draw, n)


def _ratio_label(ratio: float, tolerance: float) -> str:
    """A ratio between levels as a small fraction, or as a decimal when it is none."""
    fraction = Fraction(ratio).limit_denominator(2)
    if fraction > 0 and abs(np.log(ratio / float(fraction))) <= np.log1p(tolerance):
        return str(fraction)
    return f"{ratio:.2f}"


def _families(levels: list, tolerance: float) -> list:
    """Group levels at small whole-number ratios (3/2, 2, 3, 4) into metrical families."""
    parent = list(range(len(levels)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(levels)):
        for j in range(i + 1, len(levels)):
            low, high = sorted((levels[i]["rate"], levels[j]["rate"]))
            if any(abs(np.log(high / low / r)) <= np.log1p(tolerance) for r in RATIOS):
                parent[root(j)] = root(i)
    groups: dict = {}
    for i in range(len(levels)):
        groups.setdefault(root(i), []).append(i)
    families = []
    for number, members in enumerate(sorted(groups.values(),
                                            key=lambda m: -max(levels[i]["rate"] for i in m))):
        base = min(levels[i]["rate"] for i in members)
        for i in members:
            levels[i]["family"] = number
            levels[i]["ratio"] = _ratio_label(levels[i]["rate"] / base, tolerance)
        families.append({"family": number, "base_rate": base,
                         "rates": sorted(levels[i]["rate"] for i in members)})
    return families


def _on_lattice(rate: float, fs: float, frame_locked, tolerance: float) -> bool:
    """Whether a rate (per minute) falls on a frame lattice or one of its harmonics."""
    for lattice in frame_locked or ():
        base = 60.0 * fs / float(lattice["period"])
        k = round(rate / base)
        if k >= 1 and abs(rate - k * base) <= tolerance:
            return True
    return False


def _supported(rate: float, reference, tolerance: float):
    if reference is None:
        return None
    return bool(any(abs(np.log(rate / r)) <= np.log1p(tolerance) for r in reference if r > 0))


def _reference_rates(reference) -> list | None:
    """Rates per minute from a list of numbers, a list of levels or a `motion_levels` result."""
    if reference is None:
        return None
    if isinstance(reference, dict):
        reference = reference["levels"]
    rates = []
    for item in reference:
        if isinstance(item, dict):
            if item.get("significant", True):
                rates.append(float(item["rate"]))
        else:
            rates.append(float(item))
    return rates


def _fast_levels(x, fs, window, hop, min_rate, max_rate, tolerance, alpha, surrogates,
                 min_presence, reference):
    from scipy.ndimage import maximum_filter1d

    from musicalgestures._fold import window_spectra

    spectra = window_spectra(x, fs, window=window, hop=hop)
    if len(spectra["times"]) < 2:
        return [], float("nan")
    freqs = spectra["freqs"]
    band = np.flatnonzero((freqs * 60 >= min_rate) & (freqs * 60 <= max_rate))
    prominence = _prominence(spectra["magnitude"])
    profile = prominence.mean(axis=0)
    #: The null: signals whose power spectrum is the signal's own averaged over three
    #: tolerances to each side, with random phases, read in the same windows. Their mean
    #: prominence per rate is what the slope of the spectrum, its broad bumps and the
    #: shortness of the windows give by themselves; a level's strength is its mean
    #: prominence over that.
    null_profiles, null_windows = [], []
    for surrogate in _null_signals(x, 3 * tolerance, surrogates):
        p = _prominence(window_spectra(surrogate, fs, window=window, hop=hop)["magnitude"])
        null_profiles.append(p.mean(axis=0))
        null_windows.append(p)
    typical = np.maximum(np.median(null_profiles, axis=0), 1e-12)
    strength = profile / typical
    #: One chance level for the whole range: the strength that 1 - alpha of the null
    #: signals stay below at their strongest rate, so that looking at every rate at once
    #: does not by itself produce levels.
    chance = float(np.quantile([np.max((p / typical)[band]) for p in null_profiles], 1 - alpha))
    resolution = 60.0 / window / 2                        # half a bin of the window, per minute
    inner = band[1:-1]
    peaks = inner[(strength[inner] > strength[inner - 1]) & (strength[inner] >= strength[inner + 1])
                  & (strength[inner] > 1.0)]
    peaks = peaks[np.argsort(strength[peaks])[::-1]]
    levels: list = []
    for k in peaks:
        a, b, c = strength[k - 1], strength[k], strength[k + 1]
        shift = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
        rate = float((freqs[k] + shift * (freqs[1] - freqs[0])) * 60.0)
        width = max(tolerance * rate, resolution)
        #: A level that moves by `tolerance` over the recording shows as neighbouring
        #: peaks; within twice that of a stronger one, a peak is part of it. No metrical
        #: ratio is that close (the nearest, 5/4, is 25%).
        if any(abs(np.log(rate / level["rate"])) <= np.log1p(2 * tolerance) for level in levels):
            continue
        near = np.flatnonzero(np.abs(freqs * 60 - rate) <= width)
        here = prominence[:, near].max(axis=1)
        #: What a null window reaches over a stretch of rates this wide, anywhere in the
        #: range: pooled over the range, since the null at this very rate keeps some of
        #: the level's own energy, spread by the averaging.
        threshold = np.quantile(np.concatenate([
            maximum_filter1d(p[:, band], size=len(near), axis=1).ravel() for p in null_windows]),
            1 - alpha)
        present = here > threshold
        presence = float(np.mean(present))
        #: A level must be above chance on average AND stand out in some windows: a
        #: share of `alpha` of windows does so by chance alone.
        significant = bool(b > chance and presence >= min_presence)
        if not significant and not (presence >= min_presence and _supported(rate, reference,
                                                                            tolerance)):
            continue
        levels.append({"rate": rate, "period": 60.0 / rate, "strength": float(b),
                       "chance": chance, "significant": significant,
                       "presence": presence, "present": present,
                       "times": spectra["times"], "method": "spectrum"})
    return levels, chance


def _slow_levels(x, fs, min_period, tolerance, alpha, surrogates, min_correlation, reference):
    from scipy.signal import butter, filtfilt

    from musicalgestures._fold import fold_signal, slow_candidates

    #: Smoothed below the beat range as well as to a quarter of the shortest period: the
    #: autocorrelation of a steady beat peaks at every multiple of its period, and those
    #: multiples are the beat again, not a slower level.
    cutoff = min(4.0 / min_period, 0.75 * BEAT_RANGE[0] / 60.0, 0.45 * fs)
    try:
        found = slow_candidates(x, fs, min_period, None, alpha, surrogates, cutoff=cutoff)
    except ValueError:
        return [], float("nan")
    chance = max(found["chance"], min_correlation)
    b, a = butter(2, cutoff / (fs / 2))
    smooth = filtfilt(b, a, x - x.mean())
    levels: list = []
    for period, correlation in zip(found["periods"], found["correlations"]):
        rate = 60.0 / period
        significant = bool(correlation >= chance)
        #: A passage seen three times rarely beats chance on its own. A lag that the
        #: reference (the sound) also repeats at is listed, as not significant, so that
        #: the motion's share in the repetition can be read.
        if not significant and not _supported(rate, reference, tolerance):
            continue
        if any(abs(np.log(period / level["period"])) <= np.log1p(tolerance) for level in levels):
            continue
        rows = np.nan_to_num(fold_signal(smooth, fs, period=period)["matrix"])
        others = [np.delete(rows, i, axis=0).mean(axis=0) for i in range(len(rows))]
        agree = [np.corrcoef(row, other)[0, 1] for row, other in zip(rows, others)]
        present = np.nan_to_num(agree) >= min_correlation
        levels.append({"rate": rate, "period": float(period), "strength": float(correlation),
                       "chance": float(chance), "significant": significant,
                       "presence": float(np.mean(present)), "present": present,
                       "times": (np.arange(len(rows)) + 0.5) * period,
                       "method": "autocorrelation"})
    return levels, float(chance)


def motion_levels(signal, fs: float, window: float = 12.0, hop: float = 4.0,
                  min_rate: float = 20.0, max_rate: float = 480.0, tolerance: float = 0.08,
                  clean: bool = True, frame_locked=None, reference=None, alpha: float = 0.05,
                  surrogates: int = 100, min_correlation: float = 0.25,
                  min_presence: float = 0.1, ranges=("slow", "fast")) -> dict:
    """Every periodicity in a motion signal, from tens of seconds to several per second.

    Music runs at several temporal levels at once, and none of them is the tempo by
    right: the hands, the beat, the bar, the phrase and the repetition of a passage are
    all in the motion together. This function lists the levels that stand above chance,
    each with how strong and how steady it is, and promotes none of them.

    From `min_rate` up, the signal is read in windows (`_fold.window_spectra`), and each
    window's spectrum is taken relative to its own median within an octave to each side
    (its prominence). A level is a peak of the prominence averaged over the windows.
    **The null** is signals with the same broad spectrum (the octave median) and random
    phases, read the same way: a level's `strength` is its mean prominence over theirs at
    the same rate, and it is reported when it beats `chance`, the strength that 95% of
    those signals stay below at their strongest rate anywhere in the range. Its
    `presence` is the share of windows in which it stands, within `tolerance`, above the
    level 95% of the null's windows stay below there: near 1 for a steady level, near
    0.05 for one that is not there.

    Below `min_rate` (slower than every 3 s), the window holds too few cycles, and a level
    is a peak of the autocorrelation of the smoothed signal (`_fold.slow_candidates`),
    whose `strength` is the correlation and whose `chance` is what 95% of signals with the
    same smoothness and random phases stay below, and at least `min_correlation`. Its
    `presence` is the share of its cycles that correlate with the mean of the others by
    `min_correlation` or more. A repetition seen only three times rarely beats chance, so
    a slow lag that coincides with a level of `reference` is listed as well, with
    `significant` False.

    Levels at 3/2, 2, 3 or 4 times each other (within `tolerance`) form one metrical
    family. A sharp burst of motion once per beat has components at two and three times
    the beat as well, so a family's faster members are a subdivision or the shape of the
    beat's gesture; `present` tells them apart where they come and go on their own. A level that falls on a frame lattice of `frame_locked`, or on one of its
    harmonics, within half a window's resolution, has `frame_locked` True: the lattice
    has been removed, but motion at that rate cannot be told from what remains of it.

    Args:
        signal: One value per frame, such as a quantity of motion. Any envelope works,
            such as a sound's onset strength (see `sound_levels`).
        fs (float): Its sampling rate in Hz.
        window (float): Window length in seconds for the fast range. Defaults to 12, as
            `motiontempo()`.
        hop (float): Step between windows in seconds for the fast range. Defaults to 4,
            as `motiontempo()`.
        min_rate (float): Where the fast range starts and the slow one ends, per minute.
            Defaults to 20, four cycles in a window of 12 s.
        max_rate (float): Fastest rate looked for, per minute. Defaults to 480, eight
            per second, beyond the fastest repeated motion of a hand. Capped at two
            fifths of the sampling rate.
        tolerance (float): Relative width of a level, for presence, for families and for
            support by the reference. Defaults to 0.08, as `motiontempo()`.
        clean (bool): Remove the encoder's frame-locked rhythm first, with
            `remove_frame_locked`, and flag against what it found. Defaults to True. Pass
            False with `frame_locked` when the signal is already cleaned.
        frame_locked (list, optional): Lattices to flag against, as `remove_frame_locked`
            or `quantity_of_motion(report=True)` return them (dicts with `period` in frames).
        reference (optional): Rates per minute, a list of levels, or the result of this
            function or `sound_levels` on another signal of the same recording. Each level
            gets `supported`: whether the reference has a significant level within
            `tolerance`. None leaves `supported` as None.
        alpha (float): The share of null signals allowed to reach a level. Defaults to 0.05.
        surrogates (int): Number of null signals. Defaults to 100.
        min_correlation (float): Least correlation of a slow level. Defaults to 0.25.
        ranges (tuple): `'slow'`, `'fast'` or both. Defaults to both.

    Returns:
        dict: `levels`, a list of dicts from slow to fast, each with `rate` (per minute),
        `period` (s), `method` (`'autocorrelation'` or `'spectrum'`), `strength`,
        `chance`, `significant`, `presence` (0 to 1), `present` and `times` (per window,
        or per cycle for a slow level, whether it stands out, and when), `frame_locked`,
        `supported` (None
        without a reference), `family` (an index into `families`) and `ratio` (to the
        slowest level of its family, such as `'1'`, `'3/2'` or `'2'`); `families`, a list
        of dicts with `family`, `base_rate` and `rates`; `frame_locked` (the lattices
        flagged against); and `chance` (`{'spectrum': ..., 'autocorrelation': ...}`).
        An empty `levels` says that nothing in the signal repeats above chance.
    """
    from musicalgestures._motiontempo import remove_frame_locked

    x = np.asarray(signal, dtype=float)
    x = np.where(np.isfinite(x), x, np.nanmedian(x) if np.isfinite(x).any() else 0.0)
    lattices = list(frame_locked or [])
    if clean:
        x, removed = remove_frame_locked(x)
        lattices += removed
    references = _reference_rates(reference)
    max_rate = min(float(max_rate), 0.4 * fs * 60.0)
    fast, slow = [], []
    fast_chance = slow_chance = float("nan")
    if "fast" in ranges:
        fast, fast_chance = _fast_levels(x, fs, window, hop, min_rate, max_rate, tolerance,
                                         alpha, surrogates, min_presence, references)
    if "slow" in ranges:
        slow, slow_chance = _slow_levels(x, fs, 60.0 / min_rate, tolerance, alpha,
                                         max(surrogates, 200), min_correlation, references)
    levels = sorted(slow + fast, key=lambda level: level["rate"])
    resolution = 60.0 / window / 2
    for level in levels:
        level["frame_locked"] = _on_lattice(level["rate"], fs, lattices, resolution)
        level["supported"] = _supported(level["rate"], references, tolerance)
    families = _families(levels, tolerance)
    return {"levels": levels, "families": families, "frame_locked": lattices,
            "chance": {"spectrum": fast_chance, "autocorrelation": slow_chance}}


def sound_levels(y, sr: float, hop_length: int = 512, **kwargs) -> dict:
    """The levels of a recording's sound, to hold the levels of its motion against.

    The fast range is read from the onset strength (librosa), which rises at every
    attack; the slow range from the loudness (RMS), which shows a passage coming round
    again. Both with `motion_levels`, so that the two are measured the same way.

    Args:
        y: The sound, mono.
        sr (float): Its sampling rate.
        hop_length (int): Samples between envelope values. Defaults to 512.
        **kwargs: For `motion_levels` (`window`, `hop`, `min_rate`, `max_rate`, ...).

    Returns:
        dict: As `motion_levels`, with `onset_strength`, `loudness` and `fs` (the
        envelopes' rate) added.
    """
    from librosa.feature import rms
    from librosa.onset import onset_strength

    y = np.asarray(y, dtype=float)
    onsets = onset_strength(y=y, sr=sr, hop_length=hop_length)
    loudness = rms(y=y, hop_length=hop_length)[0]
    fs = sr / hop_length
    kwargs = {**kwargs, "clean": False}
    kwargs.pop("ranges", None)
    fast = motion_levels(onsets, fs, ranges=("fast",), **kwargs)
    slow = motion_levels(loudness, fs, ranges=("slow",), **kwargs)
    levels = sorted(slow["levels"] + fast["levels"], key=lambda level: level["rate"])
    families = _families(levels, kwargs.get("tolerance", 0.08))
    return {"levels": levels, "families": families, "frame_locked": [],
            "chance": {"spectrum": fast["chance"]["spectrum"],
                       "autocorrelation": slow["chance"]["autocorrelation"]},
            "onset_strength": onsets, "loudness": loudness, "fs": fs}


def motion_tempogram(signal, fs: float, window: float = 12.0, hop: float = 1.0,
                     min_rate: float = 20.0, max_rate: float = 480.0,
                     per_octave: int = 24) -> dict:
    """The windowed spectrum of a motion signal on a logarithmic rate axis.

    The spectra `motion_levels` and `motiontempo()` read, one column per window, each
    bin given as its prominence: its magnitude over the median within an octave to each
    side, so that a level reads the same at every rate although motion has more energy
    the slower it is. 1 is the level of the surroundings.

    Args:
        signal: One value per frame, such as a quantity of motion, cleaned.
        fs (float): Its sampling rate in Hz.
        window (float): Window length in seconds. Defaults to 12.
        hop (float): Step between windows in seconds. Defaults to 1.
        min_rate (float): Slowest rate shown, per minute. Defaults to 20.
        max_rate (float): Fastest rate shown, per minute. Defaults to 480, capped at two
            fifths of the sampling rate.
        per_octave (int): Rows per octave. Defaults to 24.

    Returns:
        dict: `matrix` `(rates, times)`, `rates` (per minute, rising geometrically) and
        `times` (window centres, s).
    """
    from musicalgestures._fold import window_spectra

    x = np.asarray(signal, dtype=float)
    max_rate = min(float(max_rate), 0.4 * fs * 60.0)
    octaves = np.log2(max_rate / min_rate)
    rates = min_rate * 2.0 ** (np.arange(int(np.ceil(octaves * per_octave)) + 1) / per_octave)
    spectra = window_spectra(x, fs, window=window, hop=hop)
    prominence = _prominence(spectra["magnitude"]) if len(spectra["times"]) else \
        np.zeros((0, len(spectra["freqs"])))
    matrix = np.array([np.interp(rates, spectra["freqs"] * 60.0, row) for row in prominence]).T
    return {"matrix": matrix.reshape(len(rates), len(spectra["times"])), "rates": rates,
            "times": spectra["times"]}


def _draw_tempogram(ax, gram, levels, slow_floor, title, vmax, label_levels=True):
    import matplotlib.colors as colors

    rates, times = gram["rates"], gram["times"]
    if gram["matrix"].size:
        edges = np.sqrt(rates[1:] * rates[:-1])
        edges = np.concatenate([[rates[0] ** 2 / edges[0]], edges, [rates[-1] ** 2 / edges[-1]]])
        step = np.diff(times).mean() if len(times) > 1 else 1.0
        tedges = np.concatenate([times - step / 2, [times[-1] + step / 2]])
        image = ax.pcolormesh(tedges, edges, gram["matrix"], cmap="magma", shading="flat",
                              norm=colors.Normalize(vmin=1.0, vmax=vmax))
    else:
        image = None
    ax.set_yscale("log")
    ax.set_ylim(slow_floor, rates[-1])
    ax.axhline(rates[0], color="0.6", lw=0.6)
    ticks = [t for t in (1, 2, 5, 10, 20, 40, 60, 120, 240, 480, 960) if slow_floor <= t <= rates[-1]]
    ax.set_yticks(ticks)
    ax.set_yticklabels([str(t) for t in ticks])
    ax.set_ylabel("rate (per minute)", fontsize=9)
    ax.set_title(title, fontsize=10)
    for level in levels or ():
        colour = "#7f7f7f" if level["frame_locked"] and not level.get("supported") else (
            "#2ca02c" if level["significant"] else "#9edae5")
        ax.axhline(level["rate"], color=colour, ls="--", lw=1.1)
        if label_levels:
            note = f"{level['rate']:.1f}/min ({level['period']:.2f} s), present {level['presence']:.0%}"
            if level["ratio"] != "1":
                note += f", {level['ratio']}× family {level['family']}"
            if level["frame_locked"]:
                note += ", on the frame lattice"
            if not level["significant"]:
                note += ", below chance, in the sound"
            ax.text(0.005, level["rate"], note, transform=ax.get_yaxis_transform(), fontsize=7,
                    color="white", va="bottom", ha="left",
                    bbox=dict(facecolor="black", alpha=0.45, lw=0, pad=1))
    return image


def motion_tempogram_view(signal, fs: float, levels: dict | None = None, sound=None,
                          window: float = 12.0, hop: float = 1.0, min_rate: float = 20.0,
                          max_rate: float = 480.0, title: str | None = None, dpi: int = 150):
    """Draw the motion tempogram with its levels, and the sound's beneath it.

    Time runs along the horizontal axis and rate up the vertical one, on a logarithmic
    scale from below the slowest level to the fastest rate looked for. The coloured
    part is the windowed spectrum (from `min_rate` up); below it the window holds too
    few cycles, and slow levels are drawn as lines across the whole recording, since a
    repetition seen a few times has no course in time to show. Levels are dashed: green
    above chance, pale when below chance but present in the sound, grey on a frame lattice.

    Args:
        signal: The motion signal, cleaned.
        fs (float): Its sampling rate in Hz.
        levels (dict, optional): A `motion_levels` result to mark. Defaults to None,
            which computes it with `clean=False`.
        sound (tuple, optional): `(envelope, fs, levels)` of the recording's sound, as
            `sound_levels` returns the parts, for a second panel on the same axes.
        window (float): As `motion_tempogram`.
        hop (float): As `motion_tempogram`.
        min_rate (float): As `motion_tempogram`.
        max_rate (float): As `motion_tempogram`.
        title (str, optional): Figure title.
        dpi (int): Figure DPI. Defaults to 150.

    Returns:
        matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    if levels is None:
        levels = motion_levels(signal, fs, window=window, min_rate=min_rate,
                               max_rate=max_rate, clean=False)
    gram = motion_tempogram(signal, fs, window=window, hop=hop, min_rate=min_rate,
                            max_rate=max_rate)
    panels = [("motion", gram, levels["levels"])]
    if sound is not None:
        envelope, rate, heard = sound
        panels.append(("sound (onset strength)", motion_tempogram(
            envelope, rate, window=window, hop=hop, min_rate=min_rate, max_rate=max_rate),
            heard["levels"] if isinstance(heard, dict) else heard))
    slowest = min([level["rate"] for _, _, lv in panels for level in lv] + [min_rate])
    floor = max(0.5, slowest / 1.5)
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 4.2 * len(panels)), dpi=dpi,
                             sharex=True, squeeze=False)
    #: One colour scale for both panels, so that the motion and the sound can be compared.
    vmax = max([3.0] + [float(np.nanpercentile(g["matrix"], 99.5)) for _, g, _ in panels
                        if g["matrix"].size])
    image = None
    for ax, (name, g, lv) in zip(axes[:, 0], panels):
        image = _draw_tempogram(ax, g, lv, floor, f"Tempogram of the {name}", vmax) or image
    duration = len(signal) / fs
    axes[-1, 0].set_xlim(0, duration)
    axes[-1, 0].set_xlabel("time (s)", fontsize=9)
    if image is not None:
        fig.colorbar(image, ax=axes[:, 0].tolist(), pad=0.01,
                     label="prominence (1 = the level an octave around)")
    if title:
        fig.suptitle(title, fontsize=12)
    return fig


def mg_motion_levels(self: "musicalgestures.MgVideo", sound: bool = True, **kwargs) -> dict:
    """The levels of this recording's motion: every periodicity, from slow to fast.

    Reads the cleaned quantity of motion (`quantity_of_motion`), flags against the frame
    lattices removed from it, and, with `sound=True` and an audio track, holds the levels
    against those of the recording's own sound (`sound_levels`).

    Args:
        sound (bool): Compare with the sound. Defaults to True.
        **kwargs: For `motion_levels`.

    Returns:
        dict: As `motion_levels`, with `sound` (the `sound_levels` result, or None),
        `qom` and `fps`.
    """
    from musicalgestures._motiontempo import quantity_of_motion
    from musicalgestures._utils import has_audio

    qom, fps, removed = quantity_of_motion(self.filename, clean=True, report=True)
    heard = None
    if sound and has_audio(self.filename):
        y, sr = self._load()
        passed = {k: v for k, v in kwargs.items() if k in ("window", "hop", "min_rate",
                                                          "max_rate", "tolerance", "alpha")}
        heard = sound_levels(y, sr, **passed)
    result = motion_levels(qom, fps, clean=False, frame_locked=removed, reference=heard,
                           **kwargs)
    result.update(sound=heard, qom=qom, fps=fps)
    return result


def mg_motion_tempogram(self: "musicalgestures.MgVideo", sound: bool = True, hop: float = 1.0,
                        dpi: int = 150, target_name: str | None = None, overwrite: bool = True,
                        **kwargs) -> "MgFigure":
    """The motion tempogram of this recording, with its levels and its sound's.

    Answers the temporal question of rate: which periodicities the motion has, and when.
    The quantity of motion is cleaned of the encoder's frame lattice; its windowed
    spectrum is drawn over time on a logarithmic rate axis, with the levels of
    `motion_levels()` marked, and with `sound=True` the sound's tempogram beneath it,
    measured the same way from its onset strength.

    Args:
        sound (bool): Add the sound's panel and test the levels against it. Defaults to True.
        hop (float): Seconds between the picture's columns. Defaults to 1.
        dpi (int): Figure DPI. Defaults to 150.
        target_name (str, optional): Output name. Defaults to "_motion_tempogram.png".
        overwrite (bool): Overwrite or auto-increment. Defaults to True.
        **kwargs: For `motion_levels` (`window`, `min_rate`, `max_rate`, ...).

    Returns:
        MgFigure: the figure; `data` holds the `motion_levels()` result and `tempogram`
        (the `motion_tempogram` dict of the motion).
    """
    import os

    import matplotlib.pyplot as plt

    from musicalgestures._utils import MgFigure, resolve_filename

    result = mg_motion_levels(self, sound=sound, **kwargs)
    shape = {k: v for k, v in kwargs.items() if k in ("window", "min_rate", "max_rate")}
    heard = result["sound"]
    panel = None if heard is None else (heard["onset_strength"], heard["fs"], heard)
    target_name = resolve_filename(self.of, "_motion_tempogram.png", target_name, overwrite)
    figure = motion_tempogram_view(result["qom"], result["fps"], levels=result, sound=panel,
                                   hop=hop, title=os.path.basename(self.filename), dpi=dpi,
                                   **shape)
    figure.savefig(target_name)
    plt.close(figure)
    result["tempogram"] = motion_tempogram(result["qom"], result["fps"], hop=hop, **shape)
    self.motion_tempogram_figure = MgFigure(figure=figure, figure_type="video.motion_tempogram",
                                            data=result, layers=None, image=target_name)
    return self.motion_tempogram_figure
