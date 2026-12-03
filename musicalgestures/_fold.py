"""The folded view: a motion signal cut at its period and stacked, one period per row.

**This picture answers the TEMPORAL question**, and of the temporal pictures it is the
one about repetition. A quantity-of-motion curve over ten minutes shows that something
repeats and not how alike the repetitions are. Cut at the period and stacked, with one
period per row and time running down the page, whatever repeats lines up vertically:
a steady pulse is a straight vertical band, a tempo that drifts against the folding period
is a slant, a change of pattern is a break in the band.

The period is given in seconds or estimated. For a pulse the estimate is the dominant
frequency of the signal (`_analysis.dominant_frequency`), and it is accepted only when it
is a peak: an FFT always has a largest bin, also for noise and also at the edge of the
band when the real period lies outside it. A largest bin that is not a peak is not a
period, and then `estimate_period` raises and asks for one. For a slow repetition, a
passage that comes round again after tens of seconds, the estimate is a peak of the
autocorrelation, tested against chance (`search='slow'`).

Folding needs one period for the whole signal. A tempo that moves by phrase, as played
music does, is followed window by window with `tempo_over_time`, which is what
`motiontempo()` reports.

`_pulse` segments cycles from stroke onsets, which is the tool when the cycle lengths
themselves change, as in an accelerando; folding assumes one period for the whole signal
and shows the departures from it.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:                              # pragma: no cover - typing only
    import musicalgestures
    from musicalgestures._utils import MgFigure

__all__ = ["estimate_period", "tempo_over_time", "window_spectra", "slow_candidates",
           "fold_signal", "folded_view", "mg_folded"]

#: The two ranges a period is looked for in. `'tempo'` is pulse: a spectral peak, which
#: needs many cycles and gets them. `'slow'` is the repetition of a passage, tens of
#: seconds long and seen only a few times, for which a spectrum has too few cycles to
#: form a peak; it is read from the autocorrelation of the smoothed signal.
SEARCH = {"tempo": (0.25, 10.0), "slow": (8.0, None)}


def slow_candidates(x: np.ndarray, fs: float, min_period: float, max_period: float | None,
                    alpha: float | None = 0.05, surrogates: int = 200,
                    cutoff: float | None = None) -> dict:
    """Every peak of the smoothed signal's autocorrelation, and the level chance reaches.

    The slow estimator, shared by `estimate_period(search='slow')` and `motion_levels`.

    The signal is low-passed at `cutoff` Hz, by default four cycles per `min_period`.

    Returns:
        dict: `periods` (s) and `correlations` of the autocorrelation's peaks between
        `min_period` and `max_period` (two fifths of the signal when None), strongest
        first; `chance`, the correlation that 1 - `alpha` of surrogate signals stay
        below at their own strongest peak (0 when `alpha` is None); and `longest`.

    Raises:
        ValueError: when the signal is too short to show `min_period` two and a half times.
    """
    from scipy.signal import butter, detrend, filtfilt

    duration = len(x) / fs
    longest = duration / 2.5 if max_period is None else float(max_period)
    if longest <= min_period or len(x) < 16:
        raise ValueError(
            f"no period could be estimated: a signal of {duration:.0f} s is too short to "
            f"show a period of {min_period:g} s or more two and a half times. Give "
            f"`period` in seconds.")
    #: Smoothed to a quarter of the shortest period looked for: what repeats over tens
    #: of seconds is the course of a passage, not its single gestures.
    cutoff = min(4.0 / min_period if cutoff is None else float(cutoff), 0.45 * fs)
    b, a = butter(2, cutoff / (fs / 2))
    smooth = detrend(filtfilt(b, a, x))
    n = len(smooth)
    first, last = int(round(min_period * fs)), min(int(round(longest * fs)), n - 2)
    lags = np.arange(max(first - 1, 1), last + 2)

    def peaks(series):
        full = np.correlate(series, series, mode="full")[n - 1:]
        #: Divided by the number of overlapping samples, so a long lag is not pulled to zero.
        correlation = full[lags] / (n - lags) / max(full[0] / n, 1e-300)
        inner = np.flatnonzero((correlation[1:-1] > correlation[:-2])
                               & (correlation[1:-1] >= correlation[2:])) + 1
        return inner[np.argsort(correlation[inner])[::-1]], correlation

    found, correlation = peaks(smooth)
    #: How high a peak does a signal of this length and this smoothness reach without
    #: repeating? A slow wander of a minute correlates with itself at some lag by 0.3 or
    #: more as a matter of course. Surrogates with the same broad spectrum and random
    #: phases have the signal's smoothness and none of its order, and give the level to beat.
    #: The spectrum is itself smoothed first, over the width of the search: the
    #: repetition being tested for is a set of narrow lines in it, and surrogates that
    #: kept those lines would repeat exactly as the signal does.
    rng = np.random.default_rng(0)
    power = np.abs(np.fft.rfft(smooth)) ** 2
    width = max(3, int(round(2.0 / min_period * n / fs)) | 1)
    spectrum = np.sqrt(np.convolve(power, np.ones(width) / width, mode="same"))
    chance = []
    for _ in range(int(surrogates) if alpha is not None else 0):
        #: Random amplitudes as well as phases: one stretch of a random process has a
        #: ragged spectrum, and that raggedness is what makes it correlate with itself.
        draw = rng.normal(size=len(spectrum)) + 1j * rng.normal(size=len(spectrum))
        j, c = peaks(np.fft.irfft(spectrum * draw, n))
        chance.append(c[j[0]] if len(j) else 0.0)
    level = float(np.quantile(chance, 1 - alpha)) if chance and alpha is not None else 0.0
    periods = []
    for k in found:
        a_, b_, c_ = correlation[k - 1], correlation[k], correlation[k + 1]
        shift = 0.5 * (a_ - c_) / (a_ - 2 * b_ + c_) if (a_ - 2 * b_ + c_) != 0 else 0.0
        periods.append(float((lags[k] + shift) / fs))
    return {"periods": np.array(periods), "correlations": correlation[found].astype(float),
            "chance": level, "longest": longest}


def _slow_period(x: np.ndarray, fs: float, min_period: float, max_period: float | None,
                 min_correlation: float, alpha: float | None = 0.05,
                 surrogates: int = 200) -> float:
    """A slow period from the autocorrelation of the smoothed signal. See `estimate_period`."""
    found = slow_candidates(x, fs, min_period, max_period, alpha, surrogates)
    if len(found["periods"]) == 0:
        raise ValueError(
            f"no period could be estimated: the autocorrelation has no peak between "
            f"{min_period:g} and {found['longest']:.0f} s. Give `period` in seconds.")
    period, correlation, level = found["periods"][0], found["correlations"][0], found["chance"]
    if correlation < max(min_correlation, level):
        raise ValueError(
            f"no period could be estimated: the strongest repetition, at "
            f"{period:.1f} s, correlates at {correlation:.2f}, and a signal this "
            f"long and this smooth reaches {level:.2f} by chance (min_correlation="
            f"{min_correlation}). Give `period` in seconds.")
    return float(period)


def window_spectra(signal, fs: float, window: float = 12.0, hop: float = 4.0) -> dict:
    """The magnitude spectrum of a signal in overlapping windows.

    The fast estimator, shared by `tempo_over_time`, `motion_levels` and
    `motion_tempogram`. Each window is detrended, Hann-tapered and zero-padded to eight
    times its length, so that a peak can be placed between the bins of the window.

    Returns:
        dict: `magnitude` `(windows, frequencies)`, `freqs` (Hz), `times` (window
        centres, s) and `starts` (samples). Empty when the signal is shorter than a window.
    """
    from scipy.signal import detrend

    x = np.asarray(signal, dtype=float)
    n, step = int(round(window * fs)), max(1, int(round(hop * fs)))
    starts = np.arange(0, len(x) - n + 1, step)
    padded = 8 * n
    freqs = np.fft.rfftfreq(padded, d=1.0 / fs)
    taper = np.hanning(n)
    magnitude = np.array([np.abs(np.fft.rfft(detrend(x[a:a + n]) * taper, padded))
                          for a in starts]).reshape(len(starts), len(freqs))
    return {"magnitude": magnitude, "freqs": freqs, "times": (starts + n / 2) / fs,
            "starts": starts}


def tempo_over_time(signal, fs: float, window: float = 12.0, hop: float = 4.0,
                    min_bpm: float = 40.0, max_bpm: float = 240.0, tolerance: float = 0.08,
                    min_share: float = 1 / 2) -> dict:
    """The tempo of a motion signal window by window, and whether the windows agree.

    Played and danced tempo fluctuates, by phrase and by intent. Over a whole recording
    the spectral peak of such a tempo is smeared across the range it moved through and
    may not stand out at all; in a window of a few bars it is plain. The signal is
    therefore cut into overlapping windows (`window_spectra`), each window gives the
    frequency of its largest spectral component in the tempo range, and **a tempo is
    reported when `min_share` of all windows, by default half, agree** with their median
    to within `tolerance`. A window at half or at double the median counts as agreeing,
    since it is the same pulse counted at another level. A window whose largest component
    sits on the edge of the range gives no value. Motion without a pulse gives windows
    that are scattered over the range, and no tempo.

    The result is one level among the several that music runs at together: the one
    that is strongest in most windows within the tempo range. `motion_levels` lists all
    of them, from the repetition of a passage to the subdivisions of the hands.

    Args:
        signal: One-dimensional motion signal, such as a quantity of motion.
        fs (float): Its sampling rate in Hz.
        window (float): Window length in seconds. Defaults to 12: eight beats at the
            slowest tempo looked for, which is enough for a spectral peak, and at most a
            few bars, over which a tempo is close to constant.
        hop (float): Seconds between window starts. Defaults to 4.
        min_bpm (float): Slowest tempo looked for. Defaults to 40 per minute.
        max_bpm (float): Fastest tempo looked for. Defaults to 240 per minute. From 40 to
            240 is the range of musical pulse and of walking, swaying, bowing and beating.
        tolerance (float): How far a window may be from the median and agree, as a
            share of the median. Defaults to 0.08, a little more than tempo moves within
            a phrase.
        min_share (float): Share of all windows that must agree. Defaults to one half.
            A tempo that fluctuates by phrase often has a third of its windows off the
            median, and a recording without a pulse stays below a half: the dancer of
            the bundled examples has 31% of its windows agreeing. The cost is with short
            recordings: windows of smooth unpulsed motion reach one half in about one
            recording of a minute in ten, one of two minutes in forty, and none of 400
            recordings of five minutes; at two thirds it is about one in a hundred for a
            minute. Raise it for short recordings when a false tempo costs more than a
            missed one.

    Returns:
        dict: `tempo_bpm` (the median of the agreeing windows, **NaN when too few
        agree**), `quartiles` (the 25th and 75th percentile of the agreeing windows),
        `share` (of all windows that agree), `curve` (per window, in the octave of the
        median, NaN where a window gave no value), `times` (window centres in seconds)
        and `reason` (why there is no tempo, or None).

    A recording shorter than three windows is given one estimate over its whole length
    with `estimate_period`, which asks for a clear spectral peak.
    """
    x = np.asarray(signal, dtype=float)
    n, step = int(round(window * fs)), max(1, int(round(hop * fs)))
    starts = np.arange(0, len(x) - n + 1, step)
    nan = float("nan")
    if len(starts) < 3:
        try:
            bpm = 60.0 / estimate_period(x, fs, min_period=60.0 / max_bpm,
                                         max_period=60.0 / min_bpm)
            reason = None
        except ValueError as error:
            bpm, reason = nan, str(error)
        return {"tempo_bpm": bpm, "quartiles": (bpm, bpm), "share": float(np.isfinite(bpm)),
                "curve": np.array([bpm]), "times": np.array([len(x) / fs / 2]), "reason": reason}

    spectra = window_spectra(x, fs, window=window, hop=hop)
    freqs, times = spectra["freqs"], spectra["times"]
    band = np.flatnonzero((freqs >= min_bpm / 60.0) & (freqs <= max_bpm / 60.0))
    votes = np.full(len(starts), nan)
    for i, magnitude in enumerate(spectra["magnitude"]):
        k = band[np.argmax(magnitude[band])]
        if k not in (band[0], band[-1]) and magnitude[k] > 0:
            votes[i] = freqs[k] * 60.0
    result = {"tempo_bpm": nan, "quartiles": (nan, nan), "share": 0.0, "curve": votes,
              "times": times, "reason": None}
    if not np.isfinite(votes).any():
        result["reason"] = ("no window has a component inside the tempo range of "
                            f"{min_bpm:g} to {max_bpm:g} per minute")
        return result
    median = float(np.nanmedian(votes))
    curve = votes
    for _ in range(2):                              # fold half and double onto the median
        curve = votes * 2.0 ** -np.round(np.log2(votes / median))
        median = float(np.nanmedian(curve))
    agree = np.abs(np.log2(curve / median)) <= np.log2(1 + tolerance)
    share = float(np.nansum(agree) / len(votes))
    result.update(curve=curve, share=share)
    if share < min_share or not np.any(agree):
        result["reason"] = (f"only {share * 100:.0f}% of the {len(votes)} windows agree on a "
                            f"tempo (around {median:.0f} per minute); {min_share * 100:.0f}% "
                            f"are needed")
        return result
    agreeing = curve[agree]
    result.update(tempo_bpm=float(np.median(agreeing)),
                  quartiles=(float(np.percentile(agreeing, 25)), float(np.percentile(agreeing, 75))))
    return result


def estimate_period(signal, fs: float, min_period: float | None = None,
                    max_period: float | None = None, min_prominence: float = 6.0,
                    search: str = "tempo", min_correlation: float = 0.25,
                    alpha: float | None = 0.05) -> float:
    """The period of a signal in seconds, or an error when it has none to speak of.

    Two kinds of period are looked for, chosen with `search`. `'tempo'` (default) looks
    between 0.25 and 10 s for a spectral peak, as described below. `'slow'` looks from
    8 s up to two fifths of the signal's length for the repetition of a whole passage: the
    signal is smoothed, and the period is the lag of the highest peak of its
    autocorrelation, accepted when the correlation there is at least `min_correlation`
    and higher than 95% of surrogate signals reach, which have the same smoothness and
    random phases: a slow wander correlates with itself at some lag as a matter of course.
    A spectrum cannot do this, since a passage that comes three times gives it three
    cycles. Three cycles are also little evidence: read a slow period as a suggestion to
    look at the folded view, not as a measurement.

    The frequency comes from `dominant_frequency`, searched between `1 / max_period` and
    `1 / min_period`. This function adds what a largest FFT bin does not say by itself:
    whether it is a peak. It also places the peak between bins by a parabola through the
    bin and its two neighbours, since a period that is off by a fraction of a bin makes a
    steady pulse fold as a slant.

    Args:
        signal: One-dimensional signal, such as a quantity of motion.
        fs (float): Its sampling rate in Hz.
        min_period (float, optional): Shortest period searched, in seconds.
        max_period (float, optional): Longest period searched, in seconds. Both default
            to the range of `search`: 0.25 to 10 s for `'tempo'`, from a fast tremolo to
            a slow sway or a breath; 8 s to two fifths of the signal for `'slow'`.
        search (str): `'tempo'` or `'slow'`.
        min_correlation (float): For `'slow'`, the least autocorrelation at the period.
            Defaults to 0.25.
        alpha (float, optional): For `'slow'`, the share of surrogate signals allowed to
            reach the correlation found. Defaults to 0.05. None skips the test and
            returns the strongest lag above `min_correlation` as a candidate: use it
            when you know from elsewhere that something repeats, for example from the
            sound, and say that you did.
        min_prominence (float): The peak must be at least this many times the median of
            the spectrum within an octave to each side of it. Defaults to 6; the largest
            bin of white noise reaches about 3.

    Returns:
        float: The period in seconds.

    Raises:
        ValueError: "no period could be estimated" when the signal is shorter than two
            of the longest periods searched for, when the largest bin sits on the edge of
            the band (the period, if there is one, lies outside it), or when it does not
            stand out from the rest of the band. Give `period` yourself in those cases.
    """
    from musicalgestures._analysis import dominant_frequency

    x = np.asarray(signal, dtype=float)
    x = x[np.isfinite(x)]
    if search not in SEARCH:
        raise ValueError(f"search must be 'tempo' or 'slow', not {search!r}")
    low, high = SEARCH[search]
    min_period = low if min_period is None else float(min_period)
    if search == "slow":
        return _slow_period(x, float(fs), min_period, max_period, min_correlation, alpha)
    longest = float(high if max_period is None else max_period)   # type: ignore[arg-type]
    max_period = longest
    fmin, fmax = 1.0 / longest, 1.0 / min_period
    reason = None
    if len(x) < 8 or len(x) / fs < 2 * min_period:
        reason = "the signal is too short"
    else:
        frequency = dominant_frequency(x, fs, fmin=fmin, fmax=fmax)
        freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
        magnitude = np.abs(np.fft.rfft(x - x.mean()))
        band = np.flatnonzero((freqs >= fmin) & (freqs <= fmax))
        if frequency <= 0 or len(band) < 5:
            reason = "the band holds too few frequencies for a signal of this length"
        else:
            k = int(np.argmin(np.abs(freqs - frequency)))
            #: The level the peak must rise above is that of its own neighbourhood, an
            #: octave to each side. Motion signals have more energy the slower the
            #: component, so against the whole band every slow bin looks like a peak.
            near = band[(freqs[band] >= frequency / 2) & (freqs[band] <= frequency * 2)
                        & (np.abs(band - k) > 2)]
            floor = float(np.median(magnitude[near])) if len(near) >= 4 else np.inf
            if k in (band[0], band[-1]):
                reason = (f"the strongest component sits on the edge of the band "
                          f"({1 / frequency:.2f} s), so the period lies outside "
                          f"{min_period} to {max_period} s if there is one")
            elif magnitude[k] < min_prominence * max(floor, 1e-12):
                reason = (f"the strongest component ({1 / frequency:.2f} s) is only "
                          f"{magnitude[k] / max(floor, 1e-12):.1f} times the level around "
                          f"it, below min_prominence={min_prominence}")
            else:
                a, b, c = magnitude[k - 1], magnitude[k], magnitude[k + 1]
                shift = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
                return float(1.0 / (frequency + shift * (freqs[1] - freqs[0])))
    raise ValueError(f"no period could be estimated: {reason}. Give `period` in seconds.")


def fold_signal(signal, fs: float, period: float | None = None, bins: int | None = None,
                **estimate) -> dict:
    """Cut a signal at a period and stack the pieces, one period per row.

    Args:
        signal: One-dimensional signal: a quantity of motion or any envelope.
        fs (float): Its sampling rate in Hz.
        period (float, optional): The folding period in seconds. Defaults to None, which
            estimates it with `estimate_period`.
        bins (int, optional): Columns per period. Defaults to the number of samples in
            one period, so nothing is invented and nothing lost.
        **estimate: `search`, `min_period`, `max_period`, `min_prominence` and
            `min_correlation` and `alpha` for `estimate_period`. `search='slow'` looks for the
            repetition of a passage, tens of seconds long.

    Returns:
        dict: `matrix` `(periods, bins)`, row k holding the signal from `k * period` to
        `(k + 1) * period`; `period` in seconds; `phase` `(bins,)`, the time of each
        column within the period; `starts` `(periods,)`, the time each row begins.
        A last row that is at least half filled is kept, with NaN where the signal has
        ended; a shorter remainder is dropped.

    Raises:
        ValueError: when no period can be estimated, or when the period does not fit at
            least twice into the signal, since one row shows no repetition.
    """
    x = np.asarray(signal, dtype=float)
    if period is None:
        period = estimate_period(x, fs, **estimate)
    period = float(period)
    duration = len(x) / float(fs)
    n = int(np.floor(duration / period + 0.5 + 1e-9)) if period > 0 else 0
    if period <= 0 or n < 2:
        raise ValueError(f"a period of {period:.3g} s does not fit twice into a signal of "
                         f"{duration:.3g} s, so there is nothing to stack")
    bins = int(bins) if bins else max(8, int(round(period * fs)))
    phase = (np.arange(bins) + 0.5) / bins * period
    starts = np.arange(n) * period
    sample_times = np.arange(len(x)) / float(fs)
    at = (starts[:, None] + phase[None, :]).ravel()
    matrix = np.interp(at, sample_times, x)
    matrix[at >= duration] = np.nan                  # past the end: missing, not the last value
    matrix = matrix.reshape(n, bins)
    return {"matrix": matrix, "period": period, "phase": phase, "starts": starts}


def folded_view(signal, fs: float, period: float | None = None, bins: int | None = None,
                cmap: str = "magma", label: str = "quantity of motion", title: str | None = None,
                dpi: int = 150, **estimate):
    """Draw the folded view of a signal. Answers the temporal question: what repeats.

    One period is one row, the first at the top, with time within the period along the
    horizontal axis and the time each period starts along the vertical axis. What
    repeats at the folding period forms a vertical band. A band that slants to the right
    is a pulse slower than the folding period, one that slants to the left is faster.

    Args:
        signal: As for `fold_signal`.
        fs (float): As for `fold_signal`.
        period (float, optional): As for `fold_signal`.
        bins (int, optional): As for `fold_signal`.
        **estimate: As for `fold_signal`.
        cmap (str): Matplotlib colour map. Defaults to `'magma'`.
        label (str): What the colour is, for the colour bar.
        title (str, optional): Placed before the period in the title.
        dpi (int): Figure DPI. Defaults to 150.

    Returns:
        matplotlib.figure.Figure

    Raises:
        ValueError: as `fold_signal`.
    """
    import matplotlib.pyplot as plt

    folded = fold_signal(signal, fs, period=period, bins=bins, **estimate)
    matrix, period = folded["matrix"], folded["period"]
    total = len(matrix) * period
    minutes = total >= 600
    divide = 60.0 if minutes else 1.0
    fig, ax = plt.subplots(figsize=(6, 7), dpi=dpi)
    image = ax.imshow(np.ma.masked_invalid(matrix), aspect="auto", interpolation="nearest", cmap=cmap,
                      extent=(0, period, total / divide, 0))
    ax.set_xlabel("time within the period (s)", fontsize=9)
    ax.set_ylabel("start of the period (min)" if minutes else "start of the period (s)", fontsize=9)
    head = f"{title}, " if title else ""
    ax.set_title(f"{head}folded at {period:.3g} s ({60 / period:.1f} per minute), "
                 f"{len(matrix)} periods", fontsize=10)
    fig.colorbar(image, ax=ax, pad=0.02, label=label)
    fig.tight_layout()
    return fig


def mg_folded(self: "musicalgestures.MgVideo", period: float | None = None, signal=None,
              fs: float | None = None, bins: int | None = None, clean: bool = True,
              cmap: str = "magma", dpi: int = 150, target_name: str | None = None, overwrite: bool = True,
              **estimate) -> "MgFigure":
    """The folded view of this recording's quantity of motion.

    Answers the temporal question: what repeats, and how steadily. The signal is the
    quantity of motion `motiontempo()` uses, the mean absolute difference between
    consecutive frames, unless you pass your own.

    Args:
        period (float, optional): The folding period in seconds. Defaults to None, which
            estimates it; an error says so when there is no clear period. Pass
            `search='slow'` to look for a passage that comes round again after tens of
            seconds, in place of a pulse.
        signal (optional): A signal to fold in place of the quantity of motion, with its
            sampling rate `fs`.
        fs (float, optional): Sampling rate of `signal` in Hz.
        clean (bool): Remove the encoder's frame-locked rhythm from the video's quantity
            of motion first, as `motiontempo()` does (`remove_frame_locked`). Defaults to
            True. A compressed video has a keyframe at a fixed interval, often every 12
            frames, and the frame difference jumps there; that jump is periodic, so
            without this step the period found is the encoder's. It is not applied to
            your own `signal`.
        bins (int, optional): As for `folded_view`.
        cmap (str): As for `folded_view`.
        dpi (int): As for `folded_view`.
        **estimate: As for `folded_view`.
        target_name (str, optional): Output name. Defaults to "_folded.png".
        overwrite (bool, optional): Overwrite or auto-increment. Defaults to True.

    Returns:
        MgFigure: the figure; `data` holds what `fold_signal` returns, with `signal`
        and `fs`.
    """
    import os

    import matplotlib.pyplot as plt

    from musicalgestures._utils import MgFigure, resolve_filename

    label = "signal"
    if signal is None:
        from musicalgestures._motiontempo import quantity_of_motion
        signal, fs = quantity_of_motion(self.filename, clean=clean)
        label = "quantity of motion"
    elif fs is None:
        raise ValueError("give `fs`, the sampling rate of `signal`")
    folded = fold_signal(signal, fs, period=period, bins=bins, **estimate)
    target_name = resolve_filename(self.of, "_folded.png", target_name, overwrite)
    figure = folded_view(signal, fs, period=folded["period"], bins=bins, cmap=cmap,
                         label=label, title=os.path.basename(self.filename), dpi=dpi)
    figure.savefig(target_name)
    plt.close(figure)
    folded.update(signal=np.asarray(signal), fs=float(fs))
    self.folded_figure = MgFigure(figure=figure, figure_type="video.folded", data=folded,
                                  layers=None, image=target_name)
    return self.folded_figure
