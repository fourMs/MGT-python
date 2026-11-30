"""The folded view: a motion signal cut at its period and stacked, one period per row.

**This picture answers the TEMPORAL question**, and of the temporal pictures it is the
one about repetition. A quantity-of-motion curve over ten minutes shows that something
repeats and not how alike the repetitions are. Cut at the period and stacked, with one
period per row and time running down the page, whatever repeats lines up vertically:
a steady pulse is a straight vertical band, a tempo that drifts against the folding period
is a slant, a change of pattern is a break in the band.

The period is given in seconds or estimated. The estimate is the dominant frequency of
the signal (`_analysis.dominant_frequency`, the estimator `motiontempo()` reports), and
it is accepted only when it is a peak: an FFT always has a largest bin, also for noise
and also at the edge of the band when the real period lies outside it. A largest bin
that is not a peak is not a period, and then `estimate_period` raises and asks for one.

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

__all__ = ["estimate_period", "fold_signal", "folded_view", "mg_folded"]


def estimate_period(signal, fs: float, min_period: float = 0.25, max_period: float = 10.0,
                    min_prominence: float = 6.0) -> float:
    """The period of a signal in seconds, or an error when it has none to speak of.

    The frequency comes from `dominant_frequency`, searched between `1 / max_period` and
    `1 / min_period`. This function adds what a largest FFT bin does not say by itself:
    whether it is a peak. It also places the peak between bins by a parabola through the
    bin and its two neighbours, since a period that is off by a fraction of a bin makes a
    steady pulse fold as a slant.

    Args:
        signal: One-dimensional signal, such as a quantity of motion.
        fs (float): Its sampling rate in Hz.
        min_period, max_period (float): The periods searched, in seconds. The defaults,
            0.25 to 10 s, span human repetition from a fast tremolo to a slow sway or a
            breath.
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
    fmin, fmax = 1.0 / max_period, 1.0 / min_period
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
        **estimate: `min_period`, `max_period`, `min_prominence` for `estimate_period`.

    Returns:
        dict: `matrix` `(periods, bins)`, row k holding the signal from `k * period` to
        `(k + 1) * period`; `period` in seconds; `phase` `(bins,)`, the time of each
        column within the period; `starts` `(periods,)`, the time each row begins.
        Only whole periods are kept.

    Raises:
        ValueError: when no period can be estimated, or when the period does not fit at
            least twice into the signal, since one row shows no repetition.
    """
    x = np.asarray(signal, dtype=float)
    if period is None:
        period = estimate_period(x, fs, **estimate)
    period = float(period)
    duration = len(x) / float(fs)
    n = int(np.floor(duration / period + 1e-9))
    if period <= 0 or n < 2:
        raise ValueError(f"a period of {period:.3g} s does not fit twice into a signal of "
                         f"{duration:.3g} s, so there is nothing to stack")
    bins = int(bins) if bins else max(8, int(round(period * fs)))
    phase = (np.arange(bins) + 0.5) / bins * period
    starts = np.arange(n) * period
    sample_times = np.arange(len(x)) / float(fs)
    matrix = np.interp((starts[:, None] + phase[None, :]).ravel(), sample_times, x).reshape(n, bins)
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
        signal, fs, period, bins, **estimate: As for `fold_signal`.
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
    image = ax.imshow(matrix, aspect="auto", interpolation="nearest", cmap=cmap,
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
              fs: float | None = None, bins: int | None = None, despike: bool = True,
              cmap: str = "magma", dpi: int = 150, target_name: str | None = None, overwrite: bool = True,
              **estimate) -> "MgFigure":
    """The folded view of this recording's quantity of motion.

    Answers the temporal question: what repeats, and how steadily. The signal is the
    quantity of motion `motiontempo()` uses, the mean absolute difference between
    consecutive frames, unless you pass your own.

    Args:
        period (float, optional): The folding period in seconds. Defaults to None, which
            estimates it; an error says so when there is no clear period.
        signal (optional): A signal to fold in place of the quantity of motion, with its
            sampling rate `fs`.
        fs (float, optional): Sampling rate of `signal` in Hz.
        despike (bool): Pass the video's quantity of motion through a three-frame median
            first. Defaults to True. A compressed video has a keyframe at a fixed
            interval, often every 12 frames, and the frame difference jumps there for
            one frame. That jump is periodic, so without this step the period found is
            the encoder's. A body does not move for a single frame, so the median takes
            the jump out and leaves the motion. It is not applied to your own `signal`.
        bins, cmap, dpi, **estimate: As for `folded_view`.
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
        signal, fs = quantity_of_motion(self.filename)
        if despike:
            from scipy.signal import medfilt
            signal = medfilt(signal, 3)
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
