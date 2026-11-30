"""Motion tempo from a video's quantity of motion, and the signal it is read from.

**Frame differences of a compressed video carry the encoder's rhythm.** An encoder places
a keyframe at a fixed interval, often every 12 frames, and the picture changes character
there for one frame, so the frame difference jumps. A frame-rate conversion repeats a frame
at a fixed interval, and the difference to a repeated frame is nearly zero. Both are
periodic to the frame, both sit inside the band where human tempo is looked for, and both
are stronger than most motion: on the bundled `dancer.avi` the largest spectral peak of the
raw signal is at 125 per minute, which is its keyframe every 12 frames at 25 frames a
second, and on `pianist.avi` it is at 300 per minute, a near-repeated frame every sixth.

`remove_frame_locked` takes these out, and `quantity_of_motion` applies it by default, so
every reader of the signal (`motiontempo`, `folded`, `beat_statistics`, `tempo_similarity`,
`phase_synchrony`, `dynamics_coupling`) reads the same cleaned signal. The tempo itself
comes from `_fold.estimate_period`, which `folded` uses too, so the two cannot disagree.
"""
import os
import warnings

import numpy as np
import cv2
import matplotlib.pyplot as plt
from musicalgestures._utils import MgFigure, MgProgressbar, generate_outfilename, resolve_filename


def _local_prominence(magnitude: np.ndarray) -> np.ndarray:
    """Each spectral bin over the median of the bins within an octave to each side."""
    n = len(magnitude)
    centres = np.unique(np.round(np.geomspace(1, max(n - 1, 2), 240)).astype(int))
    floor = np.array([np.median(magnitude[max(1, c // 2):min(n, 2 * c + 1)]) for c in centres])
    out: np.ndarray = magnitude / np.maximum(np.interp(np.arange(n), centres, floor), 1e-300)
    return out


def _frame_lattice(signal: np.ndarray, min_prominence: float, share: float, flatness: float,
                   min_cycles: int):
    """The longest whole-frame period whose harmonics stand as a comb in the spectrum."""
    n = len(signal)
    magnitude = np.abs(np.fft.rfft(signal - signal.mean()))
    if not magnitude.any():
        return None
    strong = _local_prominence(magnitude) >= min_prominence
    strong[1:-1] = strong[1:-1] | strong[:-2] | strong[2:]      # a line may fall between bins
    #: The LONGEST period with a comb is the one to judge. A motion that repeats every
    #: ten frames also has lines at every five, and judged alone those few lines pass
    #: for a comb; judged as part of the ten-frame comb they are seen to fade.
    longest = None
    for g in range(2, n // min_cycles + 1):
        lines = np.round(np.arange(1, g // 2 + 1) * n / g).astype(int)
        lines = lines[(lines > 2) & (lines < len(magnitude) - 1)]
        if len(lines) and strong[lines[0]] and strong[lines].mean() >= share:
            longest = (g, lines)
    if longest is None:
        return None
    g, lines = longest
    #: A single frame has a flat spectrum, so its comb reaches the top of the spectrum at
    #: about full strength. A limb takes several frames to move, and the harmonics of
    #: real motion fade long before that.
    height = np.maximum(magnitude[lines], np.maximum(magnitude[lines - 1], magnitude[lines + 1]))
    if np.median(height[len(height) // 2:]) < flatness * height.max():
        return None
    return g


def remove_frame_locked(signal, min_prominence: float = 6.0, share: float = 0.75,
                        flatness: float = 0.25, rel: float = 0.25, min_cycles: int = 8,
                        rounds: int = 3):
    """Take out of a per-frame motion signal what repeats on an exact frame lattice.

    A keyframe every g frames, or a repeated frame every g frames, changes the frame
    difference for one or two frames in every g. In the spectrum that is a comb: a line at
    the frame rate divided by g and at every multiple of it, about equally strong up to
    the highest frequency. Such a comb is looked for at every whole number of frames. Where
    one is found, the frames of the cycle that depart from the rest (spikes or dips) are
    replaced by interpolation from their neighbours, and what remains of the cycle's
    average shape is subtracted, which removes every line of the comb, the subharmonic
    spacing included.

    Real motion is left alone on three grounds. It does not keep an exact whole number of
    frames over a whole recording. When it does, its harmonics fade, since a body needs
    several frames to move, and a comb that fades is not removed. And a signal without a
    comb is returned unchanged, the same array.

    Args:
        signal: One value per frame, such as a quantity of motion.
        min_prominence (float): A line counts when it is this many times the level within
            an octave to each side. Defaults to 6.
        share (float): Share of the comb's lines that must count, the first among them.
            Defaults to 0.75.
        flatness (float): The upper half of the comb must reach this share of its
            strongest line. Defaults to 0.25.
        rel (float): A frame of the cycle is replaced when its median departs from that
            of the cycle by more than this share. Defaults to 0.25.
        min_cycles (int): The period must fit this often into the signal. Defaults to 8.
        rounds (int): A signal can carry more than one lattice. Defaults to 3.

    Returns:
        tuple: `(cleaned, removed)`. `removed` is a list, empty when nothing was found,
        of dicts with `period` (frames) and `phases` (the frames of the cycle that were
        replaced).

    Limits: an artefact that is periodic but irregular within its cycle, such as a
    pulldown cadence, leaves lines that are not a full comb and stays in the signal. A
    keyframe interval that fits fewer than `min_cycles` times is not looked for.
    """
    original = np.asarray(signal, dtype=float)
    cleaned = original
    removed: list = []
    for _ in range(int(rounds)):
        if len(cleaned) < 2 * min_cycles:
            break
        g = _frame_lattice(cleaned, min_prominence, share, flatness, min_cycles)
        if g is None:
            break
        cleaned = cleaned.copy()
        whole = len(cleaned) // g * g
        profile = np.median(cleaned[:whole].reshape(-1, g), axis=0)
        base = float(np.median(profile))
        phases = np.flatnonzero(np.abs(profile - base) > rel * abs(base))
        if 0 < len(phases) <= max(1, g // 3):
            index = np.concatenate([np.arange(p, len(cleaned), g) for p in phases])
            keep = np.setdiff1d(np.arange(len(cleaned)), index)
            cleaned[index] = np.interp(index, keep, cleaned[keep])
        else:
            phases = np.array([], dtype=int)
        cycle = np.array([cleaned[p::g].mean() for p in range(g)])
        cleaned -= np.tile(cycle - cycle.mean(), len(cleaned) // g + 1)[:len(cleaned)]
        removed.append({"period": int(g), "phases": [int(p) for p in phases]})
    return cleaned, removed


def quantity_of_motion(filename: str, clean: bool = True, report: bool = False):
    """The quantity of motion of a video: the mean absolute frame difference, per frame.

    One value per pair of consecutive frames, as a fraction of the 8-bit range (0 to 1),
    read in one pass with constant memory. This is the one signal that `motiontempo()`,
    `folded()` and the motion side of the audio-motion analyses read.

    Args:
        filename (str): The video.
        clean (bool): Remove what repeats on an exact frame lattice, the encoder's
            keyframes and repeated frames, with `remove_frame_locked`. Defaults to True,
            because that rhythm is not motion and is usually the strongest periodicity
            in the raw signal: with it left in, a tempo estimate returns the encoder's
            interval. Set it to False to get the frame differences as they are.
        report (bool): Also return what was removed. Defaults to False.

    Returns:
        tuple: `(qom, fps)`, or `(qom, fps, removed)` with `report=True`, `removed` as
        from `remove_frame_locked`.

    Raises:
        RuntimeError: when the video has fewer than five frames.
    """
    cap = cv2.VideoCapture(filename)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    qom = []
    prev_gray = None
    pb = MgProgressbar(total=total_frames, prefix='Computing quantity of motion:')
    n = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
            if prev_gray is not None:
                qom.append(float(np.abs(gray - prev_gray).mean()))
            prev_gray = gray
            n += 1
            pb.progress(n)
    finally:
        cap.release()
    pb.progress(total_frames)

    if len(qom) < 4:
        raise RuntimeError(f"Not enough frames in {filename} to estimate motion tempo.")
    # Normalise QoM to [0, 1] by pixel value range (mean abs frame difference / 255)
    signal = np.asarray(qom, dtype=float) / 255.0
    removed: list = []
    if clean:
        signal, removed = remove_frame_locked(signal)
    if report:
        return signal, float(fps), removed
    return signal, float(fps)


def mg_motiontempo(self, fmin=0.2, fmax=8.0, clean=True, min_prominence=6.0, dpi=300, autoshow=True,
                   title=None, target_name=None, overwrite=True) -> "MgFigure":
    """
    Estimates the dominant motion tempo of a video from its quantity of motion.

    A quantity-of-motion (QoM) signal is computed as the mean absolute difference
    between consecutive frames. Its dominant periodicity within ``[fmin, fmax]`` is
    found with an FFT and reported both in Hz and in beats per minute (BPM), giving a
    simple estimate of the overall motion tempo (e.g. step rate of a dancer).

    **Compressed video carries a keyframe rhythm in its frame differences**, and a
    converted frame rate a rhythm of repeated frames. Both are periodic, lie in the tempo
    band and are usually stronger than the motion, so the raw signal's dominant frequency
    is often the encoder's: 125 BPM for a keyframe every 12 frames at 25 frames a second.
    With ``clean=True`` that rhythm is removed first (`remove_frame_locked`), and
    ``data['frame_locked']`` lists what was removed.

    **A tempo is reported only when it is a peak.** The dominant frequency must stand
    ``min_prominence`` times above the level within an octave to each side and must not sit
    on the edge of the band (`estimate_period`, which `folded()` uses too). When it does
    not, ``tempo_bpm`` and ``dominant_frequency`` are NaN, a ``RuntimeWarning`` gives the
    reason, and the figure says so. A largest spectral bin always exists, so without this
    test every video would have a tempo.

    Args:
        fmin (float, optional): Lowest motion frequency to consider (Hz). Defaults to 0.2.
        fmax (float, optional): Highest motion frequency to consider (Hz). Defaults to 8.0.
        clean (bool, optional): Remove the encoder's frame-locked rhythm from the signal
            before estimating. Defaults to True: the artefact is not motion, and leaving
            it in returns a plausible tempo that belongs to the file and not to the
            performer. Set it to False to analyse the frame differences as they are.
        min_prominence (float, optional): How far the dominant frequency must stand above
            its surroundings to count as a tempo. Defaults to 6.0; the largest bin of
            noise reaches about 3. Lower it to accept a weak tempo and say that you did.
        dpi (int, optional): Image quality of the rendered figure in DPI. Defaults to 300.
        autoshow (bool, optional): Whether to show the resulting figure automatically. Defaults to True.
        title (str, optional): Optionally add a title to the figure. Use 'filename' for the file name. Defaults to None.
        target_name (str, optional): The name of the output image. Defaults to None
            (which uses the input filename with the suffix "_motiontempo.png").
        overwrite (bool, optional): Whether to allow overwriting existing files or to
            automatically increment the target filename. Defaults to True.

    Returns:
        MgFigure: An MgFigure object. Numeric results are available in ``.data``:
            'tempo_bpm', 'dominant_frequency', 'qom', 'times', 'freqs', 'spectrum', 'fps',
            'frame_locked' (what `clean` removed) and 'reason' (why there is no tempo, or
            None). 'tempo_bpm' and 'dominant_frequency' are NaN when no tempo is found.
    """
    from musicalgestures._fold import estimate_period

    target_name = resolve_filename(self.of, '_motiontempo.png', target_name, overwrite)

    qom, fps, frame_locked = quantity_of_motion(self.filename, clean=clean, report=True)
    mean_qom = float(qom.mean())

    times = np.arange(len(qom)) / fps

    # Dominant motion frequency and its spectrum within [fmin, fmax]
    reason = None
    try:
        dom_freq = 1.0 / estimate_period(qom, fps, min_period=1.0 / fmax, max_period=1.0 / fmin,
                                         min_prominence=min_prominence)
    except ValueError as error:
        dom_freq = float('nan')
        reason = str(error)
        warnings.warn(f"no clear motion tempo in {os.path.basename(self.filename)}: {reason}",
                      RuntimeWarning, stacklevel=2)
    tempo_bpm = dom_freq * 60.0

    freqs = np.fft.rfftfreq(len(qom), d=1.0 / fps)
    spectrum = np.abs(np.fft.rfft(qom - qom.mean()))

    fig, ax = plt.subplots(nrows=2, figsize=(12, 6), dpi=dpi)
    fig.patch.set_facecolor('white')
    fig.patch.set_alpha(1)

    if title is None:
        title = ''
    if title == 'filename':
        title = os.path.basename(self.filename)
    fig.suptitle(title, fontsize=16)

    ax[0].plot(times, qom, color='#1f77b4', lw=0.8)
    # Average quantity of motion line + number
    ax[0].axhline(mean_qom, color='#d62728', ls='--', lw=1.2,
                  label=f'avg QoM = {mean_qom:.3f}')
    ax[0].legend(loc='upper right')
    ax[0].set(title='Quantity of motion', xlabel='Time (s)', ylabel='QoM (normalised 0–1)')
    ax[0].set_xlim(0, times[-1] if len(times) else 1)
    ax[0].set_ylim(0, max(qom.max() * 1.05, 1e-6))

    mask = (freqs >= fmin) & (freqs <= fmax)
    ax[1].plot(freqs[mask], spectrum[mask], color='#ff7f0e', lw=0.9)
    # Dominant frequency line + number
    if dom_freq > 0:
        ax[1].axvline(dom_freq, color='r', ls='--', lw=1.2,
                      label=f'dominant frequency = {dom_freq:.2f} Hz ({tempo_bpm:.1f} BPM)')
        ax[1].legend(loc='upper right')
    else:
        ax[1].text(0.99, 0.95, 'no clear tempo', transform=ax[1].transAxes, ha='right', va='top')
    ax[1].set(title='Motion spectrum', xlabel='Frequency (Hz)', ylabel='Magnitude')
    ax[1].set_xlim(fmin, fmax)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(target_name, format='png', transparent=False)
    plt.close(fig)

    data = {
        'tempo_bpm': tempo_bpm,
        'frame_locked': frame_locked,
        'reason': reason,
        'dominant_frequency': dom_freq,
        'mean_qom': mean_qom,
        'qom': qom,
        'times': times,
        'freqs': freqs,
        'spectrum': spectrum,
        'fps': fps,
    }

    mgf = MgFigure(
        figure=fig,
        figure_type='video.motiontempo',
        data=data,
        layers=None,
        image=target_name)

    return mgf
