# Folded view

A motion signal cut at its period and stacked, one period per row. The picture answers the
temporal question, and of the temporal pictures it is the one about repetition: what repeats
lines up vertically, and drift shows as a slant.

```python
import musicalgestures as mg

video = mg.MgVideo("session.mp4")
video.folded()                    # a pulse: the period is estimated from the quantity of motion
video.folded(search='slow')       # a passage that comes round again, tens of seconds long
video.folded(period=21.3)         # or the period given in seconds

folded = mg.fold_signal(envelope, fs=50)      # any one-dimensional signal
figure = mg.folded_view(envelope, fs=50, period=0.5)
```

![folded view of the bundled dancer example](../images/examples/dancer_folded.png)

*The quantity of motion of the bundled `dancer.avi`, folded at 21.3 s. The recording has no
tempo and one slow repetition: the same music comes three times, and each row is one time
through. The bright bands in the second half of each row are where the three line up. The
white corner is where the recording ends.*

How to read it: what repeats at the folding period forms a vertical band. A band that slants
to the right belongs to a period longer than the folding period, one that slants to the left
to a shorter one. A break in a band is a change of pattern. A last row that is at least half
filled is kept and shown as missing where the recording has ended.

## Two kinds of period

When you give no `period`, `estimate_period` looks for one, in one of two ranges.

`search='tempo'` (the default) looks between 0.25 and 10 s for a pulse. It takes the dominant
frequency of the signal and accepts it only when it is a peak: at least `min_prominence` (6)
times the level within an octave to each side, and not on the edge of the band. Folding
needs one period for the whole signal, so this asks for a steady one. A tempo that moves by
phrase is better read with `motiontempo()`, which estimates in windows.

`search='slow'` looks from 8 s up to two fifths of the signal's length for the repetition of
a whole passage. A spectrum cannot do this, since a passage that comes three times gives it
three cycles. The signal is smoothed, and the period is the lag of the highest peak of its
autocorrelation. It is accepted when the correlation there is at least `min_correlation`
(0.25) and higher than 95% of surrogate signals reach, which have the same smoothness and
random phases; a slow wander correlates with itself at some lag as a matter of course.
`alpha=None` skips that test and returns the strongest lag as a candidate.

When no period passes, the function raises an error that says why and asks for a period.

Three cycles are little evidence. In the bundled dancer the sound repeats plainly (its
loudness passes the test at 21.3 s), and the motion has its strongest repetition at the same
21.4 s but at a correlation of 0.28, which a signal that smooth reaches by chance. The period
of the picture above therefore comes from the sound:

```python
import librosa

y, sr = video._load()
loudness = librosa.feature.rms(y=y, hop_length=512)[0]
period = mg.estimate_period(loudness, sr / 512, search='slow')
video.folded(period=period)
```

The two estimators are shared with [`motion_levels()`](_levels.md), which lists every
periodicity of a signal at once: `window_spectra` reads the signal in windows for the fast
range (as `tempo_over_time` does), and `slow_candidates` returns every peak of the smoothed
autocorrelation with the level chance reaches, for the slow range (as `search='slow'` does).

`MgVideo.folded()` reads the quantity of motion with the encoder's frame-locked rhythm
removed (`clean=True`), as `motiontempo()` does; see [`_motiontempo`](_motiontempo.md). The
two bundled videos are described on the [examples page](../examples.md#the-two-example-videos).

::: musicalgestures._fold
