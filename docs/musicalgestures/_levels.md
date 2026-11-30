# Motion levels and the motion tempogram

Music runs at several temporal levels at the same time. A pianist's hands move faster than
the beat, beats group into bars and bars into phrases, and a passage may come round again
after half a minute. A motion signal carries all of these together, and that is how music is
made, not a fault of the measurement. `motion_levels()` lists every periodicity in the
motion, from tens of seconds down to several per second, and promotes none of them to "the
tempo". `motion_tempogram()` draws them over time.

```python
import musicalgestures as mg

video = mg.MgVideo(mg.examples.pianist)
levels = video.motion_levels()                 # a dict; compares with the sound by default
for level in levels["levels"]:
    print(level["rate"], level["presence"], level["significant"], level["family"], level["ratio"])

figure = video.motion_tempogram()              # MgFigure; data holds the same levels
```

On arrays, with your own signal (one value per frame, or any envelope):

```python
from musicalgestures import motion_levels, motion_tempogram, motion_tempogram_view

result = motion_levels(signal, fs)             # cleans the frame lattice first (clean=True)
gram = motion_tempogram(signal, fs)            # matrix (rates, times), rates, times
fig = motion_tempogram_view(signal, fs, levels=result)
```

![Motion tempogram of the bundled pianist](../images/examples/pianist_motion_tempogram.png)

*The bundled `pianist.avi`: the beat near 113 per minute in the motion and 111 in the sound,
with levels at twice and three times that in both, one metrical family.*

## What a level is

Each level is a dict:

| Key | Meaning |
|---|---|
| `rate`, `period` | per minute, and in seconds |
| `method` | `'spectrum'` from 20 per minute up, `'autocorrelation'` below |
| `strength`, `chance` | the level's strength and the strength chance reaches, in the method's unit |
| `significant` | `strength` beats `chance` (and, for the spectrum, `presence` reaches `min_presence`) |
| `presence` | the share of windows (or, for a slow level, of cycles) in which it stands out |
| `present`, `times` | per window (or cycle), whether it stands out, and the window centres in seconds |
| `frame_locked` | it falls on a frame lattice removed from the signal, or on one of its harmonics |
| `supported` | the reference (the recording's sound) has a significant level within 8%; None without one |
| `family`, `ratio` | levels at 3/2, 2, 3 or 4 times each other form one family; `ratio` is to its slowest member |

The result also holds `families`, `frame_locked` (the lattices flagged against) and `chance`.
An empty `levels` says that nothing in the signal repeats above chance.

A sharp burst of motion once per beat has components at two and three times the beat as well,
so the faster members of a family are either a subdivision or the shape of the beat's gesture.
`present` tells them apart where they come and go on their own: in the pianist, the levels at
twice and three times the beat stand out together in the windows centred from 38 to 50 s,
where the beat level does not, a passage of faster figures in the hands.

## How the levels are found

The two estimators of the tempo functions are reused. From 20 per minute up (a period of 3 s
or shorter) the signal is read in windows of 12 s, 4 s apart, as `motiontempo()` reads it
(`_fold.window_spectra`). Each window's spectrum is taken relative to its own median within an
octave to each side, its prominence, and a level is a peak of the prominence averaged over the
windows.

The null is a set of signals whose power spectrum is the signal's own, averaged over three
tolerances (24%) to each side, with random amplitudes and phases. They keep the slope of the
motion's spectrum and its broad bumps and lose its lines. A level's `strength` is its mean
prominence over theirs at the same rate. `chance` is the strength that 95% of them stay below
at their strongest rate anywhere in the range, so that looking at every rate at once does not
by itself produce levels. `presence` is the share of windows in which the level stands above
what 95% of null windows reach over a stretch of rates as wide as the level: near 1 for a
steady level, near 0.05 for one that is not there. A level must beat `chance` and be present
in at least 10% of the windows.

Below 20 per minute a window holds too few cycles, and a level is a peak of the autocorrelation
of the smoothed signal (`_fold.slow_candidates`), as `estimate_period(search='slow')` finds it.
The signal is smoothed below the beat range (to 0.5 Hz), since a steady beat correlates with
itself at every multiple of its period, and those multiples are the beat again.
Its `strength` is the correlation, and `chance` is what 95% of signals with the same
smoothness and random phases reach, and at least 0.25. A passage that comes three times rarely
beats chance on its own, so a slow lag that coincides with a slow level of the reference is
listed too, with `significant` False.

Both ranges are tested at 5%, so smooth unpulsed motion still shows a weak level now and
then: 5 of 40 such signals of 90 s had one, three in the slow range and three in the fast.
Read a level with a presence near 10%, or a slow one barely above chance, as a candidate.

The frame lattices are those `remove_frame_locked` takes out (`quantity_of_motion(report=True)`
returns them). A level within half a window's resolution (2.5 per minute) of a lattice line has
`frame_locked` True: the lattice is gone, but motion at that rate cannot be told from what
remains of it. Read such a level only when the sound has it as well.

## The two example videos

The [two example videos](../examples.md#the-two-example-videos) are reference cases:

- **Dancer.** No level in the beat range, in motion or sound. One slow level: the music comes
  three times, at 21.3 s, which is plain in its loudness (correlation 0.96 against a chance
  level of 0.41). The motion's strongest repetition lies at the same period, 21.4 s, but at 0.28,
  below the 0.42 that its own length and smoothness reach by chance: the motion follows the
  music's repetition only weakly.
- **Pianist.** A beat at 113 per minute, present in 55% of the windows (111 in the sound), and
  levels at twice (212) and three times (324) the beat. The two faster levels are below chance
  in the motion alone, present in 14% and 23% of the windows, and above chance in the sound
  (212 and 346), so they are listed as supported. All three form one family. The two faster
  levels stand out in the windows centred from 38 to 50 s, where the beat does not. Nothing
  comes round a second time.

No level of either is on a frame lattice.

## The tempogram

`motion_tempogram` returns the windowed prominence on a logarithmic rate axis from 20 to 480
per minute, 24 rows per octave. `motion_tempogram_view` draws it, with the levels as dashed
lines (green above chance, pale when below chance but present in the sound, grey on a frame
lattice), and extends the axis down to the slowest level: below 20 per minute there is no
picture, since a repetition seen three times has no course in time to show, and a slow level
is a line across the whole recording. With the sound, its tempogram is drawn beneath on the
same axes and the same colour scale, from its onset strength.

![Motion tempogram of the bundled dancer](../images/examples/dancer_motion_tempogram.png)

*The bundled `dancer.avi`: no level in the beat range, and the music's repetition at 21 s,
which the motion follows below chance.*

::: musicalgestures._levels
