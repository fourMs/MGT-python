# Motion levels and the motion tempogram

`motion_levels()` lists every periodicity in a motion signal, from tens of seconds down to
several per second, tests each against chance and promotes none of them to the tempo.
`motion_tempogram()` draws them over time. What a level is, how the null is built and how
the two example videos read is explained in
[chapter 11 of the wiki](https://github.com/fourMs/MGT-python/wiki/11-%E2%80%90-Pulse,-Cycles-and-Alignment#several-levels-at-once).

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

The result also holds `families`, `frame_locked` (the lattices flagged against, which
`quantity_of_motion(report=True)` also returns) and `chance`. An empty `levels` says that
nothing in the signal repeats above chance.

## The tempogram

`motion_tempogram` returns the windowed prominence on a logarithmic rate axis from 20 to 480
per minute, 24 rows per octave. `motion_tempogram_view` draws it, with the levels as dashed
lines (green above chance, pale when below chance but present in the sound, grey on a frame
lattice), and extends the axis down to the slowest level, drawn as a line across the whole
recording. With the sound, its tempogram is drawn beneath on the same axes and the same
colour scale, from its onset strength.

![Motion tempogram of the bundled pianist](../images/examples/pianist_motion_tempogram.png)

::: musicalgestures._levels
