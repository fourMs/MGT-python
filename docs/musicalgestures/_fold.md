# Folded view

A motion signal cut at its period and stacked, one period per row. The picture answers the
temporal question, and of the temporal pictures it is the one about repetition: what repeats
lines up vertically, and drift shows as a slant.

```python
import musicalgestures as mg

video = mg.MgVideo("session.mp4")
video.folded()                # the period is estimated from the quantity of motion
video.folded(period=2.18)     # or given in seconds

folded = mg.fold_signal(envelope, fs=50)      # any one-dimensional signal
figure = mg.folded_view(envelope, fs=50, period=0.5)
```

![folded view of the bundled pianist example](../images/examples/pianist_folded.png)

*The quantity of motion of the bundled `pianist.avi`, folded at 2.18 s, four beats of the
audio. Each row is one bar. The horizontal bands are passages with more and less motion;
there is no clear vertical band, so the motion does not repeat bar by bar.*

How to read it: a steady pulse at the folding period is a straight vertical band. A band
that slants to the right belongs to a pulse slower than the folding period, one that slants
to the left to a faster one. A break in a band is a change of pattern.

When you give no `period`, `estimate_period` takes the dominant frequency of the signal (the
estimator `motiontempo()` reports) between `min_period` and `max_period`, and accepts it only
when it is a peak: at least `min_prominence` times the level within an octave to each side,
and not on the edge of the band. When there is no such peak the function raises an error that
says why and asks for a period. Neither bundled example has a period in its quantity of
motion that passes this test.

`MgVideo.folded()` reads the quantity of motion with the encoder's frame-locked rhythm
removed (`clean=True`), as `motiontempo()` does. A compressed video has a keyframe at a fixed
interval, and the frame difference jumps there; without this step the period found on
`dancer.avi` is 0.48 s, which is its keyframe interval of 12 frames. See
[`_motiontempo`](_motiontempo.md).

::: musicalgestures._fold
