# Motiontempo

`motiontempo()` estimates the tempo of the motion in a video from its quantity of motion, the
mean absolute difference between consecutive frames, and follows it over time. Why the tempo
is read in windows, why the encoder's rhythm is removed first and how the two example videos
read is explained in
[chapter 11 of the wiki](https://github.com/fourMs/MGT-python/wiki/11-%E2%80%90-Pulse,-Cycles-and-Alignment#pulse-in-a-video-motion-tempo-and-levels).

```python
import musicalgestures as mg

video = mg.MgVideo("session.mp4")
tempo = video.motiontempo()
tempo.data["tempo_bpm"]          # the median over the windows; NaN when there is no tempo
tempo.data["tempo_quartiles"]    # its spread
tempo.data["tempo_curve"]        # the tempo per window, at tempo.data["tempo_times"]
tempo.data["tempo_share"]        # the share of windows that agree
tempo.data["reason"]             # why there is no tempo, or None
tempo.data["frame_locked"]       # what was removed as the encoder's rhythm
video.motiontempo(clean=False)   # the frame differences as they are
```

![motiontempo of the bundled pianist example](../images/examples/motiontempo.png)

## The estimate

The signal is cut into windows of 12 s, 4 s apart. Each window gives the frequency of its
largest spectral component between 40 and 240 per minute. A window whose largest component
sits on the edge of the range gives no value. A tempo is reported when at least `min_share`
(by default half) of all windows agree with their median to within 8%, a window at half or
double the median counting as agreeing. The tempo is the median of the agreeing windows, and
their quartiles are its spread. Raise `min_share` for a recording of a minute or two when a
false tempo costs more than a missed one.

When the windows do not agree, `tempo_bpm` is NaN, a `RuntimeWarning` gives the reason, and
the figure shows the scatter. A recording shorter than three windows gets one estimate over
its whole length, which must be a clear spectral peak.

`tempo_similarity()` uses the same estimate, and `folded()`,
`beat_statistics(source='motion')`, `phase_synchrony()` and `dynamics_coupling()` read the
same cleaned signal. The quantity of motion that `motion()` writes to its data file is left as
measured. [`motion_levels()`](_levels.md) lists all levels, of which `motiontempo()` reports
the one strongest in most windows of the beat range.

## Removing the encoder's rhythm

`remove_frame_locked` takes out what repeats on an exact frame lattice, and
`quantity_of_motion` applies it by default (`clean=True`). It looks for a comb in the
spectrum: a line at the frame rate divided by a whole number of frames, and at every multiple
of it, about equally strong up to the highest frequency. Where it finds one, it replaces the
frames of the cycle that depart from the rest, spikes and dips alike, by interpolation, and
subtracts what remains of the cycle's average shape. A signal without such a comb is
returned unchanged.

There are two limits. An artefact that is periodic but irregular within its cycle, such as a pulldown
cadence, is not a full comb and stays in the signal. A keyframe interval that fits fewer than
eight times into the recording is not looked for.

::: musicalgestures._motiontempo
