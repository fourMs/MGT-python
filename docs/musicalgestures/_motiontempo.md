# Motiontempo

`motiontempo()` estimates the tempo of the motion in a video from its quantity of motion, the
mean absolute difference between consecutive frames, and follows it over time.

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
```

![motiontempo of the bundled pianist example](../images/examples/motiontempo.png)

*The bundled `pianist.avi`: the tempo holds near 110 per minute and moves a little with the
phrases.*

## Tempo in windows

Played and danced tempo moves by phrase. Over a whole recording the spectral peak of such a
tempo is smeared across the range it moved through and may not stand out; in a window of a
few bars it is plain. The signal is therefore cut into windows of 12 s, 4 s apart. Each
window gives the frequency of its largest spectral component between 40 and 240 per minute.
A tempo is reported when half of all windows agree with their median to within 8%. A
window at half or at double the median counts as agreeing, since it is the same pulse counted
at another level, and a window whose largest component sits on the edge of the range gives no
value. The reported tempo is the median of the agreeing windows, and their quartiles are its
spread.

When the windows do not agree, `tempo_bpm` is NaN, a `RuntimeWarning` gives the reason, and
the figure shows the scatter. Motion without a pulse has no tempo, and that is a result.
Half, because a tempo that fluctuates with its phrases often has a third of its windows off
the median, and a recording without a tempo stays below. Windows of smooth unpulsed motion
meet the rule in about one recording of a minute in ten and one of two minutes in forty, and
in none of 400 recordings of five minutes; raise `min_share` for short recordings when a false
tempo costs more than a missed one. A recording shorter than three windows gets one estimate over its
whole length, which must be a clear spectral peak.

For the [two example videos](../examples.md#the-two-example-videos): the dancer has no
tempo (31% of its 13 windows agree), and the pianist has 109 per minute with quartiles 105 to
112 (68% of its 22 windows agree), beside 112 per minute for its sound.

## One level among several

Music runs at several temporal levels at once: the hands subdivide the beat, beats group into
bars and bars into phrases, and a passage may come round again. `motiontempo()` reports one of
them, the level that is strongest in most windows of the beat range. The pianist's motion also
has levels at twice and three times its beat, and the dancer's music repeats every 21 s.
[`motion_levels()`](_levels.md) lists all of them, with their strength against chance, their
steadiness and their metrical relations, and `motion_tempogram()` draws them.

The same estimate serves `tempo_similarity()`. The same cleaned signal serves `folded()`,
`beat_statistics(source='motion')`, `phase_synchrony()` and `dynamics_coupling()`. Cleaning
is an analysis step: the quantity of motion that `motion()` writes to its data file is left
as measured.

## The encoder's rhythm

Frame differences of a compressed video carry a rhythm that is not motion. An encoder places
a keyframe at a fixed interval, often every 12 frames, and the frame difference jumps there. A
frame-rate conversion repeats a frame at a fixed interval, and the difference to a repeated
frame is nearly zero. Both are periodic, both lie where human tempo is looked for, and both
are usually stronger than the motion. In the raw signal of the bundled `dancer.avi` the
strongest component is at 125 per minute, which is its keyframe every 12 frames at 25 frames
a second; in that of `pianist.avi` it is at 300 per minute, a near-repeated frame every
sixth. Both files carry a second, weaker lattice as well, of 25 and of 33 frames.

`remove_frame_locked` takes this out, and `quantity_of_motion` applies it by default
(`clean=True`). It looks for a comb in the spectrum: a line at the frame rate divided by a
whole number of frames, and at every multiple of it, about equally strong up to the highest
frequency. Where it finds one, it replaces the frames of the cycle that depart from the rest,
spikes and dips alike, by interpolation, and subtracts what remains of the cycle's average
shape. Motion is left alone: it does not keep an exact whole number of frames for a whole
recording, and when it does, its harmonics fade, because a body needs several frames to move.
A signal without such a comb is returned unchanged.

Two limits. An artefact that is periodic but irregular within its cycle, such as a pulldown
cadence, is not a full comb and stays in the signal. A keyframe interval that fits fewer than
eight times into the recording is not looked for.

::: musicalgestures._motiontempo
