# Motiontempo

`motiontempo()` estimates the tempo of the motion in a video from its quantity of motion, the
mean absolute difference between consecutive frames.

```python
import musicalgestures as mg

video = mg.MgVideo("session.mp4")
tempo = video.motiontempo()
tempo.data["tempo_bpm"]        # NaN when the motion has no clear tempo
tempo.data["frame_locked"]     # what was removed as the encoder's rhythm
tempo.data["reason"]           # why there is no tempo, or None
```

## The encoder's rhythm

Frame differences of a compressed video carry a rhythm that is not motion. An encoder places
a keyframe at a fixed interval, often every 12 frames, and the frame difference jumps there. A
frame-rate conversion repeats a frame at a fixed interval, and the difference to a repeated
frame is nearly zero. Both are periodic, both lie where human tempo is looked for, and both
are usually stronger than the motion. In the raw signal of the bundled `dancer.avi` the
strongest component is at 125 per minute, which is its keyframe every 12 frames at 25 frames
a second; in that of `pianist.avi` it is at 300 per minute, a near-repeated frame every
sixth.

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

## When there is no tempo

The tempo is the dominant frequency of the cleaned signal between `fmin` and `fmax`, and it
is reported only when it is a peak: at least `min_prominence` (6) times the level within an
octave to each side, and not on the edge of the band. Otherwise `tempo_bpm` is NaN, a
`RuntimeWarning` gives the reason, and the figure says "no clear tempo". Both bundled examples
come out without a tempo at the default: the dancer has no component above 3.1 times its
surroundings, and the pianist has one at 109 per minute that reaches 5.1 times, close to the
110 per minute of the audio. `min_prominence=5` accepts it.

The same signal and the same estimate serve `folded()`, and the same signal serves
`beat_statistics(source='motion')`, `tempo_similarity()`, `phase_synchrony()` and
`dynamics_coupling()`.

::: musicalgestures._motiontempo
