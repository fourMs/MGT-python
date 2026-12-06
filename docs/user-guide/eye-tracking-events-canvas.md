# Eye Tracking, Events and the Canvas

MGT-python reads a wearer's eye tracker on the video's clock, tests the events of one stream
against the events of another, and measures a painting as a time series. What the results mean, with
the study they were built on, is explained in [chapter 16 of the wiki](https://github.com/fourMs/MGT-python/wiki/16-%E2%80%90-Eye-Tracking,-Events-and-the-Canvas).

```python
import musicalgestures as mg
```

## Eye tracking on the video's clock (`eyetracking()`, `gazegrams()`, `eyetracking_timeline()`)

```python
v = mg.MgVideo("scene_music.mp4")                      # a cut of the scene camera
frames = v.eyetracking("pupil_cloud_export/", start="Music begins")
frames.columns
# frame, time, gaze_x, gaze_y, gaze_az, gaze_el, gaze_vel, worn, fixation, fixation_id,
# saccade, saccade_id, blink, blink_id, pupil_left, pupil_right, pupil_mean,
# head_gyro, head_acc, head_roll, head_pitch, head_yaw
v.gazegrams()             # where the wearer looked per second, oriented like the motiongrams
v.eyetracking_timeline()  # gaze velocity, fixation and blink rates, pupil, head rotation
from musicalgestures import eyetracking_rates, head_turns
rates = eyetracking_rates(frames, v.fps)          # per-second rates, events counted once
turns = head_turns(frames, v.fps, threshold_deg=25)   # spans where the head is turned away
```

`eyetracking()` reads a Pupil Cloud export and places the video on the recording clock by the
event it starts at. Gaze inside blinks is missing, pupil size is masked around blinks and
interpolated, and frames with no sample stay NaN. The standalone functions
(`read_pupil_export`, `pupil_to_frames`, `eye_events`, `gazegram`) work without an `MgVideo`.
See [`_pupillabs`](../musicalgestures/_pupillabs.md).

## Events against events (`event_alignment`, `event_xcorr`)

```python
from musicalgestures import event_alignment, event_xcorr
strokes = [a.start for a in v.actions_from_motion(envelope=hand_speed, fs=v.fps)]
notes = onset_times                                    # e.g. from librosa
a = event_alignment(strokes, notes, duration_s=v.duration, tolerance_s=0.25)
a.verdict            # "attract" | "avoid" | "chance"
a.median_nearest_s, a.surrogate_median_s, a.p_closer, a.p_farther
a.frac_reference_first                                 # share of strokes where the note came first
lags, r = event_xcorr(strokes, notes, v.duration, bin_s=0.1, max_lag_s=3)
```

The references are placed uniformly at random over the recording. `cross_recurrence(x, y, fs)`
in `_correlate` gives recurrence rate at a fixed radius quantile, determinism, mean line length
and the diagonal recurrence profile, each against circular-shift surrogates. See
[`_events`](../musicalgestures/_events.md) and [`_correlate`](../musicalgestures/_correlate.md).

![Two synthetic event streams, their median distance to the nearest reference against random references, and their cross-correlation by lag](../images/examples/event_alignment.png)

## The painting as a time series (`painting()`)

```python
canvas = mg.MgVideo("part1_canvas.mp4")               # a fixed crop of the canvas
fig = canvas.painting(reference_s=5)                  # the first 5 s are the initial canvas
canvas.painting                                       # DataFrame, one row per second
canvas.colourgram_image                               # hue down, time across
fig.data["composition"]["symmetry_lr"], fig.data["palette"]
```

The standalone `painting_content(video)` and `composition(frame)` do the same without an
`MgVideo`. The canvas must be fixed in the frame. See [`_canvas`](../musicalgestures/_canvas.md).
