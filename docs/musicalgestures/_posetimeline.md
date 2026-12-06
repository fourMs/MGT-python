# Pose timeline

`pose_timeline()` draws postures and trajectories over time from one pose pipeline, in four
views. What each view shows, how to read the trajectories and where the figure stops being
useful is explained in
[chapter 10 of the wiki](https://github.com/fourMs/MGT-python/wiki/10-%E2%80%90-Pose-and-Motion-Capture#pose-timeline-mgvideopose_timeline).

```python
import musicalgestures as mg

video = mg.MgVideo("session.mp4")
video.pose_timeline(view='strip', trajectories='temporal')  # postures, each with a history
video.pose_timeline(view='room')                            # skeletons where they stood
video.pose_timeline(view='bands')                           # joint angles per body region
video.pose_timeline(view='marey', every=15, held=True, audio=True)  # every posture, overlapping
```

## Views

| `view=` | what it draws |
|---|---|
| `'strip'` | `n_samples` postures at regular instants, each centred and scaled |
| `'room'` | `n_samples` skeletons at their true positions, chosen for spatial separation, with the route |
| `'bands'` | one row per body region, head to legs, carrying its joint angles; dark is folded, bright extended |
| `'marey'` | every posture at its true size and place, each `step` pixels right of the one before |

## Main parameters

- `trajectories` (for `strip`), singly or as a list: `'temporal'` gives every landmark a
  fading history behind its own posture; `'spatial'` threads head, pelvis and feet through
  the postures; `'path'` adds the room route as a schematic. `None` draws postures alone.
- `smooth` is the moving-median window for the temporal traces (default 9 frames),
  and `smooth_spatial` the window for the spatial lines (default 45). A window wider than the gap
  between two postures flattens that segment, so lower it along with `n_samples` for a short
  recording.
- `times` gives the axis in seconds, and in minutes and seconds from two minutes on. Without
  it the axis is in frames.
- `step` (for `marey`) is the shift per posture in output pixels (default 3). The strip is the
  body's width plus `step` for every posture after the first, plus margins.
- `every` (for `marey`) draws every n-th frame. A strip wider than 32,000 pixels is refused
  with an error that names `step` and `every`.
- `segments` (for `marey`) takes one extra line per frame, `(frames, 4)` as `x1, y1, x2, y2`,
  drawn in a second colour and moved with its posture, such as the axis of a held instrument
  from [`held_axes`](_spacetime.md). The method form computes it with `held=True`.
- `audio` (for `marey`) draws the sound in a lane under the strip, mirrored like a waveform.
  The method form takes `audio=True` and uses the video's own sound; `pose_timeline` takes
  `(times, levels)` on the same clock as `times`, such as `peak_envelope()` of another
  recording. Levels are scaled to their 99.5th percentile. It needs `times`.

The `marey` view needs pixel landmarks from a fixed camera, in the 33-point or the 17-point
topology. Frames the detector missed are left as gaps, never interpolated. The figure is laid
out in pixels, so save it at the `dpi` it was made with.

::: musicalgestures._posetimeline
