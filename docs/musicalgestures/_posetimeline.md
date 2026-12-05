# Pose timeline

Postures and trajectories over time, flat enough to read at a glance. Four views of one
pose pipeline, behind one function.

```python
import musicalgestures as mg

video = mg.MgVideo("session.mp4")
video.pose_timeline(view='strip', trajectories='traces')   # postures, each with a history
video.pose_timeline(view='room')                           # skeletons where they stood
video.pose_timeline(view='bands')                          # an hour compressed to a strip
video.pose_timeline(view='marey', every=15)                # every posture, overlapping
```

## The four views

**`strip`**—postures at regular instants, each centred and scaled so two can be compared
even if the dancer was at different distances, with the body's path underneath.

![pose_timeline strip view of the bundled dancer example](../images/examples/dancer_pose_timeline_strip.png)

*The bundled `dancer.avi` as a strip: twelve postures, one glance.*

**`room`**—skeletons at their true positions in the frame, with the route drawn over them
and a dot where each drawn posture stands. Moments are chosen for spatial separation, using
the same reasoning as `multishot`: evenly spaced ones land on top of each other. This view
earns its keep only when the dancer travels—on a recording made on one spot the
skeletons pile up where the dancer stands, and `strip` is the view to reach for.

**`bands`**—one row per region of the body, carrying its joint angles over time. Dark is
folded, bright is extended, and a held posture is a flat band—which is what `posegram`
cannot show, since it carries landmark *speed* and a held limb has none.

Rows read down the body: head, torso, arms, hands, legs. `posegram` was reordered to match,
so the two can be read row for row.

![pose_timeline bands view of the bundled dancer example](../images/examples/dancer_pose_timeline_bands.png)

*The same recording as bands: the arm and hand rows carry the dance, the legs hold
still, and the white columns are frames the detector missed—gaps stay gaps.*

**`marey`** draws every posture as thin light lines with dots at the joints on black, at
its true size and place, and moves each one `step` pixels further right than the one before.
Postures overlap, time runs left to right, and the picture is brightest where the body
dwelt. It follows Étienne-Jules Marey's chronophotographs on a fixed plate, which show a
figure in a black suit with white stripes as a train of overlapping line figures.

![pose_timeline marey view of the bundled dancer example](../images/examples/dancer_pose_timeline_marey.png)

*The first 20 seconds of the bundled `dancer.avi`, 500 postures at 3 pixels apart: the arms
rise and fall while the legs stay in place.*

Where `strip` picks a dozen postures and normalises each, `marey` draws them all and
normalises none, so it shows the motion between the moments and keeps a step to the side as
a step to the side. It needs pixel landmarks from a fixed camera, in the 33-point or the
17-point topology.

- `step` is the shift per posture in output pixels (default 3). The strip is the body's width
  plus `step` for every posture after the first, plus margins.
- `every` draws every n-th frame. A few seconds can be drawn frame by frame. For a quarter
  of an hour at 30 frames a second, `every=15` gives two postures a second: about 1,800
  postures and 5,400 pixels. A strip wider than 32,000 pixels is refused with an error that
  names the two parameters.
- `times` gives the axis in seconds, and in minutes and seconds from two minutes on.
- `segments` takes one extra line per frame, `(frames, 4)` as `x1, y1, x2, y2`, drawn in a
  second colour and moved with its posture. It is meant for the axis of a held instrument
  from [`held_axes`](_spacetime.md). The method form computes it with `held=True`:

```python
video.pose_timeline(view='marey', every=15, held=True)     # body and instrument
```

- `audio` draws the sound in a lane under the strip, mirrored like a waveform, with the time
  axis between the postures and the sound. The method form takes `audio=True` and uses the
  video's own sound; `pose_timeline` takes `(times, levels)` on the same clock as `times`,
  such as `peak_envelope()` of another recording. Levels are scaled to their 99.5th
  percentile. It needs `times`.

```python
video.pose_timeline(view='marey', every=15, held=True, audio=True)   # with the sound
```

A posture the detector missed is left out and its place in time stays open. The figure is
laid out in pixels, so save it at the `dpi` it was made with.

## Trajectories on the strip

| `trajectories=` | what it draws |
|---|---|
| `'traces'` | every landmark, as fading ghost skeletons behind each posture |
| `'connect'` | head, pelvis and feet threaded through the postures, lane to lane |
| `'path'` | the room route across the lanes—a **schematic**, see below |
| `None` | postures alone |

**`traces` is usually the one you want.** The fade is the information: a history at constant
alpha says a limb was in several places without saying which it reached last. It also keeps
density *local to each figure*, so a busy passage reads as a busy figure rather than as a
scribble across the whole strip—which is what a single line through a fast section becomes.

**`connect` follows averaged groups, in room space.** Head, pelvis and feet together carry
what a body does vertically; one landmark cannot. They are averages of several landmarks,
which is steadier than any one. Note that in the strip's *body* space the pelvis is the
origin by construction—`normalise_poses` centres on it—so following it there draws a
dead straight line whatever the dancer did. Stability of that kind lives in room coordinates.

**The spatial lines have a limit that no setting fixes.** They are smoothed harder than the
traces—`smooth_spatial` defaults to 45 frames against the traces' 9—because they carry
carriage rather than gesture. That works where the body *has* a stable carriage: standing,
walking, slow phrases. In floor work the head and pelvis genuinely swing through large arcs
many times, and a filter wide enough to calm the lines there is wide enough to eat the arcs
everywhere. Use `'temporal'` for fast passages; its density stays local to each figure
instead of crossing the whole strip.

Note also that a smoothing window wider than the gap between two postures flattens that
segment to a constant, so a short recording sampled many times wants `smooth_spatial`
lowered along with `n_samples`.

**`path` is a schematic and is drawn as one.** Normalising the postures is what removed
their translation, so a room route cannot be to scale in that space.

## What is deliberately absent

**Colour.** The skeletons are black. A ramp across the strip says only "this one came later",
which the left-to-right order already says, and it costs contrast: a pale figure at the end
is harder to read than a black one, and its ghosts nearly invisible.

**Titles and captions.** The only text is the time axis and its unit—`time (s)` when a time
base is available, `time (frames)` when it is not, because 175 is a different claim in each
and nothing else on the figure says which. Everything a caption would say belongs in the
caption of whatever the figure goes into; a plot carrying its own explanation cannot be put
beside another one.

## What it cannot do

**Gaps stay gaps.** Frames the detector missed are not interpolated—filling them would
invent posture. In `bands` they are the white columns that show how much of a row is
actually measured.

**It is downstream of the pose detector**, which on a dance corpus finds a body in 99 to 100
per cent of frames, including on a dark costume against a black curtain. What it loses is
individual *landmarks*—the wrists most often—and a row that needs one is a gap wherever
it is missing.

**It assumes a performer who moves.** On a seated musician the postures are nearly identical
and the strip says little that a single frame would not.

::: musicalgestures._posetimeline
