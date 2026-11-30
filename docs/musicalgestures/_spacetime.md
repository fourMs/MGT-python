# Spacetime

Pictures of a person in space and time: the silhouette waterfall, the space-time volume, the
motion history image, the time-coloured composite, and a plate of silhouette panels.

```python
import musicalgestures as mg

video = mg.MgVideo("session.mp4")
video.silhouette_panels(n_panels=12)                 # a plate of panels, evenly spread
video.silhouette_panels(start=65, step=0.5, n_panels=24, cols=12, landmarks=True)
video.silhouette_waterfall(held=True)                # the profile with the instrument in it
```

## Time-coloured composite

`time_composite()` answers the spatial question, where in the frame the motion was, and adds
time as colour. Each moment of the recording has a hue, early to late, and every pixel that
moved is painted in the hue of the moment it moved, as bright as it moved strongly, over the
dimmed average frame or on black. A colour bar gives the time axis.

![time_composite of the bundled dancer example](../images/examples/dancer_time_composite.png)

*The bundled `dancer.avi`: the arm sweeps of the first 20 seconds in purple, those of the end
in yellow.*

```python
video.time_composite()                              # the strongest moment wins
video.time_composite(combine='latest')              # the last moment wins
video.time_composite(mask=track, mask_object=1)     # one tracked person only
```

Where a pixel moved more than once, the strongest moment wins by default. A performer who
stays in one place moves the same pixels throughout, and with `combine='latest'` the end of
the recording paints over everything before it. Choose `'latest'` when the path matters more
than the events, as for somebody crossing the room once. `motionhistory()` is the related
picture in which brightness is recency and fades; `heatmap()` shows where and how much
without when.

Motion is the absolute difference between consecutive frames above `threshold`. `mask` takes
a `MaskTrack` or a function from an RGB frame to a mask, so that only one person's motion is
coloured. At most `max_frames` (20,000) frames are read, evenly spread, so an hour is read
at about 5 frames a second. `motion_time_map(frames, times)` is the computation on arrays.

## Silhouette panels

`silhouette_panels()` lays one person out as a row of panels at regular intervals, the layout
of Eadweard Muybridge's plates of human and animal locomotion: each panel is one instant,
numbered and timed, with the person as a dark silhouette on a paper-coloured ground. Pass
pose `landmarks` and a light stick figure is drawn on each silhouette.

![silhouette_panels of the bundled dancer example](../images/examples/dancer_silhouette_panels.png)

*The bundled `dancer.avi` as eight panels with the pose on top.*

All panels share one crop, computed from every panel, so a step to the side shows as a change
of place. Give the instants as `n_panels` spread over the recording, as `start` and `step` in
seconds, or as a list of `times`. Paper, ink, line and ground colours are RGB parameters.

A panel in which no person is found stays empty and is counted: the function returns
`(picture, info)`, where `info["found"]` has one boolean per panel and `info["n_empty"]` the
count, and a `RuntimeWarning` states the number. The method form puts the same dictionary in
the returned image's `data`. When no panel holds a person, or the room plate cannot be built,
an error says so.

## Silhouettes with what the person holds

A person segmentation ends at the body, so a musician's silhouette comes without the
instrument. With `held=True` (the default in `silhouette_panels`, an option in
`silhouette_waterfall` and `spacetime_volume`) the silhouette also takes in whatever differs
from the empty room inside a box around the person and touches the body or sits next to it.

Two functions do the work on arrays, so you can use them with any segmenter:

```python
from musicalgestures import held_silhouette, held_axis, held_axes, room_plate_colour

plate, _ = room_plate_colour("session.mp4", width=1280)   # the empty room, in colour
mask = held_silhouette(person, frame, plate)              # person plus held object
line = held_axis(person, frame, plate)                    # (x1, y1, x2, y2) or None
axes = held_axes("session.mp4", every=15)                 # one line per frame, NaN where none
```

`held_axis` reduces the object to its long axis: the first principal component of the pixels
that stick out of the body, from the 2nd to the 98th percentile of their projection. It
returns `None` when nothing sticks out far enough. `held_axes` runs it through a video and
gives the `(frames, 4)` array that `pose_timeline(view='marey', segments=...)` draws.

Lengths are fractions of the person's height and areas fractions of the person's area, so the
defaults hold at any resolution. They assume:

- a fixed camera, since each frame is compared with one room plate;
- one person; where there are several, the largest is taken;
- an object that differs from the room behind it by more than `tolerance`;
- a room plate that is empty. A performer who stands on one spot for most of the recording is
  partly in the plate. The silhouette then also takes in a rim along the body, and
  `held_axis` can return a line for a person who holds nothing: on the bundled `dancer.avi`,
  whose dancer holds nothing, it does so in about 15% of frames. Look at `held_silhouette`
  on a few frames before trusting the lines, and pass your own `plate` or a better
  `segmenter` (any function from an RGB frame to a mask) when they are wrong.

::: musicalgestures._spacetime
