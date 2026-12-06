# Spacetime

Pictures of a person in space and time: the silhouette waterfall, the space-time volume, the
motion history image, the time-coloured composite, and a plate of silhouette panels. What the
pictures show and when to choose which is explained in
[chapter 4 of the wiki](https://github.com/fourMs/MGT-python/wiki/4-%E2%80%90-Video%E2%80%90based-Processes#silhouette-panels).

```python
import musicalgestures as mg

video = mg.MgVideo("session.mp4")
video.silhouette_panels(n_panels=12)                 # a plate of panels, evenly spread
video.silhouette_panels(start=65, step=0.5, n_panels=24, cols=12, landmarks=True)
video.silhouette_waterfall(held=True)                # the profile with the instrument in it
video.time_composite()                               # the strongest moment wins
video.time_composite(combine='latest')               # the last moment wins
video.time_composite(mask=track, mask_object=1)      # one tracked person only
```

## Time-coloured composite

`time_composite()` paints every pixel that moved in the hue of the moment it moved, as bright
as it moved strongly, over the dimmed average frame or on black, with a colour bar for time.
Motion is the absolute difference between consecutive frames above `threshold`. Where a pixel
moved more than once, the strongest moment wins, or the latest with `combine='latest'`.
`mask` takes a `MaskTrack` or a function from an RGB frame to a mask, so that only one
person's motion is coloured. At most `max_frames` (20,000) frames are read, evenly spread, so
an hour is read at about 5 frames a second. `motion_time_map(frames, times)` is the
computation on arrays.

## Silhouette panels

`silhouette_panels()` lays one person out as a row of numbered, timed panels at regular
intervals, under one crop computed from every panel. Give the instants as `n_panels` spread
over the recording, as `start` and `step` in seconds, or as a list of `times`. Pass pose
`landmarks` to draw a stick figure on each silhouette. Paper, ink, line and ground colours are
RGB parameters.

A panel in which no person is found stays empty and is counted: the function returns
`(picture, info)`, where `info["found"]` has one boolean per panel and `info["n_empty"]` the
count, and a `RuntimeWarning` states the number. The method form puts the same dictionary in
the returned image's `data`. When no panel holds a person, or the room plate cannot be built,
an error says so.

## Silhouettes with what the person holds

With `held=True` (the default in `silhouette_panels`, an option in `silhouette_waterfall` and
`spacetime_volume`) the silhouette also takes in whatever differs from the empty room inside a
box around the person and touches the body or sits next to it. The functions behind it take
arrays, so you can use them with any segmenter:

```python
from musicalgestures import held_silhouette, held_axis, held_axes, room_plate_colour

plate, _ = room_plate_colour("session.mp4", width=1280)   # the empty room, in colour
mask = held_silhouette(person, frame, plate)              # person plus held object
line = held_axis(person, frame, plate)                    # (x1, y1, x2, y2) or None
axes = held_axes("session.mp4", every=15)                 # one line per frame, NaN where none
```

`held_axis` reduces the object to its long axis: the first principal component of the pixels
that stick out of the body, from the 2nd to the 98th percentile of their projection. It
returns `None` when nothing sticks out far enough. `held_axes` gives the `(frames, 4)` array
that `pose_timeline(view='marey', segments=...)` draws.

Lengths are fractions of the person's height and areas fractions of the person's area, so the
defaults hold at any resolution. The functions assume a fixed camera, one person (the largest
is taken), an object that differs from the room by more than `tolerance`, and an empty room
plate; the wiki lists what happens when the plate is not empty. Pass your own `plate` or a
better `segmenter` (any function from an RGB frame to a mask) when the lines are wrong.

::: musicalgestures._spacetime
