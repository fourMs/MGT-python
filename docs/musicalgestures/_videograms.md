# Videograms

A videogram averages each frame across one axis and stacks the result over time. A slit-scan
keeps only one line of each frame. Both answer the spatial-temporal question: one spatial
dimension against time.

## Slit-scan

```python
import musicalgestures as mg

video = mg.MgVideo("session.mp4")
video.slitscan(axis='x', position='motion')            # the column with most motion
video.slitscan(axis='y', position=240)                 # a given row, time running down
video.slitscan(axis='x', follow=landmarks, landmark=16)   # a slit that follows the right wrist
strip, info = mg.slitscan("session.mp4", axis='x')     # the strip as an array
```

![slitscan of the bundled dancer example](../images/examples/dancer_slitscan.png)

*The bundled `dancer.avi` through one pixel column, the one with most motion: the frame's
height against 63 seconds. An arm that passes the line leaves its shape in time.*

With `axis='x'` a pixel column is kept and time runs left to right; with `axis='y'` a row is
kept and time runs top to bottom. What crosses the line is drawn in full detail and in
colour, and what never reaches it is not in the picture, so the position of the line decides what
is shown:

- a number puts it at that pixel, and the default is the centre;
- `position='motion'` puts it on the column or row with the most motion over the recording;
- a sequence with `position_times`, or `follow=` in the method form (a `MaskTrack` or pose
  landmarks), moves the line with a tracked point, so that it stays on the performer. Where
  the point is missing the line is left black.

Frames are read one at a time and only the line is kept, so memory stays the size of the
strip. A recording with more frames than `max_columns` (4,000) is sampled evenly, which for an
hour is about one line a second. `videograms(mode='slit')` remains the short way to get both
fixed-line strips of a short video.

::: musicalgestures._videograms
