# Activity raster

One row per tracked person or per body region, time along the axis, colour for how much
that row moved. The picture answers the temporal question: when was there activity, and in
which row.

```python
import musicalgestures as mg

video = mg.MgVideo("session.mp4")
video.activity_raster()                      # body regions, from pose landmarks
video.activity_raster(track=track)           # one row per person, from a MaskTrack
```

![activity_raster of the bundled dancer example](../images/examples/dancer_activity_raster.png)

*The bundled `dancer.avi` by body region: head, torso, arms, hands and legs over 63 seconds.
The thin grey lines are frames without a detected pose.*

`activity_raster(values, times, labels)` is the picture and takes any `(frames, rows)` array.
Two functions build one:

- `region_activity(landmarks, times=...)` gives the speed of each body region in torso
  lengths per second, using the regions of the pose timeline's `bands` view.
- `mask_activity(video, track)` gives the motion inside each mask of a `MaskTrack`, from
  `mask_motion`.

Each row is scaled to its own range by default (`scale='row'`), from the 2nd to the 98th
percentile of its values. Rows differ in size more than in timing: hands move faster than a
torso, and a person near the camera fills more pixels than one at the back, so on a shared
scale only the largest row shows. Use `scale='shared'` when the amounts are comparable and
you want to compare them.

A missing value is drawn in grey and not as zero. A person who left the frame did not stand
still. A series longer than `max_columns` is pooled by maximum, so one frame of activity
still shows in an hour.

::: musicalgestures._raster
