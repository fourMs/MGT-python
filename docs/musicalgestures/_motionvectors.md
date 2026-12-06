# Motion vectors

These functions read the motion vectors an inter-frame codec has already stored in a video,
so that motion is not computed again. What the pictures show, how far the vectors can be trusted
and which files carry them is explained in
[chapter 4 of the wiki](https://github.com/fourMs/MGT-python/wiki/04-%E2%80%90-Video%E2%80%90based-Processes#surveying-a-lot-of-material).

```python
import musicalgestures as mg

video = mg.MgVideo("session.mp4")
video.motionvectors()          # arrows over the video
df = video.motionvectordata()  # one row per decoded frame
video.motionvectoroverview()   # spatial, temporal and spatio-temporal views on one sheet
video.motionscape()            # quantity of motion at every timescale
```

## Functions

- `motionvectors()` draws the vectors as arrows over the video with FFmpeg's `codecview`
  filter. It needs only FFmpeg.
- `motionvectordata()` returns one row per decoded frame: the time, `picture_type`, the
  number of vectors, an area-weighted `magnitude`, and `median_dx` / `median_dy`, the typical
  displacement of the blocks that moved. Keep `picture_type == 'P'` for a usable signal. It
  warns when the file carries no vectors, since zeros would otherwise read as stillness.
  The codec's `source` field gives the direction of the reference frame, plus or minus one, never its distance,
  so a prediction from several frames back reads as a multiple of the per-frame displacement.
  The medians are not affected by this. `magnitude` is a sum and is affected, so it is best
  compared with itself over time and not read as pixels per second.
- `motionvectoroverview()` makes one sheet per recording from a single decode. Every array is
  on the returned figure's `.data`, so further analysis needs no second decode.
- `motionscape()` draws quantity of motion in windows of every length, from short at the base
  to the whole recording at the apex. Pass `track=` any per-frame series, such as `QomRaw`
  from `mg_motion` or a `qom.f4` read from disk, to use frame-differenced quantity of motion
  instead of the vectors. It is built from a cumulative sum, so the cost does not grow with
  window length.

Vectors are exported for H.264 and MPEG-4 Part 2 only. HEVC, VP9 and intra-only formats
such as MJPEG return none.

## Reproducibility

Frame-threaded decoding drops a few motion vectors, and not the same ones twice: 222 in
25.7 million on a 1920x1080 recording, 0.0009%. Threading is about 4.5 times faster, so it is
the default. Pass `deterministic=True` to any function in this module when a result has to
reproduce exactly.

## Requirements

Reading the vectors needs PyAV: `pip install musicalgestures[motionvectors]`. Drawing them
does not. There is no command-line route to the numbers: ffprobe reports that the side data
is present without printing it, and FFmpeg has no numeric dump.

::: musicalgestures._motionvectors
