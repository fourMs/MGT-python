# People on Stage and Camera Motion

A concert video answers two questions a motion measure cannot: *how many people are
performing*, and *is the picture moving because they move or because the camera does*.
Both are read from the video alone.

## Counting who is on stage

```python
import musicalgestures as mg

det = mg.detect_people("concert.mp4", fps=1.0)          # YOLO person boxes, once per second
mg.performer_count(det, start_s=378, end_s=668)          # {'estimate': 1, 'median': 1, 'max': 1, ...}
```

A person detector finds the audience too: heads and shoulders in the lower part of the
frame, cut off by the bottom edge. Performers stand or sit on a raised stage, so their
heads are in the upper half; `on_stage` keeps those boxes and drops the rest. Because an
operated camera rarely shows everyone at once, the span statistic is a high percentile of
the per-frame counts (the wide shots), reported with the median and maximum so the
variation in framing stays visible.

## One mask per person

The motion analyses look at the whole frame. With two dancers, or a performer and an
instrument, they cannot say whose motion they measure. `track_masks` follows each person
with SAM 2 (Segment Anything Model 2) and gives one mask per person per sample; the motion
analyses can then be restricted to one of them.

```python
import musicalgestures as mg

track = mg.track_masks("duo.mp4")                  # people found by YOLO, followed by SAM 2 at 2 fps
mg.mask_holding(track)["longest_clean_s"]          # where each mask can be trusted
m = mg.mask_motion("duo.mp4", track)               # motion inside each mask, 25 fps, beside the whole frame
mg.MgVideo("duo.mp4").motion(mask=track, mask_object=1)   # the usual motion outputs, for person 1 alone
```

Without boxes, people are detected at 20, 40, 60 and 80 s and the frame with most
detections prompts SAM 2; give `boxes` (normalised `x1, y1, x2, y2`) to choose the objects
yourself, an instrument for example. Tracking runs in one-minute chunks, forward and backward
from the prompt frame, and with `redetect=True` each chunk starts from new detections matched
to the carried masks, which keeps a mask from sliding onto the floor or a foot over a long
recording. The track is saved beside the video as `<video>_masks.npz` and read back with
`MaskTrack.load`.

`mask_holding` counts, per person, the samples where the mask is empty (lost), where its
centre jumps, where it shares half its pixels with another mask (merged, where identities
can swap) and where its area has drifted far from the prompt box, and gives the longest run
without any of them. Dancers apart are held for an hour; dancers in contact are not, and the
merged share says how much of the recording that affects. Look at the masks drawn over the
video as well before trusting a series.

SAM 2 needs PyTorch with CUDA and is installed from its repository, since it is not on PyPI
under its own name: `pip install huggingface_hub "git+https://github.com/facebookresearch/sam2.git"`.
Detection needs the `yolo` extra. On a laptop GPU the tracking takes about 20 seconds per
minute of video. Check the number of objects it reports against the people present: in a
dark room with stage lights a detector misses some, or boxes one person twice, and `boxes`
sets the prompts by hand.

## Camera cuts and pan/tilt/zoom

```python
cam = mg.camera_motion("concert.mp4")                    # on a 2 fps proxy, about a minute per hour
cam["summary"]                                           # {'still': 0.86, 'moving': 0.14, 'cut': 0.002}
cam["cuts"], cam["shots"]                                # cut times, spans between cuts
mg.still_runs(cam, 378, 668)                             # the framings: still runs between moves and cuts
mg.camera_state_at(cam, [400.0, 401.0])                  # 'still' | 'moving' | 'cut'
```

Between consecutive frames of the proxy, ORB features and a partial-affine RANSAC fit give
a translation, a scale change and an inlier count. Consistent geometry with a shift or a
zoom is a camera move; no consistent geometry with a large change of the picture is a cut.
Two uses follow:

- **Motion without the camera.** Mask the seconds where the camera moved or cut before
  summarising quantity of motion, a motiongram or an envelope; otherwise a pan is the
  biggest "gesture" in the piece.
- **Counting per framing.** Pass the camera analysis to `performer_count(det, a, b,
  camera=cam)` and the unit becomes a *framing*, a still run of at least ten seconds. Each
  framing gets the 75th percentile of its counts and the widest framing is the estimate. On
  a concert with a moving camera this was exact for a soloist, a duo and a five-piece band
  where the plain percentile counted the audience in the band's wide shot; a choir stays
  under-counted because singers occlude each other.

## Lecture halls and long files

A lecture or defence recording differs in two ways. There is no raised stage, so pass
`head_below=1.0, cut_head_below=1.0` to switch the audience filter off; and the widest framings
show the hall and the projected slides, whose figures are not the speakers, so count the *typical*
framing: `performer_count(det, a, b, camera=cam, stat="typical")` takes the median over framings
instead of the maximum. On a defence this gave 1, 1, 2, 2 for the lecture, the introduction and
the two opponent discussions.

A 36 GB 1080p50 file decodes on the GPU by passing ffmpeg input options through:
`detect_people(video, ffmpeg_input_args=["-hwaccel", "cuda"])` and
`camera_motion(video, ffmpeg_input_args=["-hwaccel", "cuda"])`.

For the picture itself over a whole recording, `extract_tracks` now also writes true videograms
(`videogram_v.u1`, one column per frame) next to the motiongrams; `read_columns(dir, which="videogram_v")`
reads any span at any width.

Both analyses cache well: keep the proxy and the detections next to the recording and the
counts for any span are instant.

## Where this is used

[avsegmenter](https://github.com/fourMs/avsegmenter) runs these functions, with ambiscape's sound-event
tagging and musiscape's segmentation chain, over whole concert and lecture recordings: parts, pieces,
speaker turns, people on stage per camera framing, a web player with an advanced research view, and
standard archival metadata (EBUCore, IIIF, PREMIS, JAMS, METS, BagIt). It is the worked example of
`detect_people`, `performer_count(camera=)`, `camera_motion`, `extract_tracks` with true videograms and
the codec motion vectors used together.
