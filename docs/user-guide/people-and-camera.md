# People on Stage and Camera Motion

MGT-python counts performers, follows each person with a mask, and separates camera motion
from the performers' motion. Why the methods work as they do, what they were
checked on and when to distrust them is explained in
[chapter 17 of the wiki](https://github.com/fourMs/MGT-python/wiki/17-%E2%80%90-People-on-Stage-and-Camera-Motion).

## Counting who is on stage

```python
import musicalgestures as mg

det = mg.detect_people("concert.mp4", fps=1.0)          # YOLO person boxes, once per second
mg.performer_count(det, start_s=378, end_s=668)          # {'estimate': 1, 'median': 1, 'max': 1, ...}
```

`on_stage` keeps the boxes whose heads are in the upper half of the frame, dropping the
audience. The span statistic is a high percentile of the per-frame counts, reported with the
median and maximum. Detection needs the `yolo` extra. See [`_performers`](../musicalgestures/_performers.md).

## One mask per person

```python
track = mg.track_masks("duo.mp4")                  # people found by YOLO, followed by SAM 2 at 2 fps
mg.mask_holding(track)["longest_clean_s"]          # where each mask can be trusted
m = mg.mask_motion("duo.mp4", track)               # motion inside each mask, 25 fps, beside the whole frame
mg.MgVideo("duo.mp4").motion(mask=track, mask_object=1)   # the usual motion outputs, for person 1 alone
```

`boxes` (normalised `x1, y1, x2, y2`) sets the prompts by hand, and `redetect=True` starts each
one-minute chunk from new detections. The track is saved as `<video>_masks.npz` and read back
with `MaskTrack.load`. SAM 2 needs PyTorch with CUDA and is installed from its repository:
`pip install huggingface_hub "git+https://github.com/facebookresearch/sam2.git"`. See
[`_masks`](../musicalgestures/_masks.md).

![The dancer's mask on five frames, the motion inside the mask and in the whole frame, and the number of people counted on stage](../images/examples/dancer_people_masks.png)

## Camera cuts and pan/tilt/zoom

```python
cam = mg.camera_motion("concert.mp4")                    # on a 2 fps proxy, about a minute per hour
cam["summary"]                                           # {'still': 0.86, 'moving': 0.14, 'cut': 0.002}
cam["cuts"], cam["shots"]                                # cut times, spans between cuts
mg.still_runs(cam, 378, 668)                             # the framings: still runs between moves and cuts
mg.camera_state_at(cam, [400.0, 401.0])                  # 'still' | 'moving' | 'cut'
mg.performer_count(det, 378, 668, camera=cam)            # count per framing, the widest as the estimate
```

With `camera=`, each framing (a still run of at least ten seconds) gets the 75th percentile of
its counts, the widest framing is the estimate and the tightest the `low` value. See
[`_camera`](../musicalgestures/_camera.md).

A fit counts as a camera move only when its matched features are spread over the frame: at least
`min_spread` (5 by default) of the nine cells of a 3×3 grid, reported per window as `spread`. A
performer moving in front of a fixed camera fills one to four cells, so the camera reads as still.

![A clip of the dancer cut to the pianist, with the features matched between frames and the cut detected at 4 s](../images/examples/camera_cuts.png)

## Lecture halls and long files

```python
mg.performer_count(det, a, b, camera=cam, stat="typical",       # median over framings
                   head_below=1.0, cut_head_below=1.0)          # no raised stage: filter off
mg.detect_people(video, ffmpeg_input_args=["-hwaccel", "cuda"])  # decode on the GPU
mg.camera_motion(video, ffmpeg_input_args=["-hwaccel", "cuda"])
```

`extract_tracks` writes true videograms (`videogram_v.u1`, one column per frame) next to the
motiongrams, and `read_columns(dir, which="videogram_v")` reads any span at any width. Keep the
proxy and the detections next to the recording, and the counts for any span are instant.

## Where this is used

[avsegmenter](https://github.com/fourMs/avsegmenter) runs these functions over whole concert and
lecture recordings, with ambiscape's sound-event tagging and musiscape's segmentation chain.
