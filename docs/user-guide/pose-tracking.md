# Pose Tracking

MGT-python estimates pose from video and reads motion capture. It renders skeleton video,
extracts [landmark](../concepts.md#terms) trajectories (the tracked body points over time) as numpy arrays, derives motion signals, segments postures, and
reads mocap files. What the results mean and how to read them is explained in
[chapter 10 of the wiki](https://github.com/fourMs/MGT-python/wiki/10-%E2%80%90-Pose-and-Motion-Capture).

## Pose extraction

```bash
pip install musicalgestures[pose]   # MediaPipe backend (default)
```

```python
import musicalgestures as mg

mv = mg.MgVideo(mg.examples.dance)
pose = mv.pose()                                # MediaPipe (default): 33 landmarks, fast on CPU
pose = mv.pose(model='coco', device='cpu', downsampling_factor=4)   # OpenPose, multi-person
pose = mv.pose(style='markers', overlay=False, background='white')  # print-friendly render
pose = mv.pose(marker_history=10)               # motion trail behind each marker
pose.show()
traj = mg.extract_pose_landmarks(mg.examples.dance, fps=30, width=640)
```

`pose()` returns an `MgVideo` with the skeleton overlaid and writes a keypoint data file.
Its parameters: `model` (`'mediapipe'` default; `'body_25'`/`'coco'`/`'mpi'` need about 200 MB
of Caffe weights, are slow without CUDA and need `opencv-python<5`), `style`
(`'both'`/`'markers'`/`'skeleton'`), `overlay`, `background` (`'black'`/`'white'`), `device`
(`'cpu'`/`'gpu'`; OpenPose without CUDA falls back), `threshold` (keypoint confidence, 0–1),
`data_format` (`'csv'`/`'tsv'`/`'txt'`/`'c3d'`, combinable), and `use_cache` (repeat calls
with the same `model` and `threshold` reuse the keypoints). Two summary images are attached to
the result, `pv.average_pose` and `pv.trajectories`, each with a stats CSV.
`trajectory_background` (`'black'`/`'white'`/`'transparent'`) and `trajectory_labels=True`
control the trajectories render. The default backend is MediaPipe (Lugaresi et al., 2019) with the 33-landmark BlazePose model
(Bazarevsky et al., 2020). Without MediaPipe, `pose()` falls back to OpenPose (Cao et al., 2021)
`body_25`, and on OpenCV 5 the OpenPose backends raise `MgDependencyError`.

`extract_pose_landmarks()` needs MediaPipe and returns a dict whose `landmarks` array is
`(F, 33, 3)` as `(x_px, y_px, visibility)`, with `NaN` rows for undetected frames and a
`detection_rate` field.

!!! tip "GPU acceleration"
    `pose(model='mediapipe', device='gpu')` works with the standard pip OpenCV. The OpenCV-based methods (`flow.dense(use_gpu=True)`, `blur_faces(use_gpu=True)`, OpenPose `device='gpu'`) need OpenCV built with CUDA; check with `mg.cuda_build_available()`.

![MediaPipe landmarks on the dance example](../images/examples/pose_landmarks.gif)

## Visualisations

```python
mv.pose_waterfall(style='skeleton', n_samples=60).show()   # (x, time, y) waterfall
mv.pose_segments(n_bins=24).show()      # circular (rose) statistics per body segment + CSV
mv.pose_center().show()                 # centre on the global centroid (mccenter port)
mv.pose_distance().show()               # cumulative distance per marker (mccumdist port)
```

All return `MgFigure` and reuse cached keypoints from a prior `pose()` call, or run `pose()`
first and forward pose keyword arguments.

![Pose waterfall of the dance example, trajectories](../images/examples/pose_waterfall_trajectories.png)

![Pose waterfall of the dance example, skeleton](../images/examples/pose_waterfall_skeleton.png)

![Circular statistics of the pose segments](../images/examples/pose_segments.png)

## Keypoint trajectories

```python
mv.keypoint_trajectories(markers=['nose', {'right hand': [16, 18, 20, 22]}], start=60, end=90)

from musicalgestures import keypoint_trajectories
keypoint_trajectories(traj['landmarks'], traj['time'], markers=[0, 15, 16],
                      background=still_rgb, target_name='hands.png')
```

A marker is a name, an index, the mean of a group (`{'shoulders': ['lsh', 'rsh']}`) or
another track on the same frames (`{'slide end': array}`). An unknown name is an error.
[Explained in the wiki](https://github.com/fourMs/MGT-python/wiki/10-%E2%80%90-Pose-and-Motion-Capture#keypoint-trajectories-keypoint_trajectories). See
[`_trajectories`](../musicalgestures/_trajectories.md).

![Paths of the dancer's wrists and ankles from 25 to 40 s over the empty room, coloured by time, with their positions over time](../images/examples/dancer_keypoint_trajectories.png)

## Instrument parts: the tip of a rod

```python
from musicalgestures import track_rod_tip
res = track_rod_tip('trombone.mp4', anchor=mouth_xy, times=pose_t, anchor_size=(1280, 720),
                    hint=hand_xy, windows=[(60, 90)], hwaccel='cuda')
res['length']      # px from the anchor to the tip, per video frame
```

The far end of a thin rigid part (a slide, a bow, a drumstick), per video frame, with the
anchor-to-tip length in pixels. [Explained in the wiki](https://github.com/fourMs/MGT-python/wiki/10-%E2%80%90-Pose-and-Motion-Capture#the-tip-of-an-instrument-track_rod_tip),
with its limits. See [`_rodtrack`](../musicalgestures/_rodtrack.md).

## Mocapgrams from pose

```python
r = mg.extract_pose_landmarks('dancer.avi', world_landmarks=True)
g = mg.pose_mocapgram(r['world'], r['time'], points=[0, 11, 12, 15, 16, 23, 24], variant='rgb')
plt.imshow(np.nan_to_num(g['image'], nan=1), aspect='auto')
```

`variant='rgb'` (x, y, z as red, green, blue) or `'depth'` (depth as brightness, direction as
hue, with `hue_key()` as its key). [Explained in the wiki](https://github.com/fourMs/MGT-python/wiki/10-%E2%80%90-Pose-and-Motion-Capture#mocapgrams-from-pose-pose_mocapgram).
See [`_mocapgram`](../musicalgestures/_mocapgram.md).

![Mocapgrams of 13 of the dancer's keypoints, one row each, in the rgb and the depth variant, with the hue key](../images/examples/dancer_pose_mocapgram.png)

## Height and speed of body parts

```python
groups = {'right hand': [16, 18, 20, 22], 'head': [0], 'knees': [25, 26]}
h = mg.marker_heights(xy, score, t, groups, ref=[23, 24], torso=([11, 12], [23, 24]),
                      min_score={'default': 0.5, 'knees': 0.3})
v = mg.marker_velocity(xy, score, t, groups, torso=([11, 12], [23, 24]))
```

Height in torso lengths above the hips, and speed in torso lengths per second (0.2–5 Hz). A
hidden point is a gap that the filter never runs across. `missing_pct` gives each part's share
of missing frames, and `frame=(width, height)` turns points outside the image into gaps.
[Explained in the wiki](https://github.com/fourMs/MGT-python/wiki/10-%E2%80%90-Pose-and-Motion-Capture#height-and-speed-of-body-parts-marker_heights-marker_velocity).

![Height above the hips and speed of the dancer's hands, head and knees, in torso lengths](../images/examples/dancer_marker_heights.png)

## Sway modes

```python
from musicalgestures import pose_modes
m = pose_modes(traj['landmarks'], traj['time'], points=[0, 11, 12, 23, 24, 25, 26],
               scale=torso_px, n_components=3)
m['explained'], m['period_s'], m['horizontal_share'], m['translation']
```

Sway modes by principal component analysis, each with loadings, a time series and a dominant
period. A period at the band edge (`at_band_edge`) means none was found. Include a point that
should stay still as a control. [The wiki](https://github.com/fourMs/MGT-python/wiki/10-%E2%80%90-Pose-and-Motion-Capture#sway-modes-pose_modes) explains how to read the
modes. See [`_posemodes`](../musicalgestures/_posemodes.md).

![The dancer's first three sway modes as arrows on the median posture, and how far into each mode the body is over time](../images/examples/dancer_pose_modes.png)

## Action functions

```python
from musicalgestures import function_spans, function_summary
spans = function_spans(times, labels, energy=speed, part='right arm')
function_summary(spans, {'piece 1': (10, 200)})
```

Per-frame labels (`'sound-facilitating: phrasing'`) become spans, and the summary gives the
share of time and of motion energy per function. `ACTION_FUNCTIONS` holds the four functions
with their definitions. The rules that decide a label come from the caller. [The taxonomy is explained in
the wiki](https://github.com/fourMs/MGT-python/wiki/10-%E2%80%90-Pose-and-Motion-Capture#action-functions-function_spans). See [`_functions`](../musicalgestures/_functions.md).

![Spans in which the dancer's arms and legs move faster than their 60th percentile, labelled sound-accompanying](../images/examples/dancer_function_spans.png)

## Normalising

```python
from musicalgestures import normalise_poses
normalised = normalise_poses(traj['landmarks'])   # (F, L, 2), pelvis-centred, torso-scaled
```

`normalise_poses()` is detector-agnostic: it recognises MediaPipe-33, YOLO/COCO-17 (Maji et al., 2022) and
the OpenPose skeletons by landmark count, and takes explicit `anchors` for anything else.
Frames the detector missed come back as `NaN`, never interpolated.

## Posegram and pose timeline

```python
mv.posegram()                          # one landmark per row, coloured by speed
mv.posegram_spatial()                  # image position on the y-axis, motiongram-like
mv.pose_timeline(view='strip')         # postures at regular instants; 'room', 'bands'
mv.pose_timeline(view='marey', every=15)   # every posture, overlapping, time left to right
```

All return `MgFigure`. The `marey` view takes `step` (pixels per posture), `every` (draw every
n-th frame), `held=True` (the axis of a held instrument) and `audio=True` (the video's sound in a
lane under the strip). [The views are explained in the wiki](https://github.com/fourMs/MGT-python/wiki/10-%E2%80%90-Pose-and-Motion-Capture#pose-timeline-mgvideopose_timeline).
See the
[`_posegram`](../musicalgestures/_posegram.md) and
[`_posetimeline`](../musicalgestures/_posetimeline.md) API pages.

![Posegram of the dance example](../images/examples/dancer_posegram.png)

![Pose timeline of the dance example, as a strip](../images/examples/dancer_pose_timeline_strip.png)

## Derived signals

```python
wrists = traj['landmarks'][:, [15, 16], :2]
conf = traj['landmarks'][:, [15, 16], 2]
speed = mg.limb_speed_from_landmarks(wrists, conf, traj['fps'])   # (F,) px/s
impacts = mg.impact_events(wrists, traj['fps'])                    # {'time', 'magnitude', ...}
qom, env, fs = mg.normalized_qom(traj['landmarks'][..., :2], traj['fps'])  # body-lengths/s
```

All are numpy-only and NaN-aware, so they work without MediaPipe and on landmarks from any
source. A limb-speed peak comes before contact, and impacts are candidates. [The wiki](https://github.com/fourMs/MGT-python/wiki/10-%E2%80%90-Pose-and-Motion-Capture#pose-derived-signals-limb-speed-impacts)
explains both.

## Posture segmentation

```python
postures = mv.postures_from_pose()               # list of Posture spans (held configurations)

from musicalgestures._postures import key_postures, match_postures
groups = key_postures(postures, radius=0.2)      # recurring postures, longest-held first
match_postures(postures, template, 'T-shape')    # label matches; a pose by example
```

A recording in which the body never stops holds no postures. Poses are only proposed as
labels on postures. The [Concepts page](../concepts.md) carries the position/posture/pose
scheme, and [the wiki](https://github.com/fourMs/MGT-python/wiki/10-%E2%80%90-Pose-and-Motion-Capture#segmenting-postures-_postures) explains the segmentation.

![The dancer's one recurring held posture and the two times it was held, over the heights of the wrists](../images/examples/dancer_postures.png)

## Mocap I/O

```python
names, data, fs = mg.read_qtm_tsv('take01.tsv')     # data: (T, M, 3), zeros -> NaN
result = mg.compare_envelopes(env_video, env_mocap, fs_a, fs_b)
result['r'], result['n']                             # Pearson r, overlapping seconds
```

`compare_envelopes()` takes precomputed 1-D envelopes on a 1 s grid and returns
`NaN` for `r` below 3 s of overlap. It is for validation, not alignment, and [the wiki](https://github.com/fourMs/MGT-python/wiki/10-%E2%80%90-Pose-and-Motion-Capture#worked-example-validating-video-pose-against-mocap)
has a worked example. `read_qtm_tsv()` lives in
[micromotion](https://fourms.github.io/micromotion/) and is re-exported here, and
`compare_envelopes()` calls micromotion's implementation. `compare_modality_envelopes()` is a
deprecated name for `compare_envelopes()`, removed in 2.0. Micromotion's `dominant_frequency()` is not re-exported at the top level,
where `musicalgestures.dominant_frequency` is a different function.

## Body shape

`body_shape()` turns landmarks into the shape of the upper body per frame: `arm_extent` (how far elbows and wrists reach from the middle of the shoulders), the height of each hand above its shoulder, `hand_spread`, the head's offset and height against the shoulders, trunk and shoulder tilt, `arm_asymmetry` (0 when the arms mirror each other) and `shoulder_width`. Lengths are in shoulder widths, the median over the recording, so a near and a far camera give the same values; only the upper body is used, so a seated musician is measured like a standing one.

```python
pose = mg._posetools.extract_pose_landmarks("dancer.avi", model_complexity=2)
shape = mg.body_shape(pose)
facing = shape[shape.shoulder_width > 0.5]      # leave out frames turned away from the camera
```

The values are positions and postures, a rung below anything expressive: a raised, open posture is measured, not read as joy. Turned away from the camera, the shoulder line is foreshortened, and the tilts and left-right measures are less reliable; `shoulder_width` says when.

## Facial expression

`face_expressions()` reads MediaPipe's face landmarker over a video and returns one row per frame: whether a face was found, the 52 blendshape scores (facial actions such as `mouthSmileLeft` or `browInnerUp`, 0 to 1), head yaw, pitch and roll in degrees, and composites of related blendshapes (`smile`, `brow_raise`, `brow_lower`, `eye_closure`, `eye_squint`, `jaw_open`, `mouth_press`, `lip_pucker`, `mouth_frown`, `cheek_puff`). The model (about 4 MB) is downloaded on first use and runs locally.

```python
import musicalgestures as mg
from musicalgestures._hierarchy import Hierarchy

face = mg.face_expressions("closeup.mp4", crop=(0, 110, 1280, 710), out="face.csv")
events = mg.face_events(face)          # blink, gaze down, smile, head down, up, left, right
mg.timeseries_to_elan(face, "closeup.mp4", "elan/session", ["smile", "brow_raise", "eye_closure", "head_yaw"],
                      hierarchy=Hierarchy(levels={**events, "notes": []}))
```

`face_events()` turns the table into actions with an onset and an end. A blink is a brief closure that opens again, found against the blink score's running median, so that a glance down, which lowers the lids too, is not counted. Blinks need a close view of the eyes: on one recording they were found with about 60 pixels between the eyes and not with about 40. Head movements are excursions from the head's running posture that return within two seconds; they hold up across camera angles better than the other events. `face_segments()` gives spans for any single channel above a threshold.

`affect=True` adds `valence` and `arousal` (-1 to 1), estimated by HSEmotion's `enet_b0_8_va_mtl` model on the face the landmarker found (`pip install 'musicalgestures[affect]'`). These are a model's reading of the face, learnt from people's judgements of photographs, not movements of the face: an observer's attribution, a rung above the blendshapes, to be reported as one. The model was trained on AffectNet, whose licence covers non-commercial research. Categorical emotion labels are left out on purpose: four recognisers run on the same musician agreed little on them.

A face that is small in the frame and moves about, as in a whole-body recording, is read through a crop that follows the head: `follow` takes the pose of the same video and crops around the nose in every frame, enlarged before the face landmarker sees it.

```python
pose = mg._posetools.extract_pose_landmarks("stage.mp4", model_complexity=2)
face = mg.face_expressions("stage.mp4", follow=pose)
```

The scores describe movement of the face, not what the performer felt; a threshold is best taken from the recording's own distribution, since the range of a blendshape differs between faces and cameras. Angles are relative to the camera. A frame where the face is turned away is NaN, so a musician looking down at the keys is missing rather than expressionless. Expression data of an identifiable person is personal data.

## Further

- [Chapter 10 of the wiki](https://github.com/fourMs/MGT-python/wiki/10-%E2%80%90-Pose-and-Motion-Capture): the course chapter on pose and motion capture
- [`_posetools`](../musicalgestures/_posetools.md): landmark extraction and derived signals
- [`_postures`](../musicalgestures/_postures.md): posture segmentation and matching
- [`_posegram`](../musicalgestures/_posegram.md) · [`_posetimeline`](../musicalgestures/_posetimeline.md): the pose pictures
- [`_trajectories`](../musicalgestures/_trajectories.md) · [`_rodtrack`](../musicalgestures/_rodtrack.md): keypoint paths and instrument tips
- [`_pose`](../musicalgestures/_pose.md) · [`_pose_visualize`](../musicalgestures/_pose_visualize.md): the `MgVideo.pose()` pipeline
- [`_mocap`](../musicalgestures/_mocap.md): mocap I/O re-exports
- [`_face`](../musicalgestures/_face.md): facial actions and head angles
- [`_bodyshape`](../musicalgestures/_bodyshape.md): the shape of the upper body per frame

## References

- Bazarevsky, V., Grishchenko, I., Raveendran, K., Zhu, T., Zhang, F., & Grundmann, M. (2020). BlazePose: On-device Real-time Body Pose tracking. *arXiv*. https://doi.org/10.48550/arXiv.2006.10204
- Burger, B., & Toiviainen, P. (2013). MoCap Toolbox - A Matlab toolbox for computational analysis of movement data. *Proceedings of the Sound and Music Computing Conference*, 172–178. https://jyx.jyu.fi/dspace/handle/123456789/42837
- Cao, Z., Hidalgo, G., Simon, T., Wei, S.-E., & Sheikh, Y. (2021). OpenPose: Realtime Multi-Person 2D Pose Estimation Using Part Affinity Fields. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 43(1), 172–186. https://doi.org/10.1109/TPAMI.2019.2929257
- Jensenius, A. R., Skogstad, S., Nymoen, K., Godøy, R. I., Torresen, J., & Høvin, M. E. (2009). Reduced displays of multidimensional motion capture data sets of musical performance. *Proceedings of the Conference of the European Society for the Cognitive Sciences of Music*.
- Jensenius, A. R., Wanderley, M. M., Godøy, R. I., & Leman, M. (2010). Musical gestures: Concepts and methods in research. In R. I. Godøy & M. Leman (Eds.), *Musical gestures: Sound, movement, and meaning* (pp. 12–35). Routledge. http://urn.nb.no/URN:NBN:no-62321
- Lugaresi, C., Tang, J., Nash, H., McClanahan, C., Uboweja, E., Hays, M., Zhang, F., Chang, C.-L., Yong, M. G., Lee, J., Chang, W.-T., Hua, W., Georg, M., & Grundmann, M. (2019). MediaPipe: A Framework for Building Perception Pipelines. *arXiv*. https://doi.org/10.48550/arXiv.1906.08172
- Maji, D., Nagori, S., Mathew, M., & Poddar, D. (2022). YOLO-Pose: Enhancing YOLO for Multi Person Pose Estimation Using Object Keypoint Similarity Loss. *arXiv*. https://doi.org/10.48550/arXiv.2204.06806
- Wade, L., Needham, L., McGuigan, P., & Bilzon, J. (2022). Applications and limitations of current markerless motion capture methods for clinical gait biomechanics. *PeerJ*, 10, e12995. https://doi.org/10.7717/peerj.12995
