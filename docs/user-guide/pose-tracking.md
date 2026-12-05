# Pose Tracking

Task reference for pose estimation and motion capture in MGT-python: rendering skeleton
video, extracting landmark trajectories as numpy arrays, deriving motion signals,
segmenting postures, and reading mocap files. The full course narrative, including
worked examples and the reasoning behind the defaults, is in
[chapter 10 of the wiki](https://github.com/fourMs/MGT-python/wiki/10-%E2%80%90-Pose-and-Motion-Capture).

## Pose extraction

```bash
pip install musicalgestures[pose]   # MediaPipe backend (default)
```

```python
import musicalgestures as mg

mv = mg.MgVideo(mg.examples.dance)
mv.pose().show()                          # MediaPipe: 33 landmarks, single person
mv.pose(model='body_25')                  # OpenPose: multi-person, needs opencv-python<5
traj = mg.extract_pose_landmarks(mg.examples.dance, fps=30, width=640)
```

`pose()` returns an `MgVideo` with the skeleton overlaid and writes a keypoint data file
(CSV/TSV/TXT/C3D via `data_format`); repeat calls with the same `model` and `threshold`
reuse cached keypoints. `extract_pose_landmarks()` returns a dict whose `landmarks` array
is `(F, 33, 3)` as `(x_px, y_px, visibility)`, with `NaN` rows for undetected frames and a
`detection_rate` field; it requires MediaPipe. Without MediaPipe, `pose()` falls back to
OpenPose `body_25`, and on OpenCV 5 the OpenPose backends raise `MgDependencyError`
because the Caffe importer is gone.

## Visualisations

```python
mv.pose(style='skeleton', overlay=False, background='white', marker_history=10)
mv.pose_waterfall(style='trajectories').show()   # (x, time, y) waterfall
mv.pose_segments(n_bins=24).show()               # circular statistics per body segment
```

All return `MgVideo` or `MgFigure` objects and reuse cached keypoints from a prior
`pose()` call. `pose()` also saves an average-pose image and a marker-trajectories image
by default (`save_average_pose`, `save_trajectories`), each with a companion stats CSV.

## Keypoint trajectories

```python
mv.keypoint_trajectories(markers=['nose', {'right hand': [16, 18, 20, 22]}], start=60, end=90)

from musicalgestures import keypoint_trajectories
keypoint_trajectories(traj['landmarks'], traj['time'], markers=[0, 15, 16],
                      background=still_rgb, target_name='hands.png')
```

Chosen points are drawn over a still of the scene, each path coloured by time on one
shared scale, with each point's horizontal and vertical position over time beside it.
Use it for a handful of points: the hands, the head, the shoulders. A marker can be a
name, an index, the mean of a group (`{'shoulders': ['lsh', 'rsh']}`) or any other track
on the same frames (`{'slide end': array}`), such as the tip from `track_rod_tip`. An
unknown name is an error. See [`_trajectories`](../musicalgestures/_trajectories.md).

## Instrument parts: the tip of a rod

```python
from musicalgestures import track_rod_tip
res = track_rod_tip('trombone.mp4', anchor=mouth_xy, times=pose_t, anchor_size=(1280, 720),
                    hint=hand_xy, windows=[(60, 90)], hwaccel='cuda')
res['length']      # px from the anchor to the tip, per video frame
```

A pose model finds the hand, not what it holds. `track_rod_tip()` finds the far end of a
thin rigid part (a trombone slide, a bow, a drumstick) in the pixels: it removes the static
scene with rolling median backgrounds, keeps what is thin, and casts rays from an anchor
keypoint (the mouth for a trombone, the hand for a bow) to the end of the longest thin
stretch. It runs at the video's own frame rate. The length is in pixels; turning it into
something musical, such as a slide position, is a calibration the caller makes. A tip
hidden behind something in front of the rod is reported too short. See
[`_rodtrack`](../musicalgestures/_rodtrack.md).

## Mocapgrams from pose

```python
r = mg.extract_pose_landmarks('dancer.avi', world_landmarks=True)
g = mg.pose_mocapgram(r['world'], r['time'], points=[0, 11, 12, 15, 16, 23, 24], variant='rgb')
plt.imshow(np.nan_to_num(g['image'], nan=1), aspect='auto')
```

One row per keypoint, time along, and the place of the keypoint about its own centre as colour:
x, y and z as red, green and blue in the classic variant (`'rgb'`), so grey is at rest. The
`'depth'` variant shows depth as brightness and the direction from the body's centre in the
image plane as hue, with `hue_key()` as its colour key. MediaPipe's world landmarks are centred
on the hips, so the hips stay grey, and their depth is an estimate from one camera. See
[`_mocapgram`](../musicalgestures/_mocapgram.md).

## Height and speed of body parts

```python
groups = {'right hand': [16, 18, 20, 22], 'head': [0], 'knees': [25, 26]}
h = mg.marker_heights(xy, score, t, groups, ref=[23, 24], torso=([11, 12], [23, 24]),
                      min_score={'default': 0.5, 'knees': 0.3})
v = mg.marker_velocity(xy, score, t, groups, torso=([11, 12], [23, 24]))
```

Height in torso lengths above the hips, and speed in torso lengths per second, band-limited
0.2 to 5 Hz with micromotion's `velocity_from_position`. A point that is not visible is a gap,
and the filter never runs across one; `missing_pct` says how much of the recording each part
was missing.

## Sway modes

```python
from musicalgestures import pose_modes
m = pose_modes(traj['landmarks'], traj['time'], points=[0, 11, 12, 23, 24, 25, 26],
               scale=torso_px, n_components=3)
m['explained'], m['period_s'], m['horizontal_share'], m['translation']
```

A principal component analysis of several keypoints at once separates the ways a body
sways (a lean, a rock over the hips, a nod) into modes, each with a time series and a
dominant period. Include a point that should stay still (the knees, the ankles) and check
its share of each mode: a mode in which it moves as much as the head is a step or camera
shake, not sway. A period at the band edge (`at_band_edge`) means none was found. See
[`_posemodes`](../musicalgestures/_posemodes.md).

## Action functions

```python
from musicalgestures import function_spans, function_summary
spans = function_spans(times, labels, energy=speed, part='right arm')
function_summary(spans, {'piece 1': (10, 200)})
```

The taxonomy of music-related body motion sorts a performer's motion by function:
sound-producing, sound-facilitating, sound-accompanying and communicative
(`ACTION_FUNCTIONS`). Deciding a label needs rules about the instrument and the sound, which
are yours; these functions turn per-frame labels (`'sound-facilitating: phrasing'`) into
spans and give the share of time and of motion energy per function. See
[`_functions`](../musicalgestures/_functions.md).

## Centring and normalising

```python
mv.pose_center().show()      # centre pose data on its global centroid (mccenter port)
mv.pose_distance().show()    # per-marker cumulative distance (mccumdist port)

from musicalgestures import normalise_poses
normalised = normalise_poses(traj['landmarks'])   # (F, L, 2), pelvis-centred, torso-scaled
```

`normalise_poses()` is detector-agnostic: it recognises MediaPipe-33, YOLO/COCO-17 and
the OpenPose skeletons by landmark count, and takes explicit `anchors` for anything else.
Frames the detector missed come back as `NaN`, never interpolated.

## Posegram and pose timeline

```python
mv.posegram()                          # one landmark per row, coloured by speed
mv.posegram_spatial()                  # image position on the y-axis, motiongram-like
mv.pose_timeline(view='strip')         # postures at regular instants; 'room', 'bands'
mv.pose_timeline(view='marey', every=15)   # every posture, overlapping, time left to right
```

All return `MgFigure`. The posegram shows landmark speed, so a held posture is dark; the
timeline's `bands` view shows joint angles, so a held posture is a flat band. The `marey`
view draws every posture as thin light lines on black and moves each one `step` pixels to
the right of the one before, so you see continuous motion over a few seconds or over a
whole recording; `every` sets how many frames to skip, and `held=True` adds the axis of a
held instrument in a second colour. See the
[`_posegram`](../musicalgestures/_posegram.md) and
[`_posetimeline`](../musicalgestures/_posetimeline.md) API pages.

## Derived signals

```python
wrists = traj['landmarks'][:, [15, 16], :2]
conf = traj['landmarks'][:, [15, 16], 2]
speed = mg.limb_speed_from_landmarks(wrists, conf, traj['fps'])   # (F,) px/s
impacts = mg.impact_events(wrists, traj['fps'])                    # {'time', 'magnitude', ...}
qom, env, fs = mg.normalized_qom(traj['landmarks'][..., :2], traj['fps'])  # body-lengths/s
```

All are numpy-only and NaN-aware, so they work without MediaPipe installed and on
landmarks from any source. A limb-speed peak precedes the actual contact moment, and
`impact_events()` also responds to the backswing, so treat impacts as candidates and
validate against another modality.

## Posture segmentation

```python
postures = mv.postures_from_pose()               # list of Posture spans (held configurations)

from musicalgestures._postures import key_postures, match_postures
groups = key_postures(postures, radius=0.2)      # recurring postures, longest-held first
match_postures(postures, template, 'T-shape')    # label matches; a pose by example
```

`segment_postures()` judges stillness body-relatively, so a held shape carried across the
frame is one posture; a recording in which the body never stops holds no postures. Poses
are only ever proposed as labels on postures, never detected; the
[Concepts page](../concepts.md) carries the position/posture/pose scheme.

## Mocap I/O

```python
names, data, fs = mg.read_qtm_tsv('take01.tsv')     # data: (T, M, 3), zeros -> NaN
result = mg.compare_modality_envelopes(env_video, env_mocap, fs_a, fs_b)
result['r'], result['n']                             # Pearson r, overlapping seconds
```

`compare_modality_envelopes()` takes precomputed 1-D envelopes, bins to a 1 s grid, and
returns `NaN` for `r` below 3 s of overlap. The per-second step is integer-rounded, so
29.97 fps material drifts over long signals: use it for validation, not alignment. These
functions live in [micromotion](https://fourms.github.io/micromotion/) and are
re-exported here.

## Further

- [Chapter 10 of the wiki](https://github.com/fourMs/MGT-python/wiki/10-%E2%80%90-Pose-and-Motion-Capture): the course chapter this page summarises
- [`_posetools`](../musicalgestures/_posetools.md): landmark extraction and derived signals
- [`_postures`](../musicalgestures/_postures.md): posture segmentation and matching
- [`_posegram`](../musicalgestures/_posegram.md) · [`_posetimeline`](../musicalgestures/_posetimeline.md): the pose pictures
- [`_trajectories`](../musicalgestures/_trajectories.md) · [`_rodtrack`](../musicalgestures/_rodtrack.md): keypoint paths and instrument tips
- [`_pose`](../musicalgestures/_pose.md) · [`_pose_visualize`](../musicalgestures/_pose_visualize.md): the `MgVideo.pose()` pipeline
- [`_mocap`](../musicalgestures/_mocap.md): mocap I/O re-exports
- [Video Analysis](video-analysis.md#pose-estimation): full `MgVideo.pose()` signature
