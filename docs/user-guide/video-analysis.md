# Video Analysis

All video analysis methods are called on an `MgVideo` object. Each method writes output files alongside the source video and returns a result object you can use directly or pass to further methods.

```python
import musicalgestures as mg

mv = mg.MgVideo('/path/to/video.avi')
```

This page is a task reference: one snippet per method, with returns and gotchas. The course lives on the wiki and reads in order: [chapter 4](https://github.com/fourMs/MGT-python/wiki/4-%E2%80%90-Video%E2%80%90based-Processes) walks through the video-based processes, [chapter 5](https://github.com/fourMs/MGT-python/wiki/5-%E2%80%90-The-Effects-of-Filtering) shows in pictures what the threshold keeps and discards, and [chapter 15](https://github.com/fourMs/MGT-python/wiki/15-%E2%80%90-360-Video-Anglegrams-and-AEM) covers 360 video.

## Choosing a method

Several methods have overlapping or similar-sounding names. This table disambiguates the most commonly confused pairs, one line each:

| Method | Use it when you want… |
|---|---|
| `average()` | a long-exposure mean of all frames. It is a convenience alias for `blend(component_mode='average')`. |
| `blend()` | to composite all frames with a chosen mode (`'average'`, `'lighten'`, `'darken'`, …). |
| `history()` | a **video** where each frame carries a trail of overlaid past frames. |
| `motionhistory()` | a single **Motion History Image**, one image where brightness encodes *when* motion last happened (recency; order-dependent). |
| `motion().average()` / `heatmap()` | a single motion-**density** image: *where and how much* motion happened (order-independent). |
| `motiongrams()` | how **motion** (frame differences) is distributed in space over time. |
| `videograms()` | how the **raw pixel intensity** (the whole scene, not motion) is distributed in space over time. |
| `ssm()` on `MgVideo` | self-similarity from **visual** features (`features='motiongrams'`/`'videograms'`). |
| `ssm()` on `MgAudio` | self-similarity from **audio** features (`features='spectrogram'`/`'chromagram'`/`'tempogram'`). |
| `pose_waterfall()` | pose **markers** flowing through `(x, time, y)` space (needs pose data). |
| `silhouette_waterfall()` | the **silhouette** profile cascading over a time axis (no pose needed). |
| `silhouette_panels()` | the person as a **silhouette in a row of panels** at regular intervals, with what they hold. |
| `time_composite()` | one image of **where** motion was, coloured by **when** (spatial). |
| `activity_raster()` | **when** each person or body region was active, one row each (temporal). |
| `folded()` | whether motion **repeats**: the signal stacked with one period per row (temporal). |
| `slitscan()` | **one pixel line** of every frame over time, sharp and in colour (spatial-temporal). |
| `motiontempo()` | one **motion** tempo: the level strongest in most windows of the beat range. |
| `motion_levels()` / `motion_tempogram()` | every **periodicity** in the motion at once, from a repeated passage to the hands, and its picture over time (temporal). |
| `motiondescriptors()` | scalar summaries of *how* something moves: motion energy, smoothness (SPARC), entropy, and spectral descriptors. |
| audio `tempo()` / `tempogram()` | the **audio** tempo / rhythmic periodicity. |
| `tempo_similarity()` | to **compare** motion tempo against audio tempo. |

## Where, when, or both

A picture of motion answers one of three questions, and it helps to know which before
choosing:

| Question | Pictures | What they leave out |
|---|---|---|
| **Spatial**: where in the frame was the motion? | `heatmap()`, `motionhistory()`, `time_composite()` | the course of events; `time_composite()` keeps it as colour |
| **Temporal**: when was there motion, and does it repeat? | `motion()` plots, `activity_raster()`, `folded()`, `motiontempo()` | where in the frame it was |
| **Spatial-temporal**: where along one axis, at each moment? | `motiongrams()`, `videograms()`, `slitscan()` | the other spatial axis |

```python
mv.time_composite()                        # spatial: where, coloured by when (MgFigure)
mv.activity_raster()                       # temporal: body regions over time (MgFigure)
mv.folded(period=21.3)                     # temporal: one period per row (MgFigure)
mv.slitscan(axis='x', position='motion')   # spatial-temporal: one pixel column over time (MgFigure)
```

![Time-coloured composite of the dance example](../images/examples/dancer_time_composite.png)
*`time_composite()`: every pixel that moved, in the colour of the moment it moved most.*

`time_composite()` paints each moving pixel in the hue of its moment, early to late, over the dimmed average frame, with a colour bar for time. Where a pixel moved more than once the strongest moment wins; `combine='latest'` lets the last one win. `mask=` restricts it to one tracked person. See [`_spacetime`](../musicalgestures/_spacetime.md).

![Activity raster of the dance example](../images/examples/dancer_activity_raster.png)
*`activity_raster()`: one row per body region, each scaled to its own range; grey is missing.*

`activity_raster()` draws one row per body region from pose landmarks, or one row per person when you pass a `MaskTrack` as `track`. Rows are scaled each to its own range by default, since hands move faster than a torso; `scale='shared'` compares amounts. A missing measurement is grey and not zero. See [`_raster`](../musicalgestures/_raster.md).

![Folded view of the dance example](../images/examples/dancer_folded.png)
*`folded(period=21.3)`: the dancer's quantity of motion, one time through the music per row.*

`folded()` cuts the quantity of motion at a period and stacks the pieces, so that what repeats lines up vertically and drift shows as a slant. Give `period` in seconds or leave it out to have it estimated: `search='tempo'` (the default) looks for a steady pulse, `search='slow'` for a passage that comes round again after tens of seconds. When the signal has no clear period, an error says so and no period is guessed. The dancer above is a recording with no tempo and one slow repetition, the same music three times; the pianist is one with several simultaneous levels and no repetition, for which `motion_tempogram()` is the picture to use. The [examples page](../examples.md#the-two-example-videos) describes both videos. See [`_fold`](../musicalgestures/_fold.md).

![Slit-scan of the dance example](../images/examples/dancer_slitscan.png)
*`slitscan(axis='x', position='motion')`: one pixel column of every frame, side by side.*

`slitscan()` keeps one pixel column (`axis='x'`) or row (`axis='y'`) of every frame, in colour, with time along the long side. A videogram averages across the frame; the slit keeps one line sharp. Put the line at a pixel, at the strongest motion (`position='motion'`), or on a tracked point (`follow=`). See [`_videograms`](../musicalgestures/_videograms.md).

All four read the video in one pass with constant memory and sample a long recording, so they work from a few seconds to an hour.

## AVI conversion (`convert`)

Most methods stream frames through FFmpeg and run on any container, MP4 included. The OpenCV-decoded methods—`flow.dense()`/`flow.sparse()`, `directograms()`, `impacts()`, `history_cv2()`—first convert the input to an all-intra MJPEG `.avi` (cached as `self.as_avi`) for frame-accurate decoding; pass `convert=False` to skip that when your MP4 decodes reliably. `pose()` defaults to `convert=None` (auto): MediaPipe reads the source directly, the OpenPose backends convert. Outputs keep the source container.

```python
mv = mg.MgVideo('clip.mp4')
mv.flow.dense(convert=False)
```

## Threshold and filter parameters

Many methods accept `threshold` and `filtertype`:

- `threshold` (float, 0–1): pixels with a change below this fraction of 255 are set to zero. The default is `0.05`. Higher values remove more background noise but may lose subtle motion.
- `filtertype` (str): `'Regular'` (default) thresholds and median-filters; `'Binary'` binarises the output; `'Blob'` applies erosion instead.

Worked visual examples are in [chapter 5 of the wiki](https://github.com/fourMs/MGT-python/wiki/5-%E2%80%90-The-Effects-of-Filtering); exact semantics in the [filter reference](../musicalgestures/_filter.md).

## Motion analysis

`motion()` renders a motion video, both motiongrams, a motion plot, and a CSV of per-frame data in one call. It returns an `MgVideo` pointing to the motion video.

```python
motion_video = mv.motion()          # returns MgVideo
motion_video.show()
mv.show(key='motion')               # equivalent shorthand

motion_vid = mv.motionvideo()       # motion video only
motiondata = mv.motiondata()        # CSV only (<name>_motion.csv)
motionplots = mv.motionplots()      # motion plot image (MgImage)
score = mv.motionscore()            # average VMAF motion score (float)
```

![Input video beside its motion video](../images/examples/motion_side_by_side.gif)
*Input clip (left) and its motion video (right): only the pixels that change between frames remain.*

The CSV contains one row per frame:

| Column | Description |
|---|---|
| Time | Frame timestamp in milliseconds |
| Qom | Quantity of motion (sum of active pixels) |
| ComX, ComY | Centroid of motion (normalised 0–1) |
| AomX1, AomY1, AomX2, AomY2 | Bounding box of motion area (normalised) |

On long recordings, restrict the work to what you will read: `mv.motion(motion_analysis='qom', save_motiongrams=False)` is roughly 4x faster than the defaults.

## Motiongrams

```python
motiongrams = mv.motiongrams()        # returns MgList[MgImage, MgImage]
motiongrams[0].show()                 # x-motiongram (…_mgv.png)
motiongrams[1].show()                 # y-motiongram (…_mgh.png)
motiongrams.show(key='horizontal')    # select a panel by orientation
mv.show(key='vertical')               # shorthand from the source MgVideo
```

![x-motiongram of the dance example](../images/examples/motiongram_v.png)
*x-motiongram: horizontal motion collapsed onto the x-axis, stacked top→bottom over time.*

## Motion heatmap

`heatmap()` accumulates the absolute frame-to-frame difference into a single colour-mapped image (returns `MgImage`). By default the heat is overlaid on a dimmed average frame; `overlay=False` gives the bare heatmap. `colormap` takes any matplotlib colormap (`'inferno'` default), `blur` smooths, `gamma` (<1) boosts faint motion, and `normalize` scales the most active pixel to the top of the colormap.

```python
heat = mv.heatmap()
heat = mv.heatmap(blur=3, gamma=0.4, colormap='viridis', overlay=False)
heat.show()
```

![Motion heatmap of the dance example](../images/examples/heatmap.png)
*Heatmap: accumulated frame-to-frame difference on the dimmed average frame.*

## Space-time visualisations

Silhouettes are extracted with MediaPipe selfie segmentation when available, else by background subtraction against the average frame (`method='auto'|'mediapipe'|'bgsub'`; best on static-camera recordings). For cleaner silhouettes raise `threshold`, tune `kernel_size`, and set `keep_largest=True`.

```python
mv.multishot(n_bodies=6).show()      # chronophotography (MgImage); stroboscope() is a deprecated alias
mv.silhouette_waterfall(n_samples=40, axis='horizontal').show()   # MgFigure; axes=False for a clean render
mv.silhouette_panels(n_panels=12).show()                          # a plate of silhouette panels (MgImage)
mv.spacetime_volume(n_samples=50).show()                          # 3D (x, y, t) point cloud (MgFigure)
mv.motionhistory().show()            # Motion History Image (MgImage); no silhouette needed
```

![Multishot chronophotograph of the dance example](../images/examples/dancer_multishot.png)
*Multishot: several moments of the recording composited into one picture.*

`silhouette_panels()` shows one person as a dark silhouette in a row of numbered, timed panels that share one crop, the layout of Muybridge's locomotion plates. Choose the instants with `n_panels`, with `start` and `step` in seconds, or with `times`; pass `landmarks` for a stick figure on each silhouette. With `held=True` (the default) the silhouette includes what the person holds, such as an instrument: whatever differs from the empty room next to the body. This needs a fixed camera, one person, and an object that differs from the room. A panel without a person stays empty and is counted in the returned image's `data`. `silhouette_waterfall()` and `spacetime_volume()` take `held=True` as well. The [`_spacetime`](../musicalgestures/_spacetime.md) page lists the assumptions.

![Silhouette panels of the dance example](../images/examples/dancer_silhouette_panels.png)
*Silhouette panels: eight instants under one crop, with the pose drawn on top.*

`motionhistory()` encodes recency (order-dependent), while `heatmap()`/`motion().average()` encode density (order-independent). Its `decay` sets trail length as a fraction of the clip; `normalize` defaults to `False` because normalising over-brightens residual trails on clips that end in stillness. Chapter 4 of the wiki works through the density-against-recency distinction.

## Motion tempo

`motiontempo()` estimates the motion tempo from the quantity-of-motion signal, in windows, and reports it in Hz and BPM with its spread and its course over time (returns `MgFigure`). Restrict the search band with `fmin`/`fmax` (Hz).

```python
mt = mv.motiontempo()
print(mt.data['tempo_bpm'], mt.data['tempo_quartiles'])     # NaN when there is no tempo
print(mt.data['tempo_times'], mt.data['tempo_curve'])       # the tempo per window
print(mt.data['frame_locked'])                              # the encoder's rhythm that was removed
mt.show()
```

The tempo is estimated in windows of 12 s because played and danced tempo moves by phrase, and one spectrum over a whole recording smears a moving tempo. A tempo is reported when half of the windows agree with their median to within 8%; it is their median, and `tempo_quartiles` is the spread. Half, because a tempo that fluctuates with its phrases often has a third of its windows off the median; for a recording of a minute or two, raise `min_share` when a false tempo costs more than a missed one. When the windows do not agree, `tempo_bpm` is NaN and a warning gives the reason: motion without a pulse has no tempo. Of the [two example videos](../examples.md#the-two-example-videos), the pianist comes out at 109 per minute, beside 112 for its sound, and the dancer with no tempo.

### Several levels at once

Music runs at several temporal levels at the same time, and that is a property of music, not a fault of the measurement: the hands subdivide the beat, beats group into bars and bars into phrases, and a passage may come round again. `motiontempo()` reports one of these levels. `motion_levels()` lists all of them, from tens of seconds down to eight per second, each with its period, its strength against chance, its steadiness (the share of windows in which it stands out) and a flag when it falls on the encoder's frame lattice, and groups levels at 3/2, 2, 3 and 4 into metrical families. `motion_tempogram()` draws the windowed spectrum over time on a logarithmic rate axis with the levels marked, and the sound's tempogram beneath it, measured the same way.

```python
levels = mv.motion_levels()                       # compared with the recording's sound
for level in levels['levels']:
    print(level['rate'], level['presence'], level['significant'], level['supported'], level['ratio'])
mv.motion_tempogram().show()
```

![Motion tempogram of the pianist](../images/examples/pianist_motion_tempogram.png)
*`motion_tempogram()` on the pianist: a beat near 113 per minute and levels at twice and three times it, in motion and sound.*

The pianist moves at its beat (113 per minute; 111 in its sound) and at twice and three times it; the dancer has no level in the beat range and one slow level, the music's repetition at 21 s, which its motion follows below chance. See [`_levels`](../musicalgestures/_levels.md).

Compressed video carries a keyframe rhythm in its frame differences: the difference jumps at every keyframe, often every 12 frames, which at 25 frames a second is 125 per minute, inside the tempo band and usually stronger than the motion. A converted frame rate adds a rhythm of repeated frames. `motiontempo()` removes what repeats on an exact frame lattice before it estimates (`clean=True`); set `clean=False` to analyse the frame differences as they are. Cleaning is an analysis step: the quantity of motion that `motion()` writes to its data file stays as measured. The [`_motiontempo`](../musicalgestures/_motiontempo.md) page describes the method and its limits.

## Motion descriptors

`motiondescriptors()` returns an `MgFigure` of scalar motion descriptors computed from the QoM signal, also written to `_motiondescriptors.csv`:

| descriptor | meaning |
|---|---|
| `motion_energy` | mean squared QoM, the overall amount of motion. |
| `motion_smoothness` | SPARC (spectral arc length); non-positive, less negative = smoother. |
| `motion_entropy` | normalised (0–1) Shannon entropy of the QoM distribution. |
| `dominant_freq` | the largest bin of the whole recording's spectrum (Hz); usually near the bottom of the band, and a periodicity only when `motion_levels()` has a level there. |
| `spectral_centroid` | the centre of mass (Hz) of the motion spectrum. |

```python
md = mv.motiondescriptors()
print(md.data['motion_smoothness'], md.data['motion_entropy'])
md.show()
```

The spectral descriptors use a Hann window (`window='none'` for rectangular) and search a motion band (`fmin`/`fmax`, default 0.2–10 Hz) so slow drift near 0 Hz does not masquerade as the dominant motion periodicity. Motion has more power the slower it is, so the largest bin still tends to lie near `fmin`: 21.0 per minute for the dancer and 13.5 for the pianist, where signals with the same broad spectrum and no order put theirs below 30 per minute in 97% and 94% of cases. For periodicities, use `motion_levels()`.

## Motion vectors

`motionvectors()` draws the motion vectors carried by inter-frame codecs via FFmpeg's `codecview` filter (returns `MgVideo`); `motionvectordata()` reads the same vectors as numbers, and `motionvectoroverview()` renders every vector view on one sheet from a single decode.

```python
mvecs = mv.motionvectors()
mvecs.show()
```

!!! note
    Only H.264 and MPEG-4 Part 2 export vectors. HEVC, VP9, and intra-only formats (e.g. MJPEG `.avi`) return none; convert to H.264 first. Reading vectors as data needs `pip install musicalgestures[motionvectors]`.

## Eulerian Video Magnification

`eulerian()` amplifies subtle changes (returns `MgVideo`). `mode='color'` targets colour changes such as pulse or breathing; `mode='motion'` targets small movements. `freq_low`/`freq_high` set the temporal band in Hz, `amplification` the gain, `levels` the pyramid depth.

```python
evm = mv.eulerian(mode='color', freq_low=0.83, freq_high=1.0, amplification=50)
evm = mv.eulerian(mode='motion', freq_low=0.4, freq_high=3.0, amplification=20)
evm.show()
```

## Sonomotiongram

`sonomotiongram()` treats the motiongram as a magnitude spectrogram and resynthesises it to audio via an inverse STFT (Griffin–Lim). It returns an [`MgAudio`](audio-analysis.md); the rendered WAV is at `.filename`.

```python
son = mv.sonomotiongram(sonogram='vertical')   # or 'horizontal'
son.spectrogram().show()
```

## Videograms

Videograms apply the motiongram collapsing to the source frames directly, showing the full scene content over time rather than motion only (returns `MgList[MgImage, MgImage]`).

```python
videograms = mv.videograms()
videograms.show(key='horizontal')
```

## Self-Similarity Matrix (SSM)

`ssm()` compares each column or row of a motiongram or videogram against all others, revealing periodic structure. `combine=True` folds both axes of motion into a single `MgImage`; otherwise an `MgList` of two matrices is returned.

```python
motionssm = mv.ssm(features='motiongrams', cmap='viridis', norm=2)
combined = mv.ssm(features='motiongrams', combine=True)
combined.show()
videossm = mv.ssm(features='videograms')
```

![Combined motion self-similarity matrix of the dance example](../images/examples/ssm.png)
*Combined motion SSM: both axes of motion in a single matrix.*

## Background subtraction

`subtract()` removes a static background from each frame (returns `MgVideo`). With no background image it computes the frame average automatically; `mg.MgVideo(...).plate()` renders the empty room as a median instead.

```python
subtraction = mv.subtract()
subtraction = mv.subtract(bg_img='/path/to/background.png', curves=0.3)
subtraction.show()
```

## Grid preview

`grid()` assembles evenly-spaced frames into a single image (returns `MgImage`; `return_array=True` gives a NumPy array).

```python
grid = mv.grid(height=300, rows=3, columns=3)
grid.show()
```

## History video

`history()` overlays the last `history_length` frames onto each frame (returns `MgVideo`). Applied to a motion video it emphasises motion traces.

```python
history = mv.history(history_length=20)
motionhistory = mv.motionvideo().history()
mv.show(key='motionhistory')
```

## Blend

`blend()` composites all frames into a single image (returns `MgImage`); `average()` is the `component_mode='average'` alias. A blend of a motion video shows where motion was concentrated.

```python
average = mv.average()
lighten = mv.blend(component_mode='lighten')
motion_average = mv.motionvideo().blend(component_mode='average')
```

## Pose estimation

`pose()` runs skeleton estimation on each frame (returns `MgVideo`). The full tutorial is on the [Pose Tracking](pose-tracking.md) page and in [chapter 10 of the wiki](https://github.com/fourMs/MGT-python/wiki/10-%E2%80%90-Pose-and-Motion-Capture); complete signatures in the [pose reference](../musicalgestures/_pose.md).

```python
pose = mv.pose()                                # MediaPipe (default): 33 landmarks, fast on CPU
pose = mv.pose(model='coco', device='cpu', downsampling_factor=4)   # OpenPose, multi-person
pose = mv.pose(style='markers', overlay=False, background='white')  # print-friendly render
pose = mv.pose(marker_history=10)               # motion trail behind each marker
pose.show()
```

Key parameters: `model` (`'mediapipe'` default; `'body_25'`/`'coco'`/`'mpi'` need ~200 MB Caffe downloads and are slow without CUDA), `style` (`'both'`/`'markers'`/`'skeleton'`), `overlay`, `background` (`'black'`/`'white'`), `device` (`'cpu'`/`'gpu'`; OpenPose without CUDA falls back), `threshold` (keypoint confidence, 0–1), `data_format` (`'csv'`/`'tsv'`/`'txt'`/`'c3d'`, combinable), and `use_cache` (re-render a different style without re-running inference). Two summary images are attached to the result—`pv.average_pose` and `pv.trajectories`—plus a per-marker stats CSV; `trajectory_background` (`'black'`/`'white'`/`'transparent'`) and `trajectory_labels=True` control the trajectories render.

Derived pose plots reuse cached keypoints (or run `pose()` first, forwarding pose kwargs):

```python
mv.pose_waterfall(style='skeleton', n_samples=60).show()   # (x, time, y) waterfall (MgFigure)
mv.pose_segments(n_bins=24).show()      # per-segment circular (rose) statistics + CSV
mv.pose_center().show()                 # centre on the global centroid (mccenter port)
mv.pose_distance().show()               # cumulative distance travelled per marker (mccumdist port)
```

!!! tip "GPU acceleration"
    `pose(model='mediapipe', device='gpu')` works with the standard pip OpenCV. The OpenCV-based methods (`flow.dense(use_gpu=True)`, `blur_faces(use_gpu=True)`, OpenPose `device='gpu'`) need OpenCV built with CUDA; check with `mg.cuda_build_available()`.

## Audio–motion analysis

Reports comparing a performer's sound with their movement have their own page: [Audio–Video Analysis](audio-video.md).

```python
mv.tempo_similarity().show()      # audio tempo vs motion tempo
mv.phase_synchrony().show()       # phase-locking value (PLV)
mv.structure_comparison().show()  # audio SSM vs video SSM + difference
mv.motion_audio_coupling().show()   # which body parts track the music
mv.dynamics_coupling().show()     # audio RMS level vs quantity of motion
```

## Optical flow

Sparse flow tracks salient feature points; dense flow estimates motion at every pixel, hue coding direction. Both return `MgVideo`. `velocity=True` on dense flow returns an `MgFigure` with per-frame speed instead (`distance`/`angle_of_view` calibrate to metres).

```python
mv.flow.sparse().show()
mv.flow.dense(use_gpu=True).show()          # CUDA with CPU fallback
velocity = mv.flow.dense(velocity=True)
xvel = velocity.data['xvel']
```

![Dense optical flow of the dance example](../images/examples/flow_dense.gif)
*Dense optical flow: hue encodes direction, brightness encodes speed.*

## Face anonymisation

`blur_faces()` detects faces in every frame and applies a blur, black rectangle, or image mask (returns `MgVideo`). `draw_heatmap=True` renders a heatmap of detection centroids instead.

```python
blur = mv.blur_faces(save_data=True, data_format='csv')
mv.blur_faces(mask='image', mask_image='/path/to/mask.jpg')
heatmap = mv.blur_faces(draw_heatmap=True, neighbours=128, resolution=500, save_data=False)
```

## Warp audio–motion beats

`warp_audiomotion_beats()` aligns the motion beats (Davis's visual beats, from directograms) with audio beats to create a re-timed video (returns `MgVideo`). Its building blocks are available directly: `directograms()` factors motion magnitude into angular bins over time, like a spectrogram with angles replacing frequencies, and `impacts()` derives visual onset envelopes from directogram deceleration. Both return `MgFigure`.

```python
warp = mv.warp_audiomotion_beats('/path/to/audio.wav')
directograms = mv.directograms()    # data in .data['directogram']
impacts = mv.impacts(detection=True, local_mean=0.1, local_maxima=0.15)
```

## 360 video: anglegram and AEM overlay

`Mg360Video` adds directional analyses for equirectangular 360 video; the projection is auto-detected. The anglegram is a time × azimuth heat map of visual motion, and `aem_overlay()` draws an Audio Energy Map (a `time`/`azimuth`/`energy` CSV/TSV, e.g. from ambiscape) over it or on the video. [Chapter 15 of the wiki](https://github.com/fourMs/MGT-python/wiki/15-%E2%80%90-360-Video-Anglegrams-and-AEM) is the full walkthrough.

```python
v = mg.Mg360Video('walkaround.mp4')
ag = v.anglegram()                           # MgFigure; .data['anglegram'], .data['azimuth']
v.aem_overlay('aem.tsv', on='anglegram')     # audio energy in colour over the anglegram
v.aem_overlay('aem.tsv', on='video')         # translucent heat strip on the video
front = v.view(yaw=0, h_fov=90, v_fov=60)    # rectilinear crop as a regular MgVideo
```

![Anglegram with AEM overlay](../images/examples/anglegram_aem.png)
*Visual motion in grey, audio energy in colour, on shared time and azimuth axes.*

The anglegram's azimuth axis defaults to the ambisonic convention (+90° = left), matching ambiscape's audio anglegram; pass `azimuth_convention='image'` to follow image x instead.

## Further

Course chapters on the wiki:

- [Chapter 4: Video-based Processes](https://github.com/fourMs/MGT-python/wiki/4-%E2%80%90-Video%E2%80%90based-Processes)
- [Chapter 5: The Effects of Filtering](https://github.com/fourMs/MGT-python/wiki/5-%E2%80%90-The-Effects-of-Filtering)
- [Chapter 10: Pose and Motion Capture](https://github.com/fourMs/MGT-python/wiki/10-%E2%80%90-Pose-and-Motion-Capture)
- [Chapter 15: 360 Video Anglegrams and AEM](https://github.com/fourMs/MGT-python/wiki/15-%E2%80%90-360-Video-Anglegrams-and-AEM)

API reference:

- [_motionvideo](../musicalgestures/_motionvideo.md), [_filter](../musicalgestures/_filter.md), [_heatmap](../musicalgestures/_heatmap.md), [_spacetime](../musicalgestures/_spacetime.md), [_multishot](../musicalgestures/_multishot.md)
- [_motiontempo](../musicalgestures/_motiontempo.md), [_motiondescriptors](../musicalgestures/_motiondescriptors.md), [_motionvectors](../musicalgestures/_motionvectors.md), [_eulerian](../musicalgestures/_eulerian.md)
- [_sonification](../musicalgestures/_sonification.md), [_videograms](../musicalgestures/_videograms.md), [_ssm](../musicalgestures/_ssm.md), [_subtract](../musicalgestures/_subtract.md), [_grid](../musicalgestures/_grid.md), [_history](../musicalgestures/_history.md), [_blend](../musicalgestures/_blend.md)
- [_pose](../musicalgestures/_pose.md), [_flow](../musicalgestures/_flow.md), [_blurfaces](../musicalgestures/_blurfaces.md), [_warp](../musicalgestures/_warp.md), [_directograms](../musicalgestures/_directograms.md), [_impacts](../musicalgestures/_impacts.md)
- [_360video](../musicalgestures/_360video.md), [_anglegram](../musicalgestures/_anglegram.md)


## A fan of moments through a recording

```python
fan, room = mg.multishot('take.mp4', n_bodies=20, n_candidates=20, select='even', colorize=True,
                         opacity=0.3, background='average', allow_edge=True)
mg.contact_sheet(['take.mp4'] * 20, at=list(np.linspace(60, 900, 20)), columns=4,
                 labels=[f'{t:.0f} s' for t in np.linspace(60, 900, 20)])
```

Twenty evenly spaced moments, each body masked, tinted by time and laid at 30% opacity on the
average image, show how posture and the angle of an instrument change across a recording; the
contact sheet shows the same moments plainly, with their times. `allow_edge=True` keeps a
performer whom the frame cuts.
