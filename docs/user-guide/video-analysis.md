# Video Analysis

The `MgVideo` analysis methods are listed here with what they return, one snippet per method and
the parameters that matter. A method writes its output files beside the source video and returns a
result object, which can be used directly or passed to further methods. What the
pictures show and when to use which is taught in [chapter 4 of the wiki](https://github.com/fourMs/MGT-python/wiki/04-%E2%80%90-Video%E2%80%90based-Processes), with the filter
threshold in pictures in [chapter 5](https://github.com/fourMs/MGT-python/wiki/05-%E2%80%90-The-Effects-of-Filtering).

```python
import musicalgestures as mg

mv = mg.MgVideo('/path/to/video.avi')
mv = mg.MgVideo(mg.examples.dance)   # or the dance video that ships with the package
```

## Choosing a method

| Method | Returns | Use it for… |
|---|---|---|
| `motion()` | `MgVideo` | a motion video, both motiongrams, a motion plot and per-frame data in one call |
| `motionvideo()`, `motiondata()`, `motionplots()` | `MgVideo`, path, `MgImage` | one of those outputs alone |
| `motionscore()` | `float` | the average VMAF motion score |
| `motiongrams()` | `MgList` | how motion (frame differences) is distributed in space over time |
| `videograms()` | `MgList` | how the raw pixel intensity (the whole scene, not motion) is distributed in space over time |
| `ssm()` on `MgVideo` | `MgList` or `MgImage` | self-similarity from visual features (`features='motiongrams'`/`'videograms'`) |
| `ssm()` on `MgAudio` | `MgList` or `MgImage` | self-similarity from audio features (`features='spectrogram'`/`'chromagram'`/`'tempogram'`) |
| `average()` | `MgImage` | a long-exposure mean of all frames; an alias for `blend(component_mode='average')` |
| `blend()` | `MgImage` | all frames composited with a chosen mode (`'average'`, `'lighten'`, `'darken'`, …) |
| `heatmap()`, `motion().average()` | `MgImage` | a motion-density image: where and how much motion happened (order-independent) |
| `motionhistory()` | `MgImage` | a Motion History Image: when motion last happened (recency; order-dependent) |
| `history()` | `MgVideo` | a video where each frame carries a trail of past frames |
| `time_composite()` | `MgFigure` | one image of where motion was, coloured by when (spatial) |
| `activity_raster()` | `MgFigure` | when each person or body region was active, one row each (temporal) |
| `folded()` | `MgFigure` | whether motion repeats: the signal stacked with one period per row (temporal) |
| `slitscan()` | `MgFigure` | one pixel line of every frame over time, sharp and in colour (spatial-temporal) |
| `silhouette_waterfall()` | `MgFigure` | the silhouette profile cascading over a time axis (no pose needed) |
| `silhouette_panels()` | `MgImage` | the person as a silhouette in a row of panels at regular intervals, with what they hold |
| `spacetime_volume()` | `MgFigure` | a 3D `(x, y, t)` silhouette point cloud |
| `plate()` | `MgImage` | the empty room, as a median over frames sampled across the recording |
| `multishot()` | `MgImage` | chronophotography: many moments in one picture; `stroboscope()` is a deprecated alias, removed at 2.0 |
| `typical_frame()`, `draw_typical()` | dict, RGB array | the medoid frame of a stretch with the body's and the motion's occupancy ([`_frameaverage`](../musicalgestures/_frameaverage.md)) |
| `subtract()` | `MgVideo` | background subtraction |
| `grid()` | `MgImage` | evenly spaced frames in one image |
| `motiontempo()` | `MgFigure` | one motion tempo: the level strongest in most windows of the beat range |
| `motion_levels()` / `motion_tempogram()` | dict / `MgFigure` | every periodicity in the motion at once, from a repeated passage to the hands, and its picture over time |
| `motiondescriptors()` | `MgFigure` | scalar summaries of how something moves: motion energy, smoothness (SPARC), entropy, spectral descriptors |
| `motionvectors()` | `MgVideo` | the codec's motion vectors drawn as arrows |
| `motionvectordata()` | `MgMotionVectorData` | the same vectors as numbers, one row per frame |
| `motionvectoroverview()` | `MgFigure` | every motion-vector view on one sheet, from a single decode |
| `motionvectorhistory()` | `MgImage` | where motion went, coloured by direction |
| `motionvectorgrams()` | `MgList` | motiongrams from the vectors |
| `motionvectorwaterfall()` | `MgFigure` | motion profiles cascading through time |
| `motionscape()` | `MgFigure` | quantity of motion at every timescale at once, as a triangle after Craig Sapp's keyscapes |
| `eulerian()` | `MgVideo` | subtle colour or motion changes amplified |
| `sonomotiongram()` | `MgAudio` | the motiongram as sound |
| `flow.sparse()`, `flow.dense()` | `MgVideo` | optical flow |
| `blur_faces()` | `MgVideo` | faces anonymised |
| `warp_audiomotion_beats()` | `MgVideo` | a video re-timed so that motion beats fall on audio beats |
| `directograms()` | `MgFigure` | a histogram of motion direction over time |
| `impacts()` | `MgFigure` | visual onset envelopes |
| `pose()` and the pose plots | `MgVideo`, `MgFigure` | skeletons; see [Pose Tracking](pose-tracking.md) |
| `tempo_similarity()` and the other audio–motion reports | `MgFigure` | sound against motion; see [Audio–Video Analysis](audio-video.md) |
| audio `tempo()` / `tempogram()` | `MgFigure` | the audio tempo or rhythmic periodicity; see [Audio Analysis](audio-analysis.md) |

## Where, when, or both

A picture of motion answers one of three questions. [Chapter 4 of the wiki](https://github.com/fourMs/MGT-python/wiki/04-%E2%80%90-Video%E2%80%90based-Processes#where-when-or-both) explains the pictures.

| Question | Pictures | What they leave out |
|---|---|---|
| Spatial: where in the frame was the motion? | `heatmap()`, `motionhistory()`, `time_composite()` | the course of events; `time_composite()` keeps it as colour |
| Temporal: when was there motion, and does it repeat? | `motion()` plots, `activity_raster()`, `folded()`, `motiontempo()` | where in the frame it was |
| Spatial-temporal: where along one axis, at each moment? | `motiongrams()`, `videograms()`, `slitscan()` | the other spatial axis |

```python
mv.time_composite()                        # spatial: where, coloured by when (MgFigure)
mv.activity_raster()                       # temporal: body regions over time (MgFigure)
mv.folded(period=21.3)                     # temporal: one period per row (MgFigure)
mv.slitscan(axis='x', position='motion')   # spatial-temporal: one pixel column over time (MgFigure)
```

![Time-coloured composite of the dance example](../images/examples/dancer_time_composite.png)
*`time_composite()`: every pixel that moved, in the colour of the moment it moved most.*

`combine='latest'` lets the last moment win, and `mask=` restricts it to one tracked person. See [`_spacetime`](../musicalgestures/_spacetime.md).

![Activity raster of the dance example](../images/examples/dancer_activity_raster.png)
*`activity_raster()`: one row per body region, each scaled to its own range; grey is missing.*

Pass a `MaskTrack` as `track` for one row per person. `scale='shared'` compares amounts across rows. See [`_raster`](../musicalgestures/_raster.md).

![Folded view of the dance example](../images/examples/dancer_folded.png)
*`folded(period=21.3)`: the dancer's quantity of motion, one time through the music per row.*

Give `period` in seconds, or leave it out to have it estimated (`search='tempo'` for a steady pulse, `search='slow'` for a passage that comes round again); with no clear period, an error says so. See [`_fold`](../musicalgestures/_fold.md).

![Slit-scan of the dance example](../images/examples/dancer_slitscan.png)
*`slitscan(axis='x', position='motion')`: one pixel column of every frame, side by side.*

`position=` takes a pixel or `'motion'`; `follow=` keeps the line on a tracked point. See [`_videograms`](../musicalgestures/_videograms.md).

All four read the video in one pass with constant memory.

## AVI conversion (`convert`)

Most methods stream frames through FFmpeg and run on any container, MP4 included. The OpenCV-decoded methods—`flow.dense()`/`flow.sparse()`, `directograms()`, `impacts()`, `history_cv2()`—first convert the input to an all-intra MJPEG `.avi` (cached as `self.as_avi`) for frame-accurate decoding. Pass `convert=False` to skip that when the MP4 decodes reliably. `pose()` defaults to `convert=None` (auto): MediaPipe reads the source directly, the OpenPose backends convert. Outputs keep the source container.

```python
mv = mg.MgVideo('clip.mp4')
mv.flow.dense(convert=False)
```

## Threshold and filter parameters

Many methods accept `threshold` and `filtertype`:

- `threshold` (float, 0–1): pixels with a change below this fraction of 255 are set to zero. The default is `0.05`. Higher values remove more background noise but may lose subtle motion.
- `filtertype` (str): `'Regular'` (default) thresholds and median-filters; `'Binary'` binarises the output; `'Blob'` applies erosion instead.

Pictures of each setting are in [chapter 5 of the wiki](https://github.com/fourMs/MGT-python/wiki/05-%E2%80%90-The-Effects-of-Filtering), and the exact semantics in the [filter reference](../musicalgestures/_filter.md).

![Frame differences where the room is empty and where the dancer is, the gate measured from the empty room, and one frame difference before and after the gate](../images/examples/dancer_noise_floor.png)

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

On long recordings, `mv.motion(motion_analysis='qom', save_motiongrams=False)` is about 4× faster than the defaults; [chapter 4 of the wiki](https://github.com/fourMs/MGT-python/wiki/04-%E2%80%90-Video%E2%80%90based-Processes#long-recordings) has the timings.

## Motiongrams

```python
motiongrams = mv.motiongrams()        # returns MgList[MgImage, MgImage]
motiongrams[0].show()                 # x-motiongram (…_mgv.png)
motiongrams[1].show()                 # y-motiongram (…_mgh.png)
motiongrams.show(key='horizontal')    # the y-motiongram, the picture with time running right
mv.show(key='vertical')               # the x-motiongram, from the source MgVideo
```

The x-motiongram keeps horizontal position and shows sideways travel; the y-motiongram keeps
vertical position and shows up-and-down motion. [Motiongram names](../concepts.md#motiongram-names)
gives the shapes, file suffixes and `show()` keys of both.

![x-motiongram of the dance example](../images/examples/motiongram_v.png)
*x-motiongram: horizontal position across, time running downward, so sideways travel draws a slant.*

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

Silhouettes come from MediaPipe selfie segmentation when it is installed, else from background subtraction (`method='auto'|'mediapipe'|'bgsub'`); `threshold`, `kernel_size` and `keep_largest=True` clean them. [Chapter 4 of the wiki](https://github.com/fourMs/MGT-python/wiki/04-%E2%80%90-Video%E2%80%90based-Processes#cleaner-silhouettes) explains the pictures.

```python
mv.multishot(n_bodies=6).show()      # chronophotography (MgImage); stroboscope() is a deprecated alias
mv.silhouette_waterfall(n_samples=40, axis='horizontal').show()   # MgFigure; axes=False for a clean render
mv.silhouette_panels(n_panels=12).show()                          # a plate of silhouette panels (MgImage)
mv.spacetime_volume(n_samples=50).show()                          # 3D (x, y, t) point cloud (MgFigure)
mv.motionhistory().show()            # Motion History Image (MgImage); no silhouette needed
```

![Multishot chronophotograph of the dance example](../images/examples/dancer_multishot.png)
*Multishot: several moments of the recording composited into one picture.*

`silhouette_panels()` takes the instants as `n_panels`, as `start` and `step` in seconds, or as `times`; `landmarks` adds a stick figure, and `held=True` (the default) includes what the person holds. Empty panels are counted in the returned image's `data`. The assumptions behind `held` are in [chapter 4 of the wiki](https://github.com/fourMs/MGT-python/wiki/04-%E2%80%90-Video%E2%80%90based-Processes#silhouette-panels) and on [`_spacetime`](../musicalgestures/_spacetime.md).

![Silhouette panels of the dance example](../images/examples/dancer_silhouette_panels.png)
*Silhouette panels: eight instants under one crop, with the pose drawn on top.*

`motionhistory()` takes `decay` (trail length as a fraction of the clip), `threshold`, `blur` and `normalize` (default `False`). Density against recency is explained in [chapter 4 of the wiki](https://github.com/fourMs/MGT-python/wiki/04-%E2%80%90-Video%E2%80%90based-Processes#one-image-from-a-whole-clip-density-and-recency).

## Many moments in one picture

```python
fan, room = mg.multishot('take.mp4', n_bodies=20, n_candidates=20, select='even', colorize=True,
                         opacity=0.3, background='average', allow_edge=True)
mg.contact_sheet(['take.mp4'] * 20, at=list(np.linspace(60, 900, 20)), columns=4,
                 labels=[f'{t:.0f} s' for t in np.linspace(60, 900, 20)])
```

Twenty evenly spaced moments at 30% opacity over the average image, and the same moments as a
contact sheet; `allow_edge=True` keeps a performer whom the frame cuts. [Chapter 4 of the
wiki](https://github.com/fourMs/MGT-python/wiki/04-%E2%80%90-Video%E2%80%90based-Processes#many-moments-in-one-picture) explains the picture. See [`_multishot`](../musicalgestures/_multishot.md)
and [`_contactsheet`](../musicalgestures/_contactsheet.md).

![Multishot of the dance example, evenly sampled](../images/examples/stroboscope.png)

## Motion tempo

`motiontempo()` estimates the motion tempo from the quantity-of-motion signal, in windows, and reports it in Hz and BPM with its spread and its course over time (returns `MgFigure`). Restrict the search band with `fmin`/`fmax` (Hz).

```python
mt = mv.motiontempo()
print(mt.data['tempo_bpm'], mt.data['tempo_quartiles'])     # NaN when there is no tempo
print(mt.data['tempo_times'], mt.data['tempo_curve'])       # the tempo per window
print(mt.data['frame_locked'])                              # the encoder's rhythm that was removed
mt.show()
```

A tempo is reported when half of the 12 s windows agree with their median to within 8%; raise `min_share` for a stricter test. When they do not agree, `tempo_bpm` is NaN and a warning gives the reason. `clean=False` skips the removal of the encoder's keyframe rhythm. Why the windows, the threshold and the cleaning are as they are, with the two example videos as cases, is in [chapter 11 of the wiki](https://github.com/fourMs/MGT-python/wiki/11-%E2%80%90-Pulse,-Cycles-and-Alignment#pulse-in-a-video-motion-tempo-and-levels). See [`_motiontempo`](../musicalgestures/_motiontempo.md).

![Motion tempo of the dance example](../images/examples/motiontempo.png)

### Several levels at once

`motion_levels()` lists every periodicity in the motion, from tens of seconds down to eight per second, each with its period, strength against chance, presence, a frame-lattice flag and its metrical family. `motion_tempogram()` draws them over time with the sound's tempogram beneath.

```python
levels = mv.motion_levels()                       # compared with the recording's sound
for level in levels['levels']:
    print(level['rate'], level['presence'], level['significant'], level['supported'], level['ratio'])
mv.motion_tempogram().show()
```

![Motion tempogram of the pianist](../images/examples/pianist_motion_tempogram.png)
*`motion_tempogram()` on the pianist: a beat near 113 per minute and levels at twice and three times it, in motion and sound.*

See [`_levels`](../musicalgestures/_levels.md).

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

The spectral descriptors use a Hann window (`window='none'` for rectangular) and search a motion band (`fmin`/`fmax`, default 0.2–10 Hz). Motion has more power the slower it is, so the largest bin tends to lie near `fmin`. For periodicities, use `motion_levels()`.

![Motion descriptors of the dance example](../images/examples/motiondescriptors.png)

## Motion vectors

`motionvectors()` draws the motion vectors carried by inter-frame codecs via FFmpeg's `codecview` filter (returns `MgVideo`). `motionvectordata()` reads the same vectors as numbers, and `motionvectoroverview()` renders every vector view on one sheet from a single decode.

```python
mvecs = mv.motionvectors()
mvecs.show()
```

!!! note
    Only H.264 and MPEG-4 Part 2 export vectors. HEVC, VP9, and intra-only formats (e.g. MJPEG `.avi`) return none; convert to H.264 first. Reading vectors as data needs `pip install musicalgestures[motionvectors]`.

![Motion vectors on the dance example](../images/examples/motionvectors.gif)

## Eulerian Video Magnification

`eulerian()` amplifies subtle changes (returns `MgVideo`). `mode='color'` targets colour changes such as pulse or breathing; `mode='motion'` targets small motion. `freq_low`/`freq_high` set the temporal band in Hz, `amplification` the gain, `levels` the pyramid depth.

```python
evm = mv.eulerian(mode='color', freq_low=0.83, freq_high=1.0, amplification=50)
evm = mv.eulerian(mode='motion', freq_low=0.4, freq_high=3.0, amplification=20)
evm.show()
```

![Eulerian magnification of the dance example](../images/examples/eulerian.gif)

## Sonomotiongram

`sonomotiongram()` returns an [`MgAudio`](audio-analysis.md), with the rendered WAV at `.filename`; [Audio–Video Analysis](audio-video.md#sonification-motion-sound) explains it.

```python
son = mv.sonomotiongram(sonogram='vertical')   # the y-motiongram; 'horizontal' for the x-motiongram
son.spectrogram().show()
```

## Videograms

Videograms apply the motiongram collapsing to the source frames directly, showing the full scene content over time, not only the motion (returns `MgList[MgImage, MgImage]`).

```python
videograms = mv.videograms()
videograms.show(key='horizontal')
```

![Vertical videogram of the dance example](../images/examples/videogram_v.png)

## Self-Similarity Matrix (SSM)

`ssm()` compares each column or row of a motiongram or videogram against all others, revealing periodic structure. `combine=True` folds both axes of motion into a single `MgImage`. Otherwise, an `MgList` of two matrices is returned.

```python
motionssm = mv.ssm(features='motiongrams', cmap='viridis', norm=2)
combined = mv.ssm(features='motiongrams', combine=True)
combined.show()
videossm = mv.ssm(features='videograms')
```

![Combined motion self-similarity matrix of the dance example](../images/examples/ssm.png)
*Combined motion SSM: both axes of motion in a single matrix.*

## Background subtraction

`subtract()` removes a static background from each frame (returns `MgVideo`). With no background image it computes the frame average automatically, and `mg.MgVideo(...).plate()` renders the empty room as a median.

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

![Grid of frames sampled from the bundled dancer example](../images/examples/grid.png)

## History video

`history()` overlays the last `history_length` frames onto each frame (returns `MgVideo`). Applied to a motion video it emphasises motion traces.

```python
history = mv.history(history_length=20)
motionhistory = mv.motionvideo().history()
mv.show(key='motionhistory')
```

![History video of the dance example](../images/examples/history.gif)

## Blend

`blend()` composites all frames into a single image (returns `MgImage`); `average()` is the `component_mode='average'` alias. A blend of a motion video shows where motion was concentrated.

```python
average = mv.average()
lighten = mv.blend(component_mode='lighten')
motion_average = mv.motionvideo().blend(component_mode='average')
```

![Six seconds of the dancer blended into one image: the average, the lightest value, and the average of the motion video](../images/examples/dancer_blend.png)

## Pose estimation

`pose()` runs skeleton estimation frame by frame and returns an `MgVideo`. Its parameters and
the plots derived from it are on [Pose Tracking](pose-tracking.md#pose-extraction).

```python
pose = mv.pose()
pose.show()
```

![MediaPipe landmarks on the dance example](../images/examples/pose_landmarks.gif)

## Audio–motion analysis

Reports comparing a performer's sound with their motion have their own page: [Audio–Video Analysis](audio-video.md).

```python
mv.tempo_similarity().show()      # audio tempo vs motion tempo
mv.phase_synchrony().show()       # phase-locking value (PLV)
mv.structure_comparison().show()  # audio SSM vs video SSM + difference
mv.motion_audio_coupling().show()   # which body parts track the music
mv.dynamics_coupling().show()     # audio RMS level vs quantity of motion
```

## Optical flow

Sparse flow tracks salient feature points with the Lucas–Kanade method (Lucas & Kanade, 1981). Dense flow estimates motion at every pixel with Farnebäck's polynomial expansion (Farnebäck, 2003), hue coding direction. Both return `MgVideo`. With `velocity=True`, dense flow returns an `MgFigure` with per-frame speed (`distance`/`angle_of_view` calibrate to metres).

```python
mv.flow.sparse().show()
mv.flow.dense(use_gpu=True).show()          # CUDA with CPU fallback
velocity = mv.flow.dense(velocity=True)
xvel = velocity.data['xvel']
```

![Dense optical flow of the dance example](../images/examples/flow_dense.gif)
*Dense optical flow: hue encodes direction, brightness encodes speed.*

## Face anonymisation

`blur_faces()` detects faces in every frame and applies a blur, black rectangle, or image mask (returns `MgVideo`). `draw_heatmap=True` renders a heatmap of detection centroids.

```python
blur = mv.blur_faces(save_data=True, data_format='csv')
mv.blur_faces(mask='image', mask_image='/path/to/mask.jpg')
heatmap = mv.blur_faces(draw_heatmap=True, neighbours=128, resolution=500, save_data=False)
```

![A face blurred in the pianist example](../images/blur_faces.gif)

## Warp audio–motion beats

`warp_audiomotion_beats()` is explained on [Audio–Video Analysis](audio-video.md#beat-aligned-video-warp). Its building blocks are available directly: `directograms()` factors the motion magnitude of dense flow (Farnebäck, 2003) into angular bins over time, like a spectrogram with angles replacing frequencies, and `impacts()` derives visual onset envelopes from directogram deceleration. Both return `MgFigure`.

```python
warp = mv.warp_audiomotion_beats('/path/to/audio.wav')
directograms = mv.directograms()    # data in .data['directogram']
impacts = mv.impacts(detection=True, local_mean=0.1, local_maxima=0.15)
```

![The warp curve that maps the video's motion beats onto the audio's beats](../images/warp_curve.png)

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

The anglegram's azimuth axis defaults to the ambisonic convention (+90° = left), matching ambiscape's audio anglegram. Pass `azimuth_convention='image'` to follow image x instead.

## Further

Course chapters on the wiki:

- [Chapter 4: Video-based Processes](https://github.com/fourMs/MGT-python/wiki/04-%E2%80%90-Video%E2%80%90based-Processes)
- [Chapter 11: Pulse, Cycles and Alignment](https://github.com/fourMs/MGT-python/wiki/11-%E2%80%90-Pulse,-Cycles-and-Alignment#pulse-in-a-video-motion-tempo-and-levels): motion tempo and levels
- [Chapter 5: The Effects of Filtering](https://github.com/fourMs/MGT-python/wiki/05-%E2%80%90-The-Effects-of-Filtering)
- [Chapter 10: Pose and Motion Capture](https://github.com/fourMs/MGT-python/wiki/10-%E2%80%90-Pose-and-Motion-Capture)
- [Chapter 15: 360 Video Anglegrams and AEM](https://github.com/fourMs/MGT-python/wiki/15-%E2%80%90-360-Video-Anglegrams-and-AEM)

API reference:

- [_motionvideo](../musicalgestures/_motionvideo.md), [_filter](../musicalgestures/_filter.md), [_heatmap](../musicalgestures/_heatmap.md), [_spacetime](../musicalgestures/_spacetime.md), [_multishot](../musicalgestures/_multishot.md)
- [_motiontempo](../musicalgestures/_motiontempo.md), [_motiondescriptors](../musicalgestures/_motiondescriptors.md), [_motionvectors](../musicalgestures/_motionvectors.md), [_eulerian](../musicalgestures/_eulerian.md)
- [_sonification](../musicalgestures/_sonification.md), [_videograms](../musicalgestures/_videograms.md), [_ssm](../musicalgestures/_ssm.md), [_subtract](../musicalgestures/_subtract.md), [_grid](../musicalgestures/_grid.md), [_history](../musicalgestures/_history.md), [_blend](../musicalgestures/_blend.md)
- [_flow](../musicalgestures/_flow.md), [_blurfaces](../musicalgestures/_blurfaces.md), [_warp](../musicalgestures/_warp.md), [_directograms](../musicalgestures/_directograms.md), [_impacts](../musicalgestures/_impacts.md)
- [_360video](../musicalgestures/_360video.md), [_anglegram](../musicalgestures/_anglegram.md)

## References

- Bobick, A. F., & Davis, J. W. (2001). The recognition of human movement using temporal templates. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 23(3), 257–267.
- Davis, A., & Agrawala, M. (2018). Visual rhythm and beat. *ACM Transactions on Graphics*, 37(4), 1–11. https://doi.org/10.1145/3197517.3201371
- Farnebäck, G. (2003). Two-Frame Motion Estimation Based on Polynomial Expansion. In J. Bigun & T. Gustavsson (Eds.), *Image Analysis* (Vol. 2749, pp. 363–370). Springer Berlin Heidelberg. https://doi.org/10.1007/3-540-45103-X_50
- Jensenius, A. R. (2006). Using motiongrams in the study of musical gestures. *Proceedings of the International Conference on New Interfaces for Musical Expression*, 499–502. https://www.duo.uio.no/handle/10852/26923
- Jensenius, A. R. (2013). Some video abstraction techniques for displaying body movement in analysis and performance. *Leonardo*, 46(1), 53–60. https://doi.org/10.1162/LEON_a_00485
- Lucas, B. D., & Kanade, T. (1981). An iterative image registration technique with an application to stereo vision. *Proceedings of the 7th International Joint Conference on Artificial Intelligence (ICJAI), August 24-28, Vancouver, British Columbia*, 674–679.
- Wu, H.-Y., Rubinstein, M., Shih, E., Guttag, J. V., Durand, F., & Freeman, W. T. (2012). Eulerian video magnification for revealing subtle changes in the world. *ACM Trans. Graph.*, 31(4), 65. http://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.412.9637&rep=rep1&type=pdf
