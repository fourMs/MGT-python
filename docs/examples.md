# Examples

This page gives working examples for common tasks, each run on the example videos that
come with the toolbox. The [Quick Start](quickstart.md) is the shorter first read; the
[Gallery](gallery.md) indexes every picture by what it looks like.

## The two example videos

Two recordings ship with the package and are used throughout the documentation. They stand
for the material the toolbox is made for, and they differ in the ways that matter for a
temporal analysis, so it helps to know what each one is before reading a result from it.

**`mg.examples.dance` (`dancer.avi`, 63 s).** A dancer moves fluently to musical sound that
has no pulse. The motion has no tempo, and no level in the beat range. The only repetition is
in the music: the same music comes three times, so there is one slow period near a third of
the length, about 21 s, plain in the sound's loudness. The motion follows it only weakly: its
strongest repetition lies at the same period, but no more strongly than a signal of its length
and smoothness repeats by chance. A tempo analysis of this video should return no tempo, and a
function that returns one is reporting something else, such as the keyframe interval of the
file.

**`mg.examples.pianist` (`pianist.avi`, 98 s).** A pianist plays a fast piece in 3/4, in
phrases. It is a recording with several simultaneous levels, and that is what music is like:
a beat near 110 per minute that fluctuates slightly from phrase to phrase, as played music
does, and the faster motion of the hands at twice and three times the beat. The sound has the
same three levels. The motion keeps the beat of the sound (113 per minute against 111), and
its faster levels are weaker than the beat and present in fewer windows. Nothing in the
recording comes round a second time.

The two are reference cases in the test suite (`tests/test_reference_examples.py`): the
dancer must come out with no tempo, no level in the beat range and one slow level that its
music supports; the pianist with a motion tempo that matches the tempo of its own sound and a
spread that is neither zero nor wide, more than one level, a beat level within 5% of the
sound's and at least one faster level in the same family. No level of either may be the
encoder's frame lattice unless the sound has it too.

![Motion tempogram of the pianist](images/examples/pianist_motion_tempogram.png)

*`motion_tempogram()` on the pianist, with the levels of `motion_levels()` and the sound's
tempogram beneath.*

## Basic Examples

### Example 1: Simple Motion Analysis

```python
import musicalgestures as mg

mv = mg.MgVideo(mg.examples.dance)

# motion() returns an MgVideo pointing to the rendered motion video
motion_video = mv.motion()
motion_video.show()

# The motion data CSV is saved alongside the video
import os, pandas as pd
csv_path = os.path.splitext(motion_video.filename)[0] + '.csv'
df = pd.read_csv(csv_path)
print(df.head())
```

![The motion video the example produces](images/examples/motion.gif)

*The motion video the example produces.*

### Example 2: Audio–Video Analysis

```python
import musicalgestures as mg

mv = mg.MgVideo(mg.examples.pianist)

# Video visualisations
motiongrams = mv.motiongrams()   # MgList: [x-motiongram (tall), y-motiongram (wide)]
average_img = mv.average()       # MgImage: pixel average of all frames

motiongrams[0].show()   # x-motiongram
motiongrams[1].show()   # y-motiongram
average_img.show()

# Audio analysis
waveform = mv.audio.waveform()
spectrogram = mv.audio.spectrogram()
descriptors = mv.audio.descriptors()
```

![The pianist's x-motiongram](images/examples/pianist_motiongram_v.png)

![The pianist's spectrogram](images/examples/pianist_spectrogram.png)

*The pianist's x-motiongram, and the spectrogram from the same file.*

## Advanced Examples

### Example 3: Custom Video Preprocessing

```python
import musicalgestures as mg

mv = mg.MgVideo(
    mg.examples.dance,
    starttime=5.0,        # start at 5 seconds
    endtime=25.0,         # end at 25 seconds
    color=False,          # grayscale
    contrast=30,          # contrast adjustment (-100 to 100)
    brightness=10,        # brightness adjustment (-100 to 100)
    filtertype='Regular', # motion filter: 'Regular', 'Binary', or 'Blob'
    threshold=0.05,       # motion pixel threshold (0–1)
    skip=2,               # keep every 3rd frame
    rotate=10,            # rotate 10 degrees
)

motion_video = mv.motion()
motiongrams = mv.motiongrams()

print(f"Duration: {mv.duration:.2f}s at {mv.fps} fps")
```

![The same frame as recorded and after the preprocessing chain](images/examples/preprocessing_before_after.png)

*The same frame as recorded and after the preprocessing chain.*

### Example 4: Batch Processing Multiple Videos

```python
import musicalgestures as mg
import glob

def analyze_video_batch(video_pattern):
    video_files = glob.glob(video_pattern)
    results = []

    for video_file in video_files:
        print(f"Processing: {video_file}")
        try:
            mv = mg.MgVideo(video_file)
            motion_video = mv.motion()
            motiongrams = mv.motiongrams()
            results.append({'video': video_file, 'motion': motion_video, 'success': True})
        except Exception as e:
            print(f"Error processing {video_file}: {e}")
            results.append({'video': video_file, 'error': str(e), 'success': False})

    return results

# results = analyze_video_batch('videos/*.mp4')
```

![The same call over three clips: one motiongram each](images/examples/batch_motiongrams.png)

*The same call over three clips: one motiongram each.*

### Example 5: Detailed Audio Analysis

```python
import musicalgestures as mg

mv = mg.MgVideo(mg.examples.pianist)
audio = mv.audio

waveform = audio.waveform(dpi=300)
spectrogram = audio.spectrogram()
tempogram = audio.tempogram()
hpss_fig = audio.hpss()
ssm_figure = audio.ssm(features='spectrogram')
descriptors = audio.descriptors()

# MgFigure objects: access the underlying matplotlib figure via .figure
spectrogram.show()
spectrogram.figure   # matplotlib Figure
```

![The pianist's audio descriptors](images/examples/pianist_descriptors.png)

![The pianist's tempogram](images/examples/pianist_tempogram.png)

*The pianist's audio descriptors, and the tempogram from the same file.*

### Example 6: Pose Estimation

```python
import musicalgestures as mg

mv = mg.MgVideo(mg.examples.dance)

# Pose estimation — defaults to the MediaPipe backend (33 landmarks, fast on
# plain CPU, no CUDA-enabled OpenCV build required). Downloads model weights on
# first use; device='gpu' falls back to CPU if unavailable.
try:
    pose_video = mv.pose()
    pose_video.show()

    # OpenPose models ('body_25', 'coco', 'mpi') support multi-person analysis
    # but are slow without a CUDA-enabled OpenCV build:
    pose_video = mv.pose(model='coco', device='cpu', downsampling_factor=4)
except Exception as e:
    print(f"Pose estimation failed: {e}")
```

![Postures from the pose pipeline, as a timeline strip](images/examples/dancer_pose_timeline_strip.png)

*Postures from the pose pipeline, as a timeline strip.*

### Example 7: Optical Flow

```python
import musicalgestures as mg

mv = mg.MgVideo(mg.examples.dance)

# Dense optical flow: colours encode direction, brightness encodes speed
flow_dense = mv.flow.dense()
flow_dense.show()

# Sparse optical flow: tracks a set of feature points
flow_sparse = mv.flow.sparse()
flow_sparse.show()

# Dense flow with velocity measurement (requires real-world camera parameters)
velocity = mv.flow.dense(velocity=True, distance=3.5, angle_of_view=80)
xvel = velocity.data['xvel']
yvel = velocity.data['yvel']
```

![Dense optical flow of the dancer](images/examples/flow_dense.gif)

*Dense optical flow of the dancer.*

### Example 8: Custom Visualisation Parameters

```python
import musicalgestures as mg

mv = mg.MgVideo(mg.examples.pianist)

# Motiongrams with custom filter settings
motiongrams = mv.motiongrams(
    filtertype='Regular',
    threshold=0.1,
    blur='Average',
    use_median=True,
)

# History video (overlay of the last N frames on the current frame)
history = mv.history(history_length=60, normalize=True)

# Average image of all frames
average_img = mv.average()

motiongrams.show()
history.show()
average_img.show()
```

![The pianist's y-motiongram under the custom settings](images/examples/motiongram_custom.png)

*The pianist's y-motiongram under the custom settings.*

### Example 8b: Resampling (frame rate and speed)

```python
import musicalgestures as mg

mv = mg.MgVideo(mg.examples.dance)

# resample() returns a NEW MgVideo; the original mv is untouched
mv25 = mv.resample(fps=25)        # retime to 25 fps (duration-preserving)
fast = mv.resample(speed=2.0)     # 2× faster — video and audio retimed in sync
dec  = mv.resample(skip=2)        # discard 2 frames for every one kept

mv25.show()
```

![The same recording's motiongram before and after resample(skip=2)](images/examples/resample_comparison.png)

*The same recording's motiongram before and after resample(skip=2).*

### Example: Motion descriptors

```python
import musicalgestures as mg
mv = mg.MgVideo(mg.examples.dance)
md = mv.motiondescriptors()                 # returns MgFigure
print(md.data['motion_energy'], md.data['motion_smoothness'])
print(md.data['motion_entropy'], md.data['dominant_freq'])
md.show()                                    # QoM time series + power spectrum
```

![Motion descriptors of the dance example](images/examples/motiondescriptors.png)

### Example 8c: Pose waterfall and segment statistics

```python
import musicalgestures as mg

mv = mg.MgVideo(mg.examples.dance)

# 3D spatio-temporal waterfall of the pose markers
mv.pose_waterfall(style='trajectories').show()
mv.pose_waterfall(style='skeleton', crop=True).show()   # tight, clean render

# Circular statistics per body segment (bone between two joints)
seg = mv.pose_segments()          # reuses cached pose keypoints if available
seg.show()
print(seg.data['stats'])          # mean angle, R, circular std, ROM, angular speed
```

![Pose segment circular statistics](images/examples/pose_segments.png)

### Example 8d: Audio–motion analysis

```python
import musicalgestures as mg

mv = mg.MgVideo(mg.examples.pianist)   # needs an audio track, and a tempo to compare

# Compare audio tempo vs. motion tempo
ts = mv.tempo_similarity()
ts.show()
print(ts.data['audio_tempo_bpm'], ts.data['motion_tempo_bpm'])   # NaN for motion without a tempo

# The rest of the audio–motion suite
mv.phase_synchrony().show()       # phase-locking value (PLV)
mv.structure_comparison().show()  # audio SSM vs. video SSM
mv.motion_audio_coupling().show()   # which body parts track the music
mv.dynamics_coupling().show()     # RMS level vs. quantity of motion
```

![Audio–motion tempo similarity](images/examples/tempo_similarity.png)

### Example 12b: Sound–movement toolkit (pulse segmentation)

The [sound–movement analysis toolkit](user-guide/sound-movement-toolkit.md) is a set of
plain-numpy functions (not `MgVideo`/`MgAudio` methods) ported from the author's ro /
stillstanding / Westney / cymbal studies. They operate on arrays, so no video file is needed
for this example, since a list of stroke onset times is enough:

```python
import numpy as np
from musicalgestures import segment_cycles, cycle_table, fit_accelerando

# Onset times (s) of an accelerating sequence of double strokes
onsets = np.array([0.10, 0.34, 1.02, 1.24, 1.85, 2.02, 2.55, 2.68, 3.05, 3.15])

cycles = segment_cycles(onsets)                  # -> list[Cycle], grouped by DP over stroke gaps
table = cycle_table(cycles, clip_id='demo')       # per-cycle DataFrame (t, ioi, n_strokes, ...)
ioi0, t_double, r2 = fit_accelerando(table['t'], table['ioi'])

print(table)
print(f"tempo doubles every {t_double:.2f}s (R²={r2:.2f})")
```

![The example's strokes, cycle intervals and fitted accelerando](images/examples/pulse_accelerando.png)

*The example's strokes, cycle intervals and fitted accelerando.*

See the toolkit's [user guide](user-guide/sound-movement-toolkit.md) for the quantity-of-motion,
alignment, posturography, physiology, mocap-I/O and pose-trajectory function families.

## Research Examples

### Example 9: Motion Feature Extraction

```python
import musicalgestures as mg
import pandas as pd
import os

def extract_motion_features(video_path):
    mv = mg.MgVideo(video_path)
    motion_video = mv.motion()

    # CSV columns: Time (ms), Qom, ComX, ComY, AomX1, AomY1, AomX2, AomY2
    csv_path = os.path.splitext(motion_video.filename)[0] + '.csv'
    df = pd.read_csv(csv_path)

    features = {
        'total_qom':   df['Qom'].sum(),
        'avg_qom':     df['Qom'].mean(),
        'peak_qom':    df['Qom'].max(),
        'qom_std':     df['Qom'].std(),
        'com_x_range': df['ComX'].max() - df['ComX'].min(),
        'com_y_range': df['ComY'].max() - df['ComY'].min(),
    }
    return features

features = extract_motion_features(mg.examples.dance)
for key, value in features.items():
    print(f"{key}: {value:.4f}")
```

![Motion descriptors of the dancer](images/examples/motiondescriptors.png)

*Motion descriptors of the dancer.*

### Example 10: Comparative Motion Analysis

```python
import musicalgestures as mg
import pandas as pd
import matplotlib.pyplot as plt
import os

def load_motion_csv(motion_video):
    csv_path = os.path.splitext(motion_video.filename)[0] + '.csv'
    return pd.read_csv(csv_path)

mv1 = mg.MgVideo(mg.examples.dance)
mv2 = mg.MgVideo(mg.examples.pianist)

df1 = load_motion_csv(mv1.motion())
df2 = load_motion_csv(mv2.motion())

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(df1['Time'], df1['Qom'], label='Dance')
axes[0].plot(df2['Time'], df2['Qom'], label='Pianist')
axes[0].set_title('Quantity of Motion')
axes[0].set_xlabel('Time (ms)')
axes[0].legend()

axes[1].plot(df1['Time'], df1['ComX'], label='Dance')
axes[1].plot(df2['Time'], df2['ComX'], label='Pianist')
axes[1].set_title('Centroid X')
axes[1].set_xlabel('Time (ms)')
axes[1].legend()

plt.tight_layout()
plt.savefig('comparison.png', dpi=150)
plt.show()
```

![The comparison figure the example saves](images/examples/comparison_dance_pianist.png)

*The comparison figure the example saves.*

### Example 11: Stacking Figures with MgList

```python
import musicalgestures as mg

mv = mg.MgVideo(mg.examples.pianist)

# Each analysis returns an MgFigure or MgList
spectrogram = mv.audio.spectrogram(title='Spectrogram')
tempogram = mv.audio.tempogram(title='Tempogram')
descriptors = mv.audio.descriptors(title='Descriptors')

# motiongrams() returns an MgList: index 0 is the x-motiongram, 1 the y-motiongram
motiongrams = mv.motiongrams()

# Combine into a single stacked time-aligned figure
combined = mg.MgList(motiongrams[0], spectrogram, tempogram)
fig = combined.as_figure(title='Motion and Audio Analysis')
fig.show()
```

![The stacked, time-aligned figure MgList builds](images/examples/mglist_stack.png)

*The stacked, time-aligned figure MgList builds.*

### Example 12: Method Chaining

```python
import musicalgestures as mg

# Each method returns its result, enabling chaining
mg.MgVideo(mg.examples.dance, skip=4).motion().show()

# Chain motion → history → show
mg.MgVideo(mg.examples.dance, skip=3).motionvideo().history(normalize=True).show()

# Chain motion → average image → show
mg.MgVideo(mg.examples.dance, skip=15).motionvideo().average().show()
```

![The chained call ends in the same motion video](images/examples/motion.gif)

*The chained call ends in the same motion video.*

## Gallery

A visual tour of the outputs produced by the methods above; the [Gallery](gallery.md) page links each kind of picture to the page that explains it. Each image was rendered from one of the bundled example clips (`mg.examples.dance` or `mg.examples.pianist`).

### Motion

**Motion video**

![Motion video](images/examples/motion.gif)

*`mv.motion()`—frame-difference motion video.*

**y-motiongram**

![y-motiongram](images/examples/motiongram_h.png)

*`mv.motiongrams()[1]`—motion collapsed over rows, time on the x-axis.*

**x-motiongram**

![x-motiongram](images/examples/motiongram_v.png)

*`mv.motiongrams()[0]`—motion collapsed over columns, time on the y-axis.*

**Motion history**

![Motion history](images/examples/motionhistory.png)

*`mv.motionhistory()`—accumulated motion trails in a single image.*

**Motion heatmap**

![Motion heatmap](images/examples/heatmap.png)

*Spatial distribution of where motion occurs across the clip.*

**Average image**

![Average image](images/examples/average.png)

*`mv.average()`—pixel-wise average of all frames.*

**History video**

![History video](images/examples/history.gif)

*`mv.history()`—recent frames overlaid on the current frame.*

**Motion descriptors**

![Motion descriptors](images/examples/motiondescriptors.png)

*`mv.motiondescriptors()`—quantity-of-motion time series and its power spectrum.*

**Motion tempo**

![Motion tempo](images/examples/motiontempo.png)

*`motiontempo()` on the pianist: quantity of motion, its spectrum, and the tempo window by window.*

**Motion tempogram**

![Motion tempogram](images/examples/dancer_motion_tempogram.png)

*`motion_tempogram()` on the dancer: no level in the beat range, and the music's repetition at 21 s, which the motion follows below chance.*

### Space-time

**Multishot**

![Multishot, evenly sampled](images/examples/stroboscope.png)

*`mv.multishot(select='even', background='average', colorize=True)`: successive
moments superimposed in one frame.*

**Multishot build-up**: `multishot(animate=True)`

![Animated multishot build-up](images/examples/dancer_multishot_build.gif)

**Silhouette waterfall**

![Silhouette waterfall](images/examples/silhouette_waterfall.png)

*Stacked silhouettes revealing the body's path through time.*

### Motion vectors & optical flow

**Motion vectors**

![Motion vectors](images/examples/motionvectors.gif)

*`mv.motionvectors()`—block motion vectors overlaid on the video.*

**Dense optical flow**

![Dense optical flow](images/examples/flow_dense.gif)

*`mv.flow.dense()`—colour encodes direction, brightness encodes speed.*

**Sparse optical flow**

![Sparse optical flow](images/examples/flow_sparse.gif)

*`mv.flow.sparse()`—tracked feature points and their trajectories.*

### Eulerian

**Eulerian magnification**

![Eulerian magnification](images/examples/eulerian.gif)

*`mv.motion()`-style amplification of subtle, otherwise invisible motion.*

### Videograms & SSM

**Horizontal videogram**

![Horizontal videogram](images/examples/videogram_h.png)

*`mv.videograms()[1]`—raw frames collapsed over rows.*

**Vertical videogram**

![Vertical videogram](images/examples/videogram_v.png)

*`mv.videograms()[0]`—raw frames collapsed over columns.*

**Self-similarity matrix**

![Self-similarity matrix](images/examples/ssm.png)

*`mv.ssm()`—recurrence structure of the visual content over time.*

### Directograms & impacts

**Directogram**

![Directogram](images/examples/directograms.png)

*Distribution of motion directions over time.*

**Impacts**

![Impacts](images/examples/impacts.png)

*Detected motion impacts / accents.*

### Pose

**Pose average**

![Pose average](images/examples/pose_average.png)

*Average pose across the clip.*

**Pose trajectories**

![Pose trajectories](images/examples/pose_trajectories.png)

*Paths traced by each tracked landmark.*

**Pose waterfall (trajectories)**

![Pose waterfall trajectories](images/examples/pose_waterfall_trajectories.png)

*`mv.pose_waterfall(style='trajectories')`—3D spatio-temporal landmark paths.*

**Pose waterfall (skeleton)**

![Pose waterfall skeleton](images/examples/pose_waterfall_skeleton.png)

*`mv.pose_waterfall(style='skeleton')`—stacked skeletons through time.*

**Pose segments**

![Pose segments](images/examples/pose_segments.png)

*`mv.pose_segments()`—circular statistics per body segment.*

**Pose center**

![Pose center](images/examples/pose_center.png)

*Pose data centred on its overall centroid (`pose_center`).*

**Pose distance**

![Pose distance](images/examples/pose_distance.png)

*Inter-landmark distances over time.*

### Audio

**Waveform**

![Waveform](images/examples/waveform.png)

*`mv.audio.waveform()`—amplitude envelope.*

**Spectrogram**

![Spectrogram](images/examples/spectrogram.png)

*`mv.audio.spectrogram()`—time-frequency energy.*

**MFCC**

![MFCC](images/examples/mfcc.png)

*Mel-frequency cepstral coefficients.*

**Chromagram**

![Chromagram](images/examples/chromagram.png)

*Pitch-class energy over time.*

**Tempogram**

![Tempogram](images/examples/tempogram.png)

*`mv.audio.tempogram()`—local tempo estimates.*

**Tempo**

![Tempo](images/examples/tempo.png)

*Estimated beat / tempo curve.*

**Audio descriptors**

![Audio descriptors](images/examples/descriptors.png)

*`mv.audio.descriptors()`—combined audio feature summary.*

### Audio–motion

**Tempo similarity**

![Tempo similarity](images/examples/tempo_similarity.png)

*`mv.tempo_similarity()`—audio tempo vs. motion tempo.*

**Phase synchrony**

![Phase synchrony](images/examples/phase_synchrony.png)

*`mv.phase_synchrony()`—phase-locking between the audio and motion envelopes.*

**Structure comparison**

![Structure comparison](images/examples/structure_comparison.png)

*`mv.structure_comparison()`—audio SSM vs. video SSM.*

**Body–audio coupling**

![Motion–audio coupling](images/examples/body_audio_coupling.png)

*`mv.motion_audio_coupling()`—which body parts track the music.*

**Dynamics coupling**

![Dynamics coupling](images/examples/dynamics_coupling.png)

*`mv.dynamics_coupling()`—RMS level vs. quantity of motion.*

## Next Steps

- [User Guide](user-guide/loading.md): loading, preprocessing, and all analysis methods
- [API Reference](musicalgestures/index.md): the complete function reference
- [Wiki](https://github.com/fourMs/MGT-python/wiki): the course, chapter by chapter
