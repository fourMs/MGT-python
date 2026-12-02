# Quick Start

This page is your first five minutes with the toolbox. It uses the two example videos
that come with it, a dancer and a pianist, so every line runs before you have any
footage of your own. Type the lines into a Jupyter notebook, or into Python started
from a terminal. If a term is new, [Concepts](concepts.md#words-you-will-meet)
explains it in a few lines.

## Three lines, one picture

You need `pip install musicalgestures` and [FFmpeg](https://ffmpeg.org) on your system;
the [Installation Guide](installation.md) covers the optional extras. Then:

```python
import musicalgestures as mg

v = mg.MgVideo(mg.examples.dance)     # a dance video ships with the package
v.motiongrams().show()
```

That draws motiongrams: images tracing where motion happens in the frame over time,
like a spectrogram for the body. The video comes with the package, so this runs before
you have any footage of your own; `mg.examples.dance` and `mg.examples.pianist` are
both there.

You can also run it in the browser with nothing installed:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fourMs/MGT-python/blob/master/musicalgestures/MusicalGesturesToolbox.ipynb)

## The three you will use most

Most of what this toolbox gets used for is three calls. Everything further down this page
is detail to come back for once these make sense.

```python
v = mg.MgVideo(mg.examples.dance)

v.motion()                # motion video, plus quantity, centroid and area of motion per frame as a CSV
v.motiongrams()           # where motion happened, over time
v.audio.spectrogram()     # the accompanying sound
```

Analysis methods return result objects rather than writing and forgetting, and `.show()`
displays them. Each is expanded under Basic Analysis Workflows below.

## What a video knows about itself

```python
v = mg.MgVideo(mg.examples.dance)
print(v.filename, v.duration, v.fps)   # .duration is seconds; .length is the frame count
```

## The two main classes

### MgVideo

The `MgVideo` class is your main interface for video analysis:

```python
# Load your own video
mv = mg.MgVideo('path/to/your/video.mp4')

# Or use preprocessing options
mv = mg.MgVideo(
    'path/to/video.mp4',
    starttime=10,      # Start at 10 seconds
    endtime=30,        # End at 30 seconds  
    color=False,       # Convert to grayscale
    filtertype='Regular',  # Motion detection filter
    threshold=0.1      # Motion threshold
)
```

### MgAudio

For audio-only analysis:

```python
# Load audio from video or audio file
ma = mg.MgAudio('path/to/audio.wav')

# Or extract audio from video
mv = mg.MgVideo('video.mp4')
ma = mv.audio  # Get the audio component
```

## Basic Analysis Workflows

### 1. Motion Analysis

Extract motion information from your video. The CSV file holds one row per frame with
the quantity of motion (QoM), the centroid of motion (CoM) and the area of motion (AoM):

```python
mv = mg.MgVideo(mg.examples.dance)

# Motion analysis: returns an MgVideo pointing to the motion video
motion_video = mv.motion()
motion_video.show()           # watch the motion video
mv.show(key='motion')         # equivalent shorthand via source MgVideo

# Motion data (QoM, CoM, AoM per frame) is saved as a CSV alongside the video
import pandas as pd
import os
csv_path = os.path.splitext(motion_video.filename)[0] + '.csv'
data = pd.read_csv(csv_path)
print(data.head())
```

### 2. Create Visualisations

Generate various visualisations:

```python
mv = mg.MgVideo(mg.examples.pianist)

# Motiongrams: an MgList with [x-motiongram (tall), y-motiongram (wide)]
motiongrams = mv.motiongrams()
motiongrams[0].show()  # x-motiongram
motiongrams[1].show()  # y-motiongram
mv.show(key='horizontal')  # shorthand from source MgVideo

# Average image (blend of all frames)
average_img = mv.average()
average_img.show()

# Motion history
history = mv.history()
history.show()
```

Face anonymisation also returns a usable result object when exporting face-coordinate data:

```python
blurred = mv.blur_faces(save_data=True, data_format='csv')
blurred.show(mode='notebook')
```

### 3. Audio Analysis

Analyse the audio component:

```python
mv = mg.MgVideo(mg.examples.pianist)

# Get audio object
audio = mv.audio

# Create waveform plot
waveform = audio.waveform()
print(f"Waveform plot: {waveform}")

# Generate spectrogram
spectrogram = audio.spectrogram()
print(f"Spectrogram: {spectrogram}")

# Extract audio descriptors
descriptors = audio.descriptors()
print(f"Descriptors: {descriptors}")
```

### 4. Pose Estimation

Pose estimation finds points on the body, such as wrists and knees, in every frame. It
needs the optional extra: `pip install "musicalgestures[pose]"`.

```python
mv = mg.MgVideo(mg.examples.dance)

# pose() defaults to the MediaPipe backend: fast on plain CPU, no CUDA-enabled
# OpenCV build needed, 33 landmarks with depth + visibility (best for one person).
pose_video = mv.pose()
pose_video.show(mode='notebook')

# OpenPose models ('body_25', 'coco', 'mpi') support multi-person analysis but are
# slow without a CUDA-enabled OpenCV build:
pose_video = mv.pose(model='mpi', device='gpu', downsampling_factor=2)
```

On first use, pose estimation downloads the requested model weights if they are not already present (MediaPipe weights by default).

### 5. Pose segment statistics

`pose_segments()` draws a polar rose plot and circular statistics for each body segment (the bone between two joints):

```python
mv = mg.MgVideo(mg.examples.dance)
mv.pose_segments().show()         # reuses cached pose keypoints if available
```

![Pose segment circular statistics](images/examples/pose_segments.png)

### 6. Audio–motion tempo similarity

`tempo_similarity()` compares the audio tempo with the motion tempo and cross-correlates the two envelopes:

```python
mv = mg.MgVideo(mg.examples.pianist)
ts = mv.tempo_similarity()
ts.show()
print(ts.data['audio_tempo_bpm'], ts.data['motion_tempo_bpm'])
```

![Audio–motion tempo similarity](images/examples/tempo_similarity.png)

See the [Audio–Video Analysis](user-guide/audio-video.md) page for the full suite (phase synchrony, structure comparison, body–audio and dynamics coupling).

## Options and performance

Neither of these is an analysis. They change how the analyses above run, and are
here rather than among them because a reader meeting the toolbox for the first time
does not need either.

### Optional GPU acceleration

```python
mv = mg.MgVideo(mg.examples.dance)

# CPU is the default for flow and blur_faces.
dense_cpu = mv.flow.dense()
blur_cpu = mv.blur_faces()

# Opt in to CUDA acceleration (falls back to CPU automatically).
dense_gpu = mv.flow.dense(use_gpu=True)
sparse_gpu = mv.flow.sparse(use_gpu=True)
blur_gpu = mv.blur_faces(use_gpu=True)

# Check CUDA availability reported by OpenCV.
print(mg.get_cuda_device_count())
```

### Resampling (frame rate / speed)

`resample()` returns a new `MgVideo` (the original is untouched) re-timed by frame rate, playback speed, or frame decimation:

```python
mv = mg.MgVideo(mg.examples.dance)

mv25 = mv.resample(fps=25)        # retime to 25 fps (duration-preserving)
fast = mv.resample(speed=2.0)     # 2× faster, video + audio in sync
mv25.show()
```

## Working with Your Own Videos

### Supported Formats

MGT-python works with most common video formats:
- MP4, AVI, MOV, MKV
- Audio: WAV, MP3, FLAC, etc.

### Basic Processing Pipeline

```python
# 1. Load and preprocess
mv = mg.MgVideo(
    'my_video.mp4',
    starttime=5,       # Skip first 5 seconds
    endtime=60,        # Use only first minute
    color=False        # Grayscale for motion analysis
)

# 2. Perform motion analysis
motion = mv.motion()

# 3. Create visualisations
motiongrams = mv.motiongrams()
average = mv.average()

# 4. Analyse audio
audio_analysis = mv.audio.spectrogram()

print("Analysis complete")
```

## Understanding Output Files

MGT-python creates several types of output files:

### Video Files
- `*_motion.*` - Motion video (same container as the source: an mp4 in gives `_motion.mp4`)
- `*_history.*` - Motion history video (same container as the source)

### Image Files
- `*_average.png` - Average of all frames
- `*_mgh.png` - y-motiongram
- `*_mgv.png` - x-motiongram

### Data Files
- `*_motion.csv` - Numerical motion data
- `*_descriptors.csv` - Audio feature data

### Working Directory

By default, outputs are saved in the same directory as your input video. Use `target_name` on individual methods to control the output path for a specific result.

## Interactive Analysis

### Jupyter Notebooks

In a Jupyter notebook, results display inline under the cell:

```python
import musicalgestures as mg

mv = mg.MgVideo(mg.examples.dance)
motion = mv.motion()
motion.show()  # the motion video, embedded in the notebook
```

### Batch Processing

Process multiple videos:

```python
import glob

video_files = glob.glob('videos/*.mp4')

for video_file in video_files:
    print(f"Processing: {video_file}")
    mv = mg.MgVideo(video_file)
    
    # Perform analysis
    motion = mv.motion()
    motiongrams = mv.motiongrams()
    
    print(f"Completed: {video_file}")
```

## Next Steps

- [The wiki](https://github.com/fourMs/MGT-python/wiki): the course, chapter by
  chapter, basics first
- [Gallery](gallery.md): every picture the toolbox makes, each linked to its page
- [Loading and Showing](user-guide/loading.md): how to load videos and display results
- [Preprocessing](user-guide/preprocessing.md): trim, crop, rotate, and adjust videos
- [Video Analysis](user-guide/video-analysis.md): motion analysis, optical flow, pose estimation
- [Audio Analysis](user-guide/audio-analysis.md): waveforms, spectrograms, and audio features
- [Working with Results](user-guide/results.md): MgFigure, MgImage, MgList, and chaining
- [API Reference](musicalgestures/index.md): complete method documentation

## Common Issues

### Video does not load
```python
# Check if file exists and is readable
import os
video_path = 'my_video.mp4'
if os.path.exists(video_path):
    print(f"File found: {video_path}")
else:
    print(f"File not found: {video_path}")
```

### FFmpeg Errors
If you get FFmpeg-related errors, ensure FFmpeg is installed:
```bash
ffmpeg -version
```

See the [Installation Guide](installation.md) for help with FFmpeg setup.

### Memory Issues with Large Videos
For large videos, consider:
```python
# Process shorter segments
mv = mg.MgVideo('large_video.mp4', starttime=0, endtime=30)

# Or thin out the frames at load time (keep 1 of every skip+1 frames)
mv = mg.MgVideo('large_video.mp4', skip=2)

# Or re-time an already-loaded video to a lower frame rate
mv = mg.MgVideo('large_video.mp4').resample(fps=15)
```

The [user guide](user-guide/loading.md) covers the rest of the toolbox, and [Core Classes](user-guide/core-classes.md) describes the objects in detail.
