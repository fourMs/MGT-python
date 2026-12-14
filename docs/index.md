# MGT-python: Musical Gestures Toolbox

[![PyPi version](https://badgen.net/pypi/v/musicalgestures/)](https://pypi.org/project/musicalgestures)
[![GitHub license](https://img.shields.io/github/license/fourMs/MGT-python.svg)](https://github.com/fourMs/MGT-python/blob/master/LICENSE)
[![CI](https://github.com/fourMs/MGT-python/actions/workflows/ci.yml/badge.svg)](https://github.com/fourMs/MGT-python/actions/workflows/ci.yml)
[![Documentation](https://github.com/fourMs/MGT-python/actions/workflows/docs.yml/badge.svg)](https://fourms.github.io/MGT-python/)

![Eight MGT visualisations of one dance video: pose skeleton, motion image, multishot, time-coloured composite, motiongram, videogram, slitscan and quantity of motion](images/mgt_readme_collage.png)

The Musical Gestures Toolbox for Python (`musicalgestures`) is a collection of tools for
visualising and analysing motion in video recordings, together with the sound that
accompanies them. It was developed for research on music-related body motion, but it
works on any video or audio file, and it supports qualitative and quantitative
approaches on equal terms: images made for human looking, and measurements made for
further computation.

![MGT python demo](https://raw.githubusercontent.com/fourMs/MGT-python/master/musicalgestures/documentation/figures/promo/ipython_example.gif)

## What it is for

The starting point is a video of people doing something: a pianist playing, a dancer
improvising, a teacher in a classroom, a patient walking, an athlete training, a
conversation around a table. The toolbox shows and measures how they move. It turns the video into
pictures that show a whole recording at a glance, such as the motiongram, and into
numbers that can go into a statistics program or a spreadsheet, such as the quantity of
motion per frame. It reads the sound of the same recording as well, so motion and sound
can be compared on one clock. If these words are new, [Concepts](concepts.md#terms)
explains them in a few lines each.

The toolbox is used through short Python commands, typically in a Jupyter notebook. No earlier
programming experience is assumed on the [Quick Start](quickstart.md) page, and the
tutorial notebook runs in the browser with nothing installed.

## Start here

1. Try it without installing anything: open the tutorial notebook in Google Colab.
   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fourMs/MGT-python/blob/master/musicalgestures/MusicalGesturesToolbox.ipynb)
2. Install it locally on Windows, macOS or Linux, following the
   [Installation](installation.md) page.
3. Run the [Quick Start](quickstart.md) on the two example videos that come with the
   toolbox, a dancer and a pianist, which takes about five minutes.
4. Go on from there in one of two ways. The
   [wiki](https://github.com/fourMs/MGT-python/wiki) is the course: chapters that read
   in order, with exercises on the example videos. This site is
   the reference, with the steps for each task and the exact return values. The two
   link to each other throughout.

Two pages give an overview:

- **[Gallery](gallery.md)**: every kind of picture the toolbox makes, linked to the
  page that makes it, for finding an analysis by its look when its name is unknown.
- **[Concepts](concepts.md)**: the ideas the toolbox is organised around, which are
  motion, action and gesture, position, posture and pose, quantity of motion and its
  limits, visualisation as a way of looking, and the effort layer.

## Where to start, by topic

- **Video**: the [Quick Start](quickstart.md) makes a first motiongram from a video in
  minutes, and the [Gallery](gallery.md) shows the analyses at a glance. The motiongram
  and the other [ways of looking](user-guide/video-analysis.md#choosing-a-method) show a
  whole performance in one picture.
- **Sound**: [Audio Analysis](user-guide/audio-analysis.md) draws waveforms,
  spectrograms and tempograms, and [Audio–Video Analysis](user-guide/audio-video.md)
  compares the motion and the sound of one recording.
- **Pose and the body**: [pose tracking](user-guide/pose-tracking.md) gives landmark
  trajectories from plain video. [Concepts](concepts.md) states exactly what is meant by
  position, posture and pose, maps them onto the terms used in psychology, and connects
  the analyses to the musical-gestures literature. The
  [effort layer](concepts.md#movement-quality-the-effort-layer) relates the measurements
  to Laban Movement Analysis.
- **Sensors and other data**: the
  [sound–movement toolkit](user-guide/sound-movement-toolkit.md) holds the array-level
  functions, postural sway and physiology included, and
  [Eye Tracking, Events and the Canvas](user-guide/eye-tracking-events-canvas.md) reads an
  eye tracker on the video's clock.
- **Segmenting and annotating**: the annotation and co-occurrence tools (see the
  [API reference](musicalgestures/index.md)), with ELAN import, carry the step from video
  to coded units.
- **Specialist formats**: [People on Stage and Camera Motion](user-guide/people-and-camera.md)
  counts performers and separates camera motion from theirs, and
  [Video Analysis](user-guide/video-analysis.md#360-video-anglegram-and-aem-overlay)
  covers 360 video.
- **Programming**: the [API reference](musicalgestures/index.md) and
  [core classes](user-guide/core-classes.md) describe the machinery, and
  [contributing](contributing.md) and [testing](testing.md) describe the development
  workflow.

## A first look

```bash
pip install musicalgestures
```

The package installs its Python dependencies automatically. Video processing also
needs FFmpeg, which is installed separately as described in the
[installation guide](installation.md).

```python
import musicalgestures as mg

# Load the dance video that comes with the toolbox, or a local file
v = mg.MgVideo(mg.examples.dance)   # mg.MgVideo('my_video.mp4')

# Pictures of the whole recording; .show() displays each result
v.motiongrams().show()
v.average().show()

# Motion and sound
v.motion().show()
v.audio.spectrogram().show()
```

Analysis methods return result objects (`MgVideo`, `MgImage`, `MgFigure` or `MgList`)
and display nothing until `.show()` is called. The
[Quick Start](quickstart.md) explains each line.

## What the toolbox does

- **Video analysis**: motion detection, optical flow, motion vectors, motion tempo, Eulerian video magnification, and motion descriptors (energy, smoothness, entropy, spectral)
- **Visualisations**: motiongrams, videograms, motion history, heatmaps, and space-time displays (multishot chronophotography, silhouette waterfall, 3D space-time volume)
- **Pose estimation**: MediaPipe (default), YOLO, RTMPose and OpenPose backends on one trajectory contract, with trajectory summaries, motion trails, and per-segment statistics
- **Segmentation**: actions cut from motion envelopes, postures cut from landmark trajectories, pulse and cycle segmentation, long-video segmentation, and person tracking
- **Audio analysis**: waveforms, spectrograms, MFCC, chromagrams, tempo and beat tracking, and sonomotiongrams (motion turned into sound)
- **Audio–motion analysis**: tempo similarity, phase synchrony, structural similarity, and per-body-part motion–audio coupling for a single performer
- **Sound–movement research toolkit**: lower-level, array-based functions for pulse and cycle segmentation, alignment of sound and motion, quantity of motion, postural sway, physiology, and motion-capture I/O; see the [Sound–Movement Analysis Toolkit](user-guide/sound-movement-toolkit.md)
- **360 video**: projection handling, per-direction views, the anglegram, and audio-energy-map overlays; see [Video Analysis](user-guide/video-analysis.md)
- **Integration**: works with the NumPy, SciPy, librosa, and Matplotlib ecosystems, on Linux, macOS, and Windows

## Related toolboxes

Four toolboxes come out of the [fourMs lab](https://github.com/fourMs) at the University of Oslo. They are separate packages with separate release cycles, but they are built to be used together and share several implementations, so a measure computed in one agrees with the same measure computed in another.

- [ambiscape](https://github.com/fourMs/ambiscape): soundscapes: the sonic ambience of a place, across level, spectral, spatial, temporal, ecological and source descriptors
- [musiscape](https://github.com/fourMs/musiscape): music collections: comparing many tracks and albums held as audio files in folders
- [micromotion](https://github.com/fourMs/micromotion): human micromotion: quantity of motion from optical markers, accelerometers, respiration belts and force plates

MGT-python and ambiscape divide the work: MGT owns the pixels (motion analysis, pose, 360 handling, video visualisation), while ambiscape owns the samples (soundscape levels, spatial audio, sound-event taxonomies). MGT's audio functions cover quick looks. For soundscape analysis, install the bridge (`pip install "musicalgestures[soundscape]"`), which pulls ambiscape's session features into `MgFeatures` on a shared wall-clock time base (see `musicalgestures._soundscape` and `musicalgestures._timecode`).

## Reusable parts

Parts of the toolbox that work on their own, without the rest of the pipeline:

- the FFmpeg convenience bindings in `musicalgestures._utils`, for probing, converting, trimming and concatenating any media file
- `MgVideo` and the result objects, which load a file once and hand every analysis the same frames, with `.show()` on the result
- the motiongram and videogram renderers, which draw from any frame source
- the pose backends (MediaPipe, RTMPose, YOLO) behind one interface, so a study can switch estimator without changing its analysis
- audio and video alignment (`xcorr_lag`, sync marks) and the timecode helpers, which put two recordings on one clock
- importers for ELAN annotations and Pupil Labs eye-tracking exports, which turn events into series on the video's clock

## What it does not do

musicalgestures is file-based and non-real-time. It does not track expressive qualities as a stream ([PyEyesWeb](https://github.com/InfoMusCP/PyEyesWeb) does), does not compute joint angles, body-segment models or 3D animation ([Kinetics Toolkit](https://kineticstoolkit.uqam.ca/) does, with C3D and events), and does not lay data out as BIDS. Motion series from markers or sensors go to micromotion, sound of places to ambiscape, and collections of music to musiscape.

## Academic background

This toolbox builds on the [Musical Gestures Toolbox for Matlab](https://github.com/fourMs/MGT-matlab/), which again builds on the [Musical Gestures Toolbox for Max](https://www.uio.no/ritmo/english/research/labs/fourms/software/musicalgesturestoolbox/mgt-max/). The software is maintained by the [fourMs lab](https://github.com/fourMs) at [RITMO Centre for Interdisciplinary Studies in Rhythm, Time and Motion](https://www.uio.no/ritmo/english/), University of Oslo.

## Support and community

- **Issues**: [GitHub Issues](https://github.com/fourMs/MGT-python/issues)
- **Source code**: [GitHub repository](https://github.com/fourMs/MGT-python)
- **Wiki**: [the course](https://github.com/fourMs/MGT-python/wiki)

## Citing

Research that uses MGT-python should cite the article and the software:

- Laczkó, B., & Jensenius, A. R. (2021). [Reflections on the Development of the Musical Gestures Toolbox for Python](http://urn.nb.no/URN:NBN:no-91935). *Proceedings of the Nordic Sound and Music Computing Conference*, Copenhagen.
- Jensenius, A. R., Laczkó, B., Poutaraud, J., Widmer, M., Furmyr, F., Guo, J., Clim, A., Upham, F., & von Arnim, H. A. (2026). *Musical Gestures Toolbox for Python* [Computer software]. Zenodo. <https://doi.org/10.5281/zenodo.21965729>

The Zenodo DOI above is the concept DOI and always resolves to the newest version.
Where the exact behaviour matters, cite the version-specific DOI of the release that
was run as well (listed on the Zenodo record).

```bibtex
@inproceedings{laczkoReflectionsDevelopmentMusical2021,
    title = {Reflections on the Development of the Musical Gestures Toolbox for Python},
    author = {Laczkó, Bálint and Jensenius, Alexander Refsum},
    booktitle = {Proceedings of the Nordic Sound and Music Computing Conference},
    year = {2021},
    address = {Copenhagen},
    url = {http://urn.nb.no/URN:NBN:no-91935}
}
```

## Licence

MGT-python is released under the [GNU General Public License v3 (GPLv3)](https://github.com/fourMs/MGT-python/blob/master/LICENSE).
