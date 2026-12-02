# MGT-python

[![PyPi version](https://badgen.net/pypi/v/musicalgestures/)](https://pypi.org/project/musicalgestures)
[![Python](https://img.shields.io/pypi/pyversions/musicalgestures.svg)](https://pypi.org/project/musicalgestures/)
[![GitHub license](https://img.shields.io/github/license/fourMs/MGT-python.svg)](https://github.com/fourMs/MGT-python/blob/master/LICENSE)
[![CI](https://github.com/fourMs/MGT-python/actions/workflows/ci.yml/badge.svg)](https://github.com/fourMs/MGT-python/actions/workflows/ci.yml)
[![Documentation](https://github.com/fourMs/MGT-python/actions/workflows/docs.yml/badge.svg)](https://fourms.github.io/MGT-python/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21965729.svg)](https://doi.org/10.5281/zenodo.21965729)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fourMs/MGT-python/blob/master/musicalgestures/MusicalGesturesToolbox.ipynb)

The Musical Gestures Toolbox for Python (`musicalgestures`) is for you if you have a video of people moving, such as a musician, a dancer, a lecture, a rehabilitation session or a training session, and want to see and measure how they move. It turns the video into pictures that show a whole recording at once, and into numbers per frame that can be analysed further, together with the sound of the same recording. It was developed for research on music-related body motion, but it works on any video or audio file.

![MGT python](https://raw.githubusercontent.com/fourMs/MGT-python/master/musicalgestures/documentation/figures/promo/ipython_example.gif)

## Installation

```bash
pip install musicalgestures
```

This needs Python 3.10 or newer. You also need [FFmpeg](https://ffmpeg.org) on your system; everything else installs automatically. The [installation guide](https://fourms.github.io/MGT-python/installation/) covers FFmpeg on Windows, macOS and Linux, and optional extras such as pose estimation (`pip install "musicalgestures[pose]"`).

## Quickstart

```python
import musicalgestures as mg

v = mg.MgVideo(mg.examples.dance)   # or your own file: mg.MgVideo('dance.mp4')
v.motiongrams().show()
```

This draws motiongrams: images that trace where motion happens in the frame over time, like a spectrogram for the body. `mg.examples.dance` and `mg.examples.pianist` are two short videos that come with the toolbox. Analysis methods return result objects, and `.show()` displays them. The [Quick Start](https://fourms.github.io/MGT-python/quickstart/) continues from here, and [Concepts](https://fourms.github.io/MGT-python/concepts/#words-you-will-meet) explains the terms.

You can also try the toolbox in the browser, with no installation:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fourMs/MGT-python/blob/master/musicalgestures/MusicalGesturesToolbox.ipynb)

## Documentation

- [Wiki](https://github.com/fourMs/MGT-python/wiki): the course, chapter by chapter, basics first
- [Documentation site](https://fourms.github.io/MGT-python/): installation, gallery, user guide and API reference
- [Contributing](docs/contributing.md): how to report issues and submit changes

## What you can reuse

Parts of the toolbox that work on their own, without the rest of the pipeline:

- the FFmpeg convenience bindings in `musicalgestures._utils`, for probing, converting, trimming and concatenating any media file
- `MgVideo` and the result objects, which load a file once and hand every analysis the same frames, with `.show()` on the result
- the motiongram and videogram renderers, which draw from any frame source
- the pose backends (MediaPipe, RTMPose, YOLO) behind one interface, so a study can switch estimator without changing its analysis
- audio and video alignment (`xcorr_lag`, sync marks) and the timecode helpers, which put two recordings on one clock
- importers for ELAN annotations and Pupil Labs eye-tracking exports, which turn events into series on the video's clock

## What it does not do

musicalgestures is file-based and non-real-time. It does not track expressive qualities as a stream ([PyEyesWeb](https://github.com/InfoMusCP/PyEyesWeb) does), does not compute joint angles, body-segment models or 3D animation ([Kinetics Toolkit](https://kineticstoolkit.uqam.ca/) does, with C3D and events), and does not lay data out as BIDS. Motion series from markers or sensors go to micromotion, sound of places to ambiscape, and collections of music to musiscape, as the table below says.

## The four toolboxes

The fourMs lab maintains four related packages, each released separately on PyPI. They are complementary but focus on different things:

| you have | use | it gives you |
|---|---|---|
| a video file, with or without sound | musicalgestures (this one) | motiongrams, videograms, motion analysis from video |
| a motion time series from markers or sensors | [micromotion](https://github.com/fourMs/micromotion) | quantity of motion (0.2–5 Hz), posture, balance |
| environmental audio recordings (mono, stereo, binaural or ambisonic) | [ambiscape](https://github.com/fourMs/ambiscape) | level, spectrum, space, time, sources |
| long music recordings (concerts or in environments) | [musiscape](https://github.com/fourMs/musiscape) | many tracks compared at a glance |

The toolboxes are designed to call relevant functions between them using a single implementation, so results do not depend on which package you called.

## Citing

If you use this toolbox in your research, please cite this article:

> Laczkó, B., & Jensenius, A. R. (2021). [Reflections on the Development of the Musical Gestures Toolbox for Python](http://urn.nb.no/URN:NBN:no-91935). *Proceedings of the Nordic Sound and Music Computing Conference*, Copenhagen.

If you want to cite the toolbox itself, use the Zenodo CONCEPT DOI, which always resolves to the newest version:

> Jensenius, A. R., Laczkó, B., Poutaraud, J., Widmer, M., Furmyr, F., Guo, J., Clim, A., Upham, F., & von Arnim, H. A. (2026). *Musical Gestures Toolbox for Python* [Computer software]. Zenodo https://doi.org/10.5281/zenodo.21965729

Where the exact behaviour matters, cite the version you ran.

## Credits

This toolbox builds on the [Musical Gestures Toolbox for Matlab](https://github.com/fourMs/MGT-matlab/), which again builds on the [Musical Gestures Toolbox for Max](https://www.uio.no/ritmo/english/research/labs/fourms/software/musicalgesturestoolbox/mgt-max/). Many researchers and research assistants have helped its development (both directly and indirectly) over the years; see the [contributor list](https://doi.org/10.5281/zenodo.21965729) on Zenodo for details.

The software is developed at the [fourMs lab](https://github.com/fourMs), [RITMO Centre for Interdisciplinary Studies in Rhythm, Time and Motion](https://www.uio.no/ritmo/english/), University of Oslo.

## License

This toolbox is released under the [GNU General Public License 3.0](https://www.gnu.org/licenses/gpl-3.0.en.html).
