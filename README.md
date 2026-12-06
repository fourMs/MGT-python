# MGT-python

[![PyPi version](https://badgen.net/pypi/v/musicalgestures/)](https://pypi.org/project/musicalgestures)
[![Python](https://img.shields.io/pypi/pyversions/musicalgestures.svg)](https://pypi.org/project/musicalgestures/)
[![GitHub license](https://img.shields.io/github/license/fourMs/MGT-python.svg)](https://github.com/fourMs/MGT-python/blob/master/LICENSE)
[![CI](https://github.com/fourMs/MGT-python/actions/workflows/ci.yml/badge.svg)](https://github.com/fourMs/MGT-python/actions/workflows/ci.yml)
[![Documentation](https://github.com/fourMs/MGT-python/actions/workflows/docs.yml/badge.svg)](https://fourms.github.io/MGT-python/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21965729.svg)](https://doi.org/10.5281/zenodo.21965729)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fourMs/MGT-python/blob/master/musicalgestures/MusicalGesturesToolbox.ipynb)

The Musical Gestures Toolbox for Python (`musicalgestures`) turns video of people moving into pictures and numbers that show how they move, together with the sound of the same recording.

![MGT python](https://raw.githubusercontent.com/fourMs/MGT-python/master/musicalgestures/documentation/figures/promo/ipython_example.gif)

## Installation

```bash
pip install musicalgestures
```

This needs Python 3.10 or newer and [FFmpeg](https://ffmpeg.org) on your system. The [installation guide](https://fourms.github.io/MGT-python/installation/) covers FFmpeg on Windows, macOS and Linux, and the optional extras.

## Quickstart

```python
import musicalgestures as mg

v = mg.MgVideo(mg.examples.dance)   # or your own file: mg.MgVideo('dance.mp4')
v.motiongrams().show()
```

This draws motiongrams of a short video that comes with the toolbox. The [Quick Start](https://fourms.github.io/MGT-python/quickstart/) continues from here, or you can try the toolbox in the browser with the Colab notebook above.

## Documentation

- [Wiki](https://github.com/fourMs/MGT-python/wiki): the course, chapter by chapter, basics first
- [Documentation site](https://fourms.github.io/MGT-python/): installation, gallery, user guide and API reference
- [Contributing](docs/contributing.md): how to report issues and submit changes

## Citing

If you use this toolbox in your research, please cite this article:

> Laczkó, B., & Jensenius, A. R. (2021). [Reflections on the Development of the Musical Gestures Toolbox for Python](http://urn.nb.no/URN:NBN:no-91935). *Proceedings of the Nordic Sound and Music Computing Conference*, Copenhagen.

To cite the toolbox itself, use the Zenodo concept DOI, which always resolves to the newest version, and the version DOI where the exact behaviour matters:

> Jensenius, A. R., Laczkó, B., Poutaraud, J., Widmer, M., Furmyr, F., Guo, J., Clim, A., Upham, F., & von Arnim, H. A. (2026). *Musical Gestures Toolbox for Python* [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.21965729

## Licence

Developed at the [fourMs lab](https://github.com/fourMs), [RITMO Centre for Interdisciplinary Studies in Rhythm, Time and Motion](https://www.uio.no/ritmo/english/), University of Oslo, and released under the [GNU General Public License 3.0](https://www.gnu.org/licenses/gpl-3.0.en.html).
