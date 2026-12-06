# Installation

Installing the toolbox involves two things: Python, which runs the analysis, and FFmpeg,
which reads and writes the video files. With Python 3.10 or newer, the toolbox itself
is one line in a terminal (the Command Prompt or PowerShell on Windows, Terminal
on macOS):

```bash
pip install musicalgestures
```

FFmpeg is installed separately, as described under [FFmpeg](#ffmpeg-required). The
other sections cover machines that differ from the common case. The wiki chapter
[Installation](https://github.com/fourMs/MGT-python/wiki/00-‐-Installation) goes through
the same steps for a first installation of a Python package.

## Try it without installing: Google Colab

The tutorial notebook runs in Google Colab, in the browser, with nothing installed
locally. Open it, uncomment and run the first code cell (it installs the toolbox
and FFmpeg in the Colab session), restart the session when Colab asks, and run the
cells in order:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fourMs/MGT-python/blob/master/musicalgestures/MusicalGesturesToolbox.ipynb)

## System Requirements

### Python Version

MGT-python requires Python 3.10 or higher and is tested on 3.10 to 3.14. Python itself comes from the installer
at [python.org](https://www.python.org/downloads/) or the
[Anaconda](https://www.anaconda.com/download) distribution both work.

```bash
python --version  # Should be 3.10+
```

### Operating Systems

MGT-python runs on recent versions of Windows, macOS and Linux.

## Dependencies

MGT-python automatically installs the following core dependencies:

### Core Scientific Libraries
- `numpy`: Numerical computing
- `pandas`: Data manipulation and analysis  
- `scipy`: Scientific computing
- `matplotlib`: Plotting and visualisation

### Computer Vision & Media Processing
- `opencv-python`: Computer vision algorithms
- `scikit-image`: Image processing
- `librosa`: Audio analysis
- `micromotion`: Shared quantity-of-motion, posturography, physiology, and mocap cores
- `tqdm`: Progress bars

These dependencies are declared in the package metadata and are installed automatically with `pip install musicalgestures`.

### Interactive Computing
- `ipython>=7.12`: Enhanced Python shell

## External Dependencies

### FFmpeg (Required)

MGT-python relies on FFmpeg for video processing. Install it for the operating system in use:

#### Ubuntu/Debian
```bash
sudo apt update
sudo apt install ffmpeg
```

#### macOS (with Homebrew)
```bash
brew install ffmpeg
```

If creating symbolic links fails during the installation, run `brew unlink vde` and try again.

#### Windows
1. With the Windows package manager: `winget install Gyan.FFmpeg`, or with Chocolatey:
   `choco install ffmpeg`
2. Or by hand: download the [full build](https://www.gyan.dev/ffmpeg/builds/ffmpeg-git-full.7z),
   unzip it, rename the folder to `ffmpeg` and move it to the root of the C: drive. Run `cmd` as an
   administrator (Windows key+R, type `cmd`, press Control+Shift+Enter) and add FFmpeg to the
   system path:

   ```
   setx /m PATH "C:\ffmpeg\bin;%PATH%"
   ```

   Restart the computer.

Open a new terminal after installing, so that it finds FFmpeg on the PATH.

#### Verify FFmpeg Installation
```bash
ffmpeg -version
```

### OpenCV (Usually automatic)

OpenCV is typically installed automatically with `opencv-python`. Some Linux systems also need two packages:

#### Linux additional packages
```bash
sudo apt install libgl1 libglib2.0-0
```

For h264-compressed video, some systems also need the GStreamer plugins:

```bash
sudo apt install gstreamer1.0-plugins-base gstreamer1.0-plugins-ugly
```

## Optional Dependencies (Extras)

The core `pip install musicalgestures` already covers the large majority of features, including motion
 analysis, motiongrams/videograms, average/blend, heatmap, space-time visualisations
(multishot, silhouette waterfall, motion history), audio analysis (librosa), optical flow
on the CPU, face blurring, and more. A few capabilities need an optional dependency or a
specially-built OpenCV. Install only what the analysis needs. The quotation marks around
the package name keep the square brackets from being read by the shell. The zsh shell on
macOS needs them, and they do no harm elsewhere:

| Feature | Install / requirement |
|---|---|
| Everything in the table below, and the other extras | `pip install "musicalgestures[full]"` |
| **Pose estimation, default backend (MediaPipe)** | `pip install "musicalgestures[pose]"` |
| **Pose estimation, YOLO backend** | `pip install "musicalgestures[yolo]"` |
| **Pose estimation, RTMPose backend** | `pip install "musicalgestures[rtmpose]"` |
| **C3D motion-capture import and export** (`pose(data_format='c3d')`, `read_c3d`) | `pip install "musicalgestures[c3d]"` |
| **Motion vectors as numbers** (`motionvectordata()`) | `pip install "musicalgestures[motionvectors]"` |
| **GPU acceleration** (`flow.dense(use_gpu=True)`, `flow.sparse(use_gpu=True)`, `blur_faces(use_gpu=True)`, OpenPose `device='gpu'`) | OpenCV built with CUDA (see [GPU / CUDA acceleration](#gpu-cuda-acceleration) below) |

### Pose estimation

The available backends depend on the OpenCV version:

- With `musicalgestures[pose]`, the default MediaPipe backend is used, which is recommended:
  faster on CPU, 33 landmarks, and no CUDA-enabled OpenCV build needed. It carries its own
  weights and never touches `cv2.dnn`, so it works on any OpenCV.
- **On OpenCV 4**, if MediaPipe is not installed, `pose()` falls back to the OpenPose
  `body_25` backend. This uses OpenCV's DNN module and auto-downloads ~200 MB of Caffe
  weights on first use.
- **On OpenCV 5, the OpenPose backends cannot run at all.** OpenCV removed its Caffe importer
  in 5.0, and `body_25`, `coco` and `mpi` are Caffe models. `pose()` says so with an
  `MgDependencyError` before looking for weights. Install MediaPipe, or install OpenCV 4
  (`pip install 'opencv-python<5'`) for the OpenPose skeletons. They are not
  interchangeable: 33 landmarks against BODY_25's 25 is a different skeleton.

Pose model weights are downloaded automatically on first use via Python's `urllib`
(cross-platform, no `wget` or platform-specific download scripts), nothing extra to install.

### C3D export

`pose(data_format='c3d')` writes a `.c3d` motion-capture file and needs the optional
`c3d` package (`pip install "musicalgestures[c3d]"`). All other `data_format` values
(`'csv'`, `'tsv'`, `'txt'`) work with the core install.

### GPU / CUDA acceleration

`flow.dense()`, `flow.sparse()` and `blur_faces()` run on the CPU by default
(`use_gpu=False`). `flow.dense(use_gpu=True)`, `flow.sparse(use_gpu=True)`,
`blur_faces(use_gpu=True)`, and the OpenPose backends with `device='gpu'` all require an OpenCV built with CUDA support (the
standard pip `opencv-python` wheels are CPU-only). These calls fall back to the CPU
automatically when CUDA is unavailable, so code stays portable. Check what the build
offers:

```python
import musicalgestures as mg

mg.cuda_build_available()    # True if OpenCV was compiled with CUDA
mg.get_cuda_device_count()   # number of CUDA devices visible to OpenCV
mg.cuda_unavailable_reason() # human-readable explanation when CUDA is missing
```

The MediaPipe pose backend is the exception: `pose(model='mediapipe', device='gpu')` can use a
GPU through MediaPipe's own delegate with the standard pip OpenCV, no CUDA build required.

### Other extras

`musicalgestures[ml]` (scikit-learn/torch), `musicalgestures[cli]` (the `musicalgestures`
command-line tool), and `musicalgestures[soundscape]` (the ambiscape bridge) are also available.
`musicalgestures[full]` installs `pose`, `c3d`, `ml`, `cli`, `soundscape` and
`motionvectors` together, while `yolo` and `rtmpose` are installed on their own.

## Installation Methods

### 1. Standard Installation (Recommended)

```bash
pip install musicalgestures
```

### 2. Development Installation

For contributing or using the latest features:

```bash
# Clone the repository
git clone https://github.com/fourMs/MGT-python.git
cd MGT-python

# Install in development mode
pip install -e .
```

### 3. Conda Installation

Conda is not officially supported, but works for dependency management:

```bash
# Create a new environment
conda create -n mgt python=3.10
conda activate mgt

# Install pip dependencies
pip install musicalgestures
```

## Virtual Environments (Recommended)

Using virtual environments prevents dependency conflicts:

### Using venv
```bash
# Create virtual environment
python -m venv mgt-env

# Activate (Linux/macOS)
source mgt-env/bin/activate

# Activate (Windows)
mgt-env\Scripts\activate

# Install MGT-python
pip install musicalgestures
```

### Using conda
```bash
conda create -n mgt python=3.10
conda activate mgt
pip install musicalgestures
```

## Verification

Test the installation:

```python
import musicalgestures as mg

# Check the installed version
from importlib.metadata import version
print(version('musicalgestures'))

# Load example data
examples = mg.examples
print(f"Dance video: {examples.dance}")
print(f"Pianist video: {examples.pianist}")

# Basic functionality test
mv = mg.MgVideo(examples.dance)
print(f"Video loaded: {mv.filename}")
print(f"Duration: {mv.duration:.2f} seconds")   # .duration is seconds; .length is the frame count
```

## Troubleshooting

### Common Issues

#### 1. FFmpeg not found
```
Error: ffmpeg not found
```
**Solution**: Install FFmpeg following the instructions above.

#### 2. OpenCV import errors
```
ImportError: libGL.so.1: cannot open shared object file
```
**Solution** (Linux):
```bash
sudo apt install libgl1
```

#### 3. Permission errors on Windows
```
PermissionError: [WinError 5] Access is denied
```
**Solution**: Run terminal as Administrator or use `--user` flag:
```bash
pip install --user musicalgestures
```

#### 4. Jupyter Notebook integration
Jupyter notebooks may also need:
```bash
pip install jupyter ipywidgets
```

#### 5. Pose estimation in notebooks

The `pose()` workflow downloads its model weights on first use, either MediaPipe weights for the default backend, or the larger OpenPose Caffe weights when an OpenPose model (`'body_25'`/`'coco'`/`'mpi'`) is selected. In non-interactive environments such as notebooks, the download starts automatically without prompting for input. If CUDA-backed OpenCV DNN support is unavailable, OpenPose models fall back to CPU execution (MediaPipe runs on plain CPU regardless).

### Getting Help

For installation problems:

1. **Check the [GitHub Issues](https://github.com/fourMs/MGT-python/issues)** for known problems
2. **Create a new issue** with:
   - Operating system and version
   - Python version (`python --version`)
   - Complete error message
   - Installation method used

## Next Steps

After installation:

- [Quick Start](quickstart.md): the first five minutes, with the example videos
- [Examples](examples.md): sample code and the pictures it makes
- [Loading and Showing](user-guide/loading.md): the first page of the user guide
- [The wiki](https://github.com/fourMs/MGT-python/wiki): the course

## Performance Optimisation

### For Large Video Files

> GPU acceleration is not provided by the PyPI `opencv-python`/`opencv-contrib-python`
> wheels. They are CPU-only. The CUDA-accelerated paths (`flow.dense(use_gpu=True)`,
> `flow.sparse(use_gpu=True)`, `blur_faces(use_gpu=True)`, OpenPose `device='gpu'`) require an
> OpenCV built from source with CUDA. See [GPU / CUDA acceleration](#gpu-cuda-acceleration).

### Memory Management
Large videos need adequate RAM. Three practices help:
- Processing videos in chunks
- Using lower resolution for initial analysis
- Monitoring memory usage with `htop` or Task Manager
