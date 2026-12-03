# Documentation and wiki coherence sweep, 2026-12-03

A sweep of the README, the mkdocs site, the wiki and the tutorial notebook, so that a newcomer
from music, dance, psychology, the social sciences, health or sport, or programming finds one
route in and the same facts on every page. Little new material was added; one short "Words you
will meet" section on the Concepts page is the only new explanatory text. No code in
`musicalgestures/*.py` was touched. Nothing is pushed.

## What changed, and why

### One route in, the same on three front doors

- `README.md`: opens with what the toolbox is for, keyed on what the reader has (a video of
  people moving), with examples from several fields; states Python 3.10+ and the quoted
  `[pose]` extra; says what `mg.examples.dance` is; points to the Quick Start, the Concepts
  terms, the wiki (first, as the course) and the docs site. Removed bold inside a sentence, a
  contraction, spaced em dashes and a history sentence ("As the toolbox has grown, we split
  it").
- `docs/index.md`: new "What it is for" (plain words, examples from several fields, says Python
  is typed in a notebook) and "Start here" (Colab, install, Quick Start with the example
  videos, then the wiki as course and the site as reference). "Where to start, by field" now
  also covers dance and the performing arts, social sciences, and health and sport. The quick
  start code opened `dance.mp4`, a file the reader does not have; it now opens
  `mg.examples.dance`. "Learning path" was merged into "Start here". "Runtime behaviour"
  duplicated the installation page and was merged into it (the one fact missing there, that
  flow and face blurring run on the CPU by default, was added there). The software citation
  listed 5 of the 9 authors in `CITATION.cff`; it now lists all 9, as the README does.
- Wiki `Home.md`: new "Start here" with the same four steps, a pointer to the Concepts terms
  and the Gallery, and the sentence that no programming experience is assumed in the first
  chapters. Chapters 16 and 17 were missing from the chapter list and are now in it; the
  "newest chapter" paragraph (history) went. "Getting Started Options" pointed to the GitHub
  source of `docs/quickstart.md` and is now "Other ways in", pointing to the rendered site.
  The concept DOI on the wiki was `10.5281/zenodo.21949007`, the frozen lineage (CHANGELOG:
  frozen at 1.11.1); it is now `10.5281/zenodo.21965729`, as in `CITATION.cff` and the README.
  The chapter 13 line was a list of study names and abbreviations; it now says in plain words
  what the chapter holds (the study names remain in the chapter itself).

### Installation

- `docs/installation.md`: opens with the two things to install and what a terminal is called on
  each system; new section "Try it without installing: Google Colab"; Python from python.org or
  Anaconda; Windows FFmpeg via `winget install Gyan.FFmpeg` or Chocolatey, or by hand with a
  link to the wiki's step-by-step commands. The extras table lacked `yolo`, `rtmpose` and
  `motionvectors`, and said `[full]` covered five extras where `pyproject.toml` gives six; both
  corrected from `pyproject.toml`. Every install command with an extra is now quoted
  (`"musicalgestures[pose]"`), since zsh on macOS reads unquoted square brackets as a pattern.
  The broken anchor `#gpu--cuda-acceleration` (two places) is fixed. "From 1.11.0" (history)
  went. `libgl1-mesa-glx` no longer exists on current Ubuntu and Debian; the command is now
  `libgl1`. Title "Installation Guide" became "Installation", matching the nav.
- Wiki `0-‐-Installation.md`: Python 3.10 or newer (it said "Python 3"), a Colab section, the
  terminal named per system, a check step, first steps via the notebook or Quick Start, a
  `winget` route on Windows, quoted extras, "macOS" for "Mac OS", and a link to the docs page for
  every extra and for troubleshooting.

### Quick Start and examples

- `docs/quickstart.md`: an opening paragraph says this is the first five minutes, uses only the
  example videos, and where the terms are explained. Three code blocks used `examples.dance`
  without `mg.`, which raises `NameError`; fixed. QoM, CoM and AoM are spelled out at first use.
  The pose section says it needs the `[pose]` extra. "Core Concepts" (which clashed with the
  Concepts page) became "The two main classes". The Jupyter example drew an empty Matplotlib
  figure before showing a video; it now shows the motion video. Next Steps leads with the wiki
  and the Gallery.
- `docs/examples.md`: the comment "index 0 is horizontal, 1 is vertical" contradicted the
  Quick Start and the code; verified on the dance video that index 0 is `dancer_mgv.png`, the
  x-motiongram, and corrected. The space-time gallery captioned an image as
  `mv.stroboscope()`, a deprecated name; it now shows the `multishot(...)` call that makes the
  picture. The Gallery page and the gallery section on this page now point to each other. The
  pose-centre caption said "centre of mass"; `pose_center` centres on the overall landmark
  centroid, and the caption says so.
- `docs/gallery.md`, `docs/index.md`, `docs/installation.md`: "stroboscope" as a name for a
  picture became "multishot", so no page teaches the deprecated name.
- Code samples that opened `'dance.avi'`, a file that does not exist (`core-classes.md`,
  `pose-tracking.md`), or `'/path/to/video.avi'` (`audio-video.md`) now open the example
  videos. The `repr` shown in `core-classes.md` is now the real one (1571 frames, not 1572).
  Image alt texts "of dance.avi" became "of the dance example". Wiki chapter 1 named the
  example file `dance.avi`; it is `dancer.avi`.

### Terms and structure

- `docs/concepts.md`: new short section "Words you will meet" (motion video, motiongram,
  videogram, average image, quantity of motion with CoM and AoM, pose estimation and landmarks),
  linked from the README, the docs home, the Quick Start and the wiki Home. There was no
  glossary; this is six entries, not a new glossary.
- Page titles and nav now agree: "Installation", "Quick Start", "Examples", "Loading and
  Showing", "Audio–Video Analysis" (en dash, was "Audio-Video Processing & Analysis"),
  "People on Stage and Camera Motion". The nav uses "and" instead of "&" throughout. Link texts
  pointing to the renamed pages were updated.
- `mkdocs.yml`: `exclude_docs: README.md`, so `docs/README.md` (the landing page for browsing
  the folder on GitHub) no longer collides with `index.md`, which was one of the build
  warnings. `docs/README.md` now lists the pages in the order a newcomer meets them and points
  to the site and the wiki.
- Wiki chapter 17 had an H1 heading; removed. Bold inside a sentence removed in wiki chapters 5,
  12 and 17, `docs/user-guide/audio-video.md` and `docs/installation.md`. History phrasing
  removed in wiki chapters 4, 5 and 16 ("used to make", "absorbed", "added in 1.31.0").
- A wiki link to `_filter/#filter_frame` pointed to an anchor that does not exist; it is now
  `#musicalgestures._filter.filter_frame`.
- Tutorial notebook: the part headings read "Part 0 --- Setting up", which renders as three
  hyphens in Jupyter and on GitHub; they now read "Part 0: Setting up". Only those 8 lines
  changed, and the file still parses as JSON.

## What was verified, and how

- Version: `.venv/bin/python -c "import musicalgestures as mg; print(mg.__version__)"` gives
  1.32.0, from the editable checkout.
- Names: a script extracted every `mg.<name>` and every method or attribute called on a video,
  audio or result variable from the README, all docs pages outside the API folder, every wiki
  page and the notebook, and resolved each against the installed package and a loaded
  `MgVideo`. After the sweep, nothing unresolved remains apart from file extensions, a
  placeholder (`mg.new_feature` in `contributing.md`) and attributes set by an earlier call
  (such as `pose_trajectories_image`). No page teaches a deprecated alias outside the table of
  renamed attributes in `results.md` and the deprecation notes in wiki chapters 4 and 5.
  Signatures of the functions in the entry pages were read with `inspect.signature`
  (`MgVideo.__init__`, `motiongrams`, `motion`, `pose`, `pose_segments`, `tempo_similarity`,
  `resample`, `blur_faces`, `extract_pose_landmarks`, `MgAudio.spectrogram`, `tempogram`,
  `descriptors`, `MgList.as_figure` and others); the keyword arguments used match.
- Running: the first-five-minutes calls (`motiongrams()`, `duration`, `fps`, `average()`,
  `motion()` with its CSV, `audio.spectrogram()`) were run on copies of the two example
  videos in a scratch folder, with `DeprecationWarning` raised as an error. All ran; the
  motiongram order is `[dancer_mgv.png, dancer_mgh.png]`.
- Build: `mkdocs build --strict` failed before and after the sweep. Before: 373 warnings, of
  which 372 come from griffe reading docstrings in the code and 1 is the README/index
  collision; the broken installation anchor was reported as INFO. After: the 372 griffe
  warnings only; the collision and the anchor are gone. A non-strict `mkdocs build` succeeds,
  and CI (`.github/workflows/docs.yml`) builds non-strict.
- Links: a script checked every internal link between wiki pages, with anchors: 55 links, 0
  broken, no orphan page. Every link from the wiki and the README to the docs site (34 URLs,
  with anchors) was checked against the built site: 1 broken anchor, fixed. New anchors on the
  site (`#words-you-will-meet`, `#gpu-cuda-acceleration`, `#ffmpeg-required`,
  `#optional-dependencies-extras`) exist in the built pages. No wiki page starts with an H1.
- Not verified: the Colab notebook was not run in Colab, and the notebook was not executed;
  `winget install Gyan.FFmpeg` was not run on Windows.

## Found but not changed

1. The 372 griffe warnings. A trial with
   `docstring_options: {per_style_options: {google: {warn_missing_types: false}, numpy:
   {warn_missing_types: false}}}` in `mkdocs.yml` drops 342 of them (missing type annotations
   in docstrings) and leaves 30, which are real mismatches between docstrings and signatures in
   `_canvas`, `_correlate`, `_events`, `_fold` (4), `_levels` (5), `_masks`, `_motionvectors`,
   `_multishot` (2), `_posegram` (3), `_posetimeline`, `_pupillabs`, `_raster`, `_spacetime`
   (5), `_tracks` and `_videograms` (2). [I recommend adding that option, fixing the 30
   docstrings at the next toolbox change, and then making the docs CI build strict, so a broken
   link fails the build.]
2. `docs/superpowers/specs/2026-08-28-pose-timeline-design.md` is a design note published on
   the site at its own URL but outside the nav. [I recommend moving it to `plans/`, where the
   other design notes are.]
3. 57 API pages are outside the nav; all but `_masks.md` and `_posegram.md` are linked from
   Complete Reference (`MODULES.md`), and those two are in the nav. `cli.md` and
   `musicalgestures/examples/*.md` are outside both. [I recommend adding `cli.md` to the
   Reference section, since the command-line tool is a documented extra, and leaving the
   rest.]
4. `docs/installation.md` names macOS 10.14+ and Windows 10+, which I could not verify against
   the current OpenCV and MediaPipe wheels, and recommends `pip install mkl` for speed, which
   does not speed up NumPy from PyPI. [I recommend "recent versions of Windows, macOS and
   Linux" and deleting the `mkl` block.]
5. Wiki `0-‐-Installation.md` asks Linux users to install GStreamer plugins for H.264. The pip
   OpenCV wheels read video through FFmpeg, so this may be obsolete. [I recommend checking on a
   clean Ubuntu machine and removing it if the examples run without it.] Left by decision.
6. Single em dashes used as list separators or asides remain throughout the user guide and the
   wiki (hundreds, many in code comments). I fixed them only on the entry pages and where I
   edited a sentence. [I recommend a separate mechanical sweep, with code comments left alone.]
7. `docs/examples.md` numbers its examples 1 to 8, then 8b, 8c, 8d, 12b, then 9 to 12. [I
   recommend dropping the numbers and keeping the titles; no page links to them.]
8. Wiki chapter titles and docs page titles differ for the same topic ("Video‐based
   Processes" and "Video Analysis", "Pose and Motion Capture" and "Pose Tracking"). Renaming
   wiki pages changes their URLs. [I recommend leaving them; both are linked from each other.] Left by decision.
9. The wiki Home section "Functionality" divides the toolbox into three categories
   (preprocessing, visualisation, processing) that no other page uses. [I recommend deleting
   it, since "The course, chapter by chapter" now does that job.]
10. Several user-guide pages (`sound-movement-toolkit.md`, `results.md`, `core-classes.md`)
    assume NumPy and pandas without saying so. The docs home now says which pages are for
    programmers. [I recommend one sentence at the top of each of those three pages saying that
    they assume NumPy arrays and pandas DataFrames.]

## Carried out on 2026-12-03 (afternoon)

The items of "Found but not changed" that ARJ approved, each as its own commit. Nothing is
pushed.

1. `mkdocs.yml` gives the mkdocstrings handler `warn_missing_types: false` for the Google and
   NumPy styles. That left 30 warnings, all one kind: a docstring entry naming several
   parameters at once (`start, end`, `width, height`, `bins, cmap, dpi, **estimate`) or, in
   `PupilRecording`, several attributes. Each entry is now split into one per parameter, checked
   against `inspect.signature` of the function; where the old entry gave defaults, the split
   entries give the same ones. Only docstrings changed. `mkdocs build --strict` passes with 0
   warnings (372 before the option, 30 after it), and `.github/workflows/docs.yml` now builds
   with `--strict`, so a broken link or a docstring that names a parameter the signature lacks
   fails CI. The tests of the 19 modules touched pass (164 tests); the full suite gives 1279
   passed and 7 skipped. CHANGELOG has a line under Unreleased.
2. The pose-timeline design note is now `plans/2026-08-28-pose-timeline-design.md`, moved with
   `git mv`; `docs/superpowers/` is gone. Nothing linked to it. `plans/2026-07-25-remap360.md`
   pointed to its spec through the old `docs/superpowers/` path and now names
   `plans/2026-07-25-gopro-max-support-design.md`.
3. `cli.md` is in the Reference section of the nav, as "Command line", before Complete
   Reference.
4. `docs/installation.md` says the toolbox runs on recent versions of Windows, macOS and Linux;
   the `pip install mkl` block is deleted.
5. Left by decision: the GStreamer note in wiki `0-‐-Installation.md` stays.
6. Dash sweep, one commit in each repository. Lone em dashes became a colon (after a term or a
   link in a list, before an explanation), a comma or ", which" (before an aside), or a full
   stop; spaced hyphens used as separators (the dependency list, the output-file list, the wiki
   chapter list) became colons; spaced triple hyphens used as a pair became an unspaced em-dash
   pair. Code blocks, inline code, code comments, quotations and the API pages were not
   touched. Counts, in prose outside code blocks and inline code, of lines with exactly one em
   dash and of lines with a spaced dash: site pages 67 and 20 before, 0 and 0 after; wiki 174
   and 25 before, 16 and 0 after. The 16 wiki lines are eight em-dash pairs whose two halves
   fall on consecutive lines of hard-wrapped prose. Counted by paragraph, those with an odd
   number of em dashes went from 67 to 0 on the site and from 159 to 0 in the wiki.
7. `docs/examples.md` headings no longer carry numbers ("Example 1:" to "Example 12:", 8b, 8c,
   8d, 12b) or the "Example:" prefix; the titles are kept. No page linked to them by number or
   anchor; the only links into the page are to `#the-two-example-videos`, which is unchanged.
8. Left by decision: wiki and site page titles stay as they are.
9. The "Functionality" section of the wiki Home is deleted; no page linked to its anchor.
10. `sound-movement-toolkit.md`, `results.md` and `core-classes.md` open with one sentence
    saying that the page assumes NumPy arrays and pandas DataFrames, linking to "NumPy for
    absolute beginners" and "10 minutes to pandas" (both URLs return 200).

Verified at the end: `mkdocs build --strict` passes with 0 warnings; the wiki link check finds
55 internal links, 0 broken, no orphan page; no site page links to an anchor of
`examples.md` other than `#the-two-example-videos`.

## Pages before and after

The set of pages is the same before and after; no page was added, deleted or moved. Titles
that changed are marked with an arrow.

### Documentation site (nav order)

| Page | Covers | For |
|---|---|---|
| Home (`index.md`) | what the toolbox is for, start here, by field, a first look, features, citing | everyone |
| Start / Installation (`installation.md`), "Installation Guide" → "Installation" | Python, FFmpeg per system, Colab, extras, GPU, troubleshooting | everyone |
| Start / Quick Start (`quickstart.md`), "Quick Start Guide" → "Quick Start" | first five minutes with the example videos, then the main workflows | newcomers |
| Start / Gallery (`gallery.md`) | every picture, linked to its page | newcomers who know the picture, not the name |
| Start / Examples (`examples.md`), "Examples and Tutorials" → "Examples" | the two example videos, worked examples, gallery of outputs | newcomers to intermediate |
| Concepts (`concepts.md`) | words you will meet; motion/action/gesture and position/posture/pose; QoM; ways of looking; effort; detectors; links to each field's literature | everyone, especially non-programmers |
| Ways of looking / Loading and Showing (`user-guide/loading.md`), "Loading and Showing Videos" → "Loading and Showing" | loading, showing, metadata, frame rate | all users |
| Ways of looking / Preprocessing | trim, crop, resample, output names | all users |
| Ways of looking / Video Analysis | choosing a method, every video analysis | all users |
| Ways of looking / Working with Results | result objects, saving, chaining, renamed attributes | users who script |
| Measuring and segmenting / Pose Tracking | pose extraction, visualisations, postures, mocap | all users |
| Measuring and segmenting / Audio Analysis | waveform to self-similarity, audio descriptors | all users |
| Measuring and segmenting / Audio–Video Analysis, "Audio-Video Processing & Analysis" → "Audio–Video Analysis" | sonification, warping, tempo similarity, synchrony, coupling | music and dance researchers |
| Measuring and segmenting / Sound–Movement Analysis Toolkit | array-level functions | programmers, movement scientists |
| Measuring and segmenting / Eye Tracking, Events and the Canvas | Pupil Labs import, event alignment, painting as a time series | specialists |
| Measuring and segmenting / People on Stage and Camera Motion, "People on stage and camera motion" → title case | counting performers, masks, camera cuts and PTZ | concert and lecture recordings |
| Reference: Overview, Core Classes, 38 module pages in six groups, Complete Reference (`MODULES.md`) | the API | programmers |
| Development: Contributing, Testing, Releasing | the workshop | contributors |
| Outside the nav: 57 module pages, `cli.md`, `musicalgestures/examples/*.md`, `superpowers/specs/…`; `README.md` now excluded from the site | | |

Nav section labels "Measuring & segmenting" and "Annotating & interpreting" became "Measuring
and segmenting" and "Annotating and interpreting".

### Wiki

| Page | Covers | For |
|---|---|---|
| Home | what it is, start here, the course chapter by chapter, other ways in, related toolboxes, citing | everyone |
| 0 Installation | Colab, Python, FFmpeg per system, pose models, extras | newcomers who have not installed a Python package |
| 1 Video Basics | what a video file is, recording advice | newcomers |
| 2 Loading and showing videos | `MgVideo`, `show()`, `info()` | newcomers |
| 3 Preprocessing | trim, crop, rotate, resample | newcomers |
| 4 Video‐based Processes | the ways of looking and motion analysis | all users |
| 5 The Effects of Filtering | thresholds, filters, multishot readings | all users |
| 6 Figures, Images, Lists | result objects | users who script |
| 7 Chaining | chaining methods | users who script |
| 8 Output File Names | target names and overwriting | all users |
| 9 Audio‐based Processes | audio analysis | all users |
| 10 Pose and Motion Capture | pose, trajectories, mocap I/O | all users |
| 11 Pulse, Cycles and Alignment | peaks, cycles, lead and lag | researchers |
| 12 Segmentation and Annotation | long recordings into annotatable units | researchers |
| 13 Motion, Audio and Posturography Toolkit | array-level functions | programmers, movement scientists |
| 14 Working with ambiscape | joint audio–video sessions | researchers with field recordings |
| 15 360 Video Anglegrams and AEM | 360 video | specialists |
| 16 Eye Tracking, Events and the Canvas | eye tracker, event tests, painting | specialists |
| 17 People on Stage and Camera Motion | performers and camera motion | concert and lecture recordings |
| _Footer | lab credit line | |

`mds_to_pdf.sh` in the wiki repository is a script, not a page.
