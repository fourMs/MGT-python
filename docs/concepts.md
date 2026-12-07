# Concepts

The toolbox is organised around a small set of ideas from music and movement research.
The function names follow these ideas, and the terms connect to the literature of music
research, psychology, human movement science and computer science.

## Terms

A handful of terms appear on almost every page. They are explained further down or on the
linked pages.

- **Motion video**: a video of what changed from one frame to the next. Everything that
  stands still turns black, and everything that moves shows up as a bright outline.
- **Motiongram**: one image that shows a whole motion video over time. Each frame of the
  motion video is squeezed into a single line, and the lines are laid side by side, so
  a lifted arm becomes a streak, much as a spectrogram shows sound over time. A
  motiongram is named by the position it keeps: the x-motiongram keeps horizontal
  position, the y-motiongram vertical position. The two are compared in
  [Motiongram names](#motiongram-names).
- **Videogram**: the same squeezing done to the original video, so the picture shows what
  the camera saw, compressed into one image.
- **Average image**: all frames of a video blended into one, like a long-exposure
  photograph. What held still is sharp, and what moved is a blur.
- **Quantity of motion (QoM)**: one number per frame saying how much changed, computed
  from the motion video or from body landmarks. Two companions come with it in the
  toolbox's output: the centroid of motion (CoM), which is where in the frame the change
  is centred, and the area of motion (AoM), which is the box that encloses it.
- **Pose estimation**: a machine-learning model that finds points on the body, such as
  wrists, elbows and knees, in every frame of an ordinary video. The points are called
  landmarks, and their positions over time are landmark trajectories. See
  [Pose estimation, and swapping detectors](#pose-estimation-and-swapping-detectors)
  below and the [Pose Tracking](user-guide/pose-tracking.md) page.
- **Landmark, keypoint, marker**: three names for one tracked point on the body. The
  text says landmark. Function and parameter names also say keypoint
  (`keypoint_trajectories()`) or marker (`marker_history`), and in motion capture the
  point is a reflective marker on the skin.
- **Threshold**: the smallest change between frames that counts as motion. Sensor noise
  makes every pixel flicker a little, and the threshold keeps that flicker out of the
  motion video and the measurements. [The Effects of Filtering](https://github.com/fourMs/MGT-python/wiki/05-%E2%80%90-The-Effects-of-Filtering)
  shows what it does in pictures.
- **Spectrogram**: a picture of sound with time along one axis and frequency along the
  other, brighter where there is more energy. See [Audio Analysis](user-guide/audio-analysis.md).
- **Optical flow**: the direction and speed of motion at points in the frame, estimated
  from consecutive frames. Sparse flow follows a few points, dense flow covers every pixel.
- **Result objects**: what an analysis hands back. `MgVideo` is a video, `MgAudio` a
  sound, `MgImage` a saved picture, `MgFigure` a plot together with the numbers behind it,
  and `MgList` several of these at once. See [Working with Results](user-guide/results.md).

The [Gallery](gallery.md) shows a picture of each.

## Motiongram names

A motiongram is named by the image axis whose position it keeps. The other axis is averaged
away, and time takes its place.

| Name | Position kept | Motion it shows | Shape of the picture | File suffix | `show()` key |
|---|---|---|---|---|---|
| x-motiongram | horizontal (image column against time) | sideways travel | one row per frame, time running downward, as wide as the video; tall once the clip has more frames than the video has columns | `_mgv.png` (`_mgx_ffmpeg.png` from `motiongrams_ffmpeg()`) | `'vertical'`, `'mgv'` or `'mgx'`; item 0 of `motiongrams()` |
| y-motiongram | vertical (image row against time) | up-and-down motion | one column per frame, time running to the right, as high as the video; wide once the clip has more frames than the video has rows | `_mgh.png` (`_mgy_ffmpeg.png` from `motiongrams_ffmpeg()`) | `'horizontal'`, `'mgh'` or `'mgy'`; item 1 of `motiongrams()` |

The file suffixes and the `show()` keys `'vertical'` and `'horizontal'` name the direction
time runs in the picture, not the motion shown. The `orientation` argument of
`motiongram_data()` takes `'x'` or `'y'`; its deprecated values `'vertical'` and
`'horizontal'` name the motion shown, so `'vertical'` there means the y-motiongram. The
array `motiongram_data()` returns has time along its second axis for both orientations.
`motion()` keeps the two pictures as `motiongram_x_image` and `motiongram_y_image`.
Videograms follow the same names and suffixes (`_vgv.png`, `_vgh.png`).

## Two rows, three levels

The toolbox describes movement at three levels. Motion is continuous displacement in
space over time, and is what the tools measure: quantity of motion, optical flow,
landmark trajectories. An action is a segment of motion with a beginning and an end,
such as a drum stroke or a reach for a cup. A gesture is an action carrying meaning,
and meaning is not a property of the signal, so gestures are interpreted rather than
detected.

Bodies that are not moving need the same three levels, and the words are position,
posture, and pose.

Position is the measured level: where a point is in space. A pose-estimation model
returns positions, for example 33 landmark coordinates per frame, and nothing more.
The name "pose estimation" is the computer-vision convention and is kept in function
names such as `pose()` and `posegram()`. In the terms used here, these functions
return landmark positions.

Posture is a configuration: how the parts of the body are placed relative to each
other, with the location in the room taken out. Standing, sitting, and kneeling are
postures, and so is the shape of a hand on a keyboard. Turning positions into a
posture requires a choice of segments and reference frame, which is what
`pose_center()` does when it removes absolute position and keeps the relative
configuration. A posture is to position what an action is to motion: a chunk that a
person would name.

Pose is a posture with meaning, typically assumed for an observer. A static thumbs-up
is a pose, and lifting the hand to show the thumb is a gesture. A breaker's freeze is
a pose timed to the music. Like gestures, poses have to be interpreted, so the toolbox
measures positions, segments postures, and only ever proposes poses.

| | measured | segmented | interpreted |
|---|---|---|---|
| dynamic | motion | action | gesture |
| static | position | posture | pose |

The two rows run through the whole toolbox. The measured level is quantitative and
automatic. The segmented level is where analysis choices enter: a threshold cuts
motion into actions (`actions_from_motion()`), a stability criterion cuts landmark
trajectories into postures (`postures_from_pose()`). The interpreted level belongs to
the human analyst, and the toolbox supports it with annotation tools and with labels
that recognisers may *propose* on actions and postures, never decide.

Two neighbouring fields use these words differently. Movement science treats posture as an actively
regulated process, which is why the balance functions in `_posture` quantify the
small movements of holding a posture rather than the posture itself. And in Movement
Pattern Analysis, posture means a movement of the whole body as opposed to a body
part (Lamb 1965), a dynamic sense unrelated to the static one used here.

## Quantity of motion, and what it can claim

Quantity of motion (QoM) is the toolbox's basic measured signal: how much motion
there is at each moment, computed from pixel differences or from landmark
trajectories. It is deliberately simple, and it measures activation, not quality. A
dancer using the whole body reads high in QoM whether the movement is heavy or
weightless, bound or free, and nothing in the number distinguishes those. Where the
analysis needs quality, QoM is the substrate and a human judgement, or the effort
layer, sits on top of it.

## Ways of looking

The oldest layer of the toolbox turns video into images made for human looking:
average images, motion videos, motiongrams, videograms, history videos, and the
space-time displays. They are tools for a qualitative practice, in which the
researcher looks at a recording from a different temporal or spatial perspective and
sees something the running video hides. A motiongram compresses an hour of dance into
one image in which a lifted arm is a visible streak. That is a different kind of claim
than a number, and often the more useful one. The quantitative and qualitative
approaches are both first-class here. Computation supplies contours and pictures for
the looking, and does not replace it.

## Movement quality: the effort layer

Laban Movement Analysis is an observational language for movement quality, and its
effort factors (time, weight, space, flow) name what QoM cannot: how a movement is
performed, not how much of it there is. The toolbox's effort layer computes
continuous, mover-relative indices as reading aids for that qualitative system. The
indices are scaled to the mover's own range, they output contours, not categories,
and anything affective remains the analyst's inference. Video alone under-determines some factors (weight especially wants dynamic
and physiological channels), so the weight index should be read as a kinetic proxy.

## Pose estimation, and swapping detectors

Several detectors can supply landmark positions: MediaPipe, the YOLO family, OpenPose
models, RTMPose. They differ in skeleton layout, and the toolbox recognises the
topology by landmark count, so the higher-level analysis is the same whichever
detector produced the data. All detectors return positions in the sense above.
Postures and poses are made from them by the segmentation and interpretation layers,
not by the detector. Detector output also trembles, and the posture
segmentation is built to tell a detector trembling from a body moving.

## Related fields

- **Music research.** The motion/action/gesture levels come from the musical-gestures
  literature (Jensenius et al., 2010; Jensenius, 2022). Godøy's coarticulation work (Godøy et al., 2010) ties postures to action chunking as
  goal postures. The visualisation tradition descends from the motiongram work
  (Jensenius, 2007).
- **Psychology.** What this toolbox calls posture is the static configuration that
  psychology measures as the bodily channel of expression (De Gelder, 2006). What it
  calls a pose corresponds to a deliberately produced display, as in posed versus
  spontaneous expressions. Annotation, co-occurrence, and the segmentation layers are
  the bridge from video to codeable units.
- **Human movement science.** The countable, configurational sense of posture used
  here matches ISO 11226 ("position of body segments and joints"). Postural control
  and sway live in the balance functions, which quantify the dynamics of maintaining
  quiet stance (Prieto et al., 1996). Landmark trajectories from video are positions
  in the kinematic sense and can feed other analysis pipelines directly.
- **Computer science.** Pose estimation output sits at the measurement level.
  Recognition hierarchies (action primitives, actions, activities) map onto the
  segmented and interpreted levels, with the caveat that this toolbox keeps
  segmentation and recognition deliberately apart, and treats meaning as out of scope
  for classifiers.

## References

- De Gelder, B. (2006). Towards the neurobiology of emotional body language. *Nature Reviews Neuroscience*, 7(3), 242–249. https://doi.org/10.1038/nrn1872
- Godøy, R. I., Jensenius, A. R., & Nymoen, K. (2010). Chunking in Music by Coarticulation. *Acta Acoustica United with Acoustica*, 96(4), 690–700. https://doi.org/10.3813/AAA.918323
- Jensenius, A. R. (2007). *Action–Sound: Developing Methods and Tools to Study Music-Related Body Movement* [PhD thesis]. University of Oslo. http://urn.nb.no/URN:NBN:no-18922
- Jensenius, A. R., Wanderley, M. M., Godøy, R. I., & Leman, M. (2010). Musical gestures: Concepts and methods in research. In R. I. Godøy & M. Leman (Eds.), *Musical gestures: Sound, movement, and meaning* (pp. 12–35). Routledge. http://urn.nb.no/URN:NBN:no-62321
- Jensenius, A. R. (2022). *Sound actions: Conceptualizing musical instruments*. MIT Press. https://mitpress.mit.edu/9780262544634/sound-actions/
- Prieto, T. E., Myklebust, J. B., Hoffmann, R. G., Lovett, E. G., & Myklebust, B. M. (1996). Measures of postural steadiness: differences between healthy young and elderly adults. *IEEE Transactions on Biomedical Engineering*, 43(9), 956–966. https://doi.org/10.1109/10.532130
