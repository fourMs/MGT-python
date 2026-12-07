# Sound–Movement Analysis Toolkit

Alongside the `MgVideo`/`MgAudio` methods, MGT-python has a lower-level toolkit of
plain-numpy sound–movement analysis functions. They operate directly on arrays (onset times,
trajectories, waveforms) with no video decoding or rendering, and all of them are
importable from `musicalgestures` except where noted. The explanations are in
[chapter 11](https://github.com/fourMs/MGT-python/wiki/11-%E2%80%90-Pulse,-Cycles-and-Alignment)
and
[chapter 13](https://github.com/fourMs/MGT-python/wiki/13-%E2%80%90-Sound%E2%80%93Movement-Analysis-Toolkit)
of the wiki course.

The examples assume familiarity with NumPy arrays and pandas DataFrames, which [NumPy for absolute beginners](https://numpy.org/doc/stable/user/absolute_beginners.html) and [10 minutes to pandas](https://pandas.pydata.org/docs/user_guide/10min.html) introduce.

## Peak-picking core

```python
from musicalgestures import pick_peaks

idx = pick_peaks(qom_curve, fs=30.0, rel_threshold=0.4, min_interval=0.2)
```

`pick_peaks()` is the single adaptive peak-picker shared by the event detectors in `_pulse`
and `_audiofeatures`. It returns integer sample indices. Suitable values differ by signal
type, so tune the parameters. The docstring records the defaults as
provisional.

![Strokes, cycle intervals and a fitted accelerando](../images/examples/pulse_accelerando.png)

## Pulse and cycle segmentation

```python
import numpy as np
from musicalgestures import segment_cycles, cycle_table, fit_accelerando

onsets = np.array([0.10, 0.34, 1.02, 1.24, 1.85, 2.02, 2.55, 2.68])   # seconds
cycles = segment_cycles(onsets)                 # list[Cycle]
table = cycle_table(cycles, clip_id='take01')   # per-cycle DataFrame (t, ioi, n_strokes, ...)
ioi0, t_double, r2 = fit_accelerando(table['t'], table['ioi'])
```

`segment_cycles()` groups onsets into stroke cycles by dynamic programming, `cycle_table()`
tabulates per-cycle metrics, and `fit_accelerando()` fits an exponential accelerando.
`motion_onsets()` returns the steepest sustained rises of a motion signal, for correlating
motion with the cycles.

![Pulse and cycle segmentation](../images/examples/pulse_segmentation.gif)

## Aligning sound and motion

```python
from musicalgestures import xcorr_lag, anchor_and_match, offset_stats

lag, r = xcorr_lag(audio_envelope, motion_envelope, fs=25.0, max_lag=1.5)
offsets = anchor_and_match(impact_times, audio_onset_times, window=0.15)
stats = offset_stats(offsets)
```

`xcorr_lag()` returns `(lag, r)`, where a positive lag means the second signal happens after
the first. `sliding_correlation()` gives a windowed correlation profile, and
`envelope_agreement()` scores agreement among N parallel envelopes.

![Cross-correlation of two signals and the lag it finds](../images/examples/alignment_xcorr.gif)

## Quantity-of-motion cores

```python
from musicalgestures import band_limited_qom, accel_to_speed

speed, fs_out = band_limited_qom(marker_xyz, fs=100.0)   # 0.2–5 Hz band
qom_speed = accel_to_speed(accel_xyz, fs=100.0)          # speed series (m/s)
```

Implemented in [micromotion](https://github.com/fourMs/micromotion) and re-exported here.
Micromotion's documentation is the signature reference. Never average the raw acceleration
magnitude, which measures calibration, not motion. [Chapter 13 of the wiki](https://github.com/fourMs/MGT-python/wiki/13-%E2%80%90-Sound%E2%80%93Movement-Analysis-Toolkit#the-trap-averaging-the-raw-acceleration-magnitude)
shows why.
For the pose-specific `pose_qom()`/`body_scale()`/`normalized_qom()` see
[Pose Tracking](pose-tracking.md#derived-signals).

![Quantity of motion per grid cell on the dance example](../images/examples/grid_qom.gif)

## Audio feature extraction

```python
from musicalgestures import rms_envelope, energy_onsets, t60_backward_decay

env, rate = rms_envelope(y, sr, window=0.02)
onsets = energy_onsets(y, sr)          # onset times (s) from the RMS envelope
t60, span = t60_backward_decay(y, sr)  # reverberation time
```

These Scipy-only features complement the librosa-based `MgAudio` methods, together with
`spectral_flux()`, `spectral_flux_onsets()`, and `attack_spectral_centroid()`.
`energy_onsets()` is reliable for discrete strokes but over-fragments sustained rolls.

## Postural sway metrics

```python
from musicalgestures import cop_sway_metrics

metrics = cop_sway_metrics(cop_xy, fs=100.0)   # cop_xy: (T, 2) array [ML, AP], mm
print(metrics['path_len'], metrics['area95'], metrics['ap_ml_sd_ratio'])
```

Returns CoP path length and rate, the 95% confidence-ellipse area, ML/AP ranges, SDs and
their ratios, and mean sway frequency per axis (Prieto et al., 1996). The complexity and direction measures
(`stabilogram_diffusion()` after Collins & De Luca, 1993; `dfa()` after Peng et al., 1994;
`sample_entropy()` after Richman & Moorman, 2000; `sway_orientation()`, ...) are
implemented in micromotion and re-exported here.

![Sway metrics on a centre-of-pressure path](../images/examples/posturography.gif)

## Physiology features

```python
from musicalgestures import respiration_rate, spectral_band_fractions

resp = respiration_rate(breathing_waveform, fs=25.0)   # {'rate_bpm', 'times_s', 'median_bpm'}
fractions = spectral_band_fractions(
    chest_qom, fs=25.0, bands={'cardiac': (0.9, 1.3), 'resp': (0.12, 0.5)})
```

`respiration_rate()` gives a windowed breathing rate in breaths/min, and
`spectral_band_fractions()` gives the fraction of Welch power in each caller-supplied named
band.

## Pose-landmark trajectories

The array-level pose workflow (`extract_pose_landmarks()`, `limb_speed_from_landmarks()`,
`impact_events()`) and the motion-capture readers (`read_qtm_tsv()`,
`compare_modality_envelopes()`) are on [Pose Tracking](pose-tracking.md#mocap-io).

![The dancer's wrist speed, and the candidate impacts found at peaks of wrist acceleration](../images/examples/dancer_limb_speed_impacts.png)

## Numpy-level motiongram data

```python
from musicalgestures import motiongram_data

mgy = motiongram_data(frames, orientation='y')   # y-motiongram: image row against time
mgx = motiongram_data(frames, orientation='x')   # x-motiongram: image column against time
```

`motiongram_data()` (in `_motionanalysis`) computes a motiongram as a plain numpy array from
a stack of greyscale frames, the data counterpart of `MgVideo.motiongrams()`'s rendered
images. Both orientations return time along the second axis; [Motiongram names](../concepts.md#motiongram-names)
compares the two.

![Motiongram data of the dance example, in both orientations](../images/examples/motiongram_orientation.gif)

## Further

- [Chapter 11: Pulse, Cycles and Alignment](https://github.com/fourMs/MGT-python/wiki/11-%E2%80%90-Pulse,-Cycles-and-Alignment): the course treatment of peak-picking, cycle segmentation and the alignment of sound and motion
- [Chapter 13: Sound–Movement Analysis Toolkit](https://github.com/fourMs/MGT-python/wiki/13-%E2%80%90-Sound%E2%80%93Movement-Analysis-Toolkit): the course treatment of QoM, audio features, sway and physiology
- API reference: [`_peaks`](../musicalgestures/_peaks.md), [`_pulse`](../musicalgestures/_pulse.md), [`_alignment`](../musicalgestures/_alignment.md), [`_qom`](../musicalgestures/_qom.md), [`_posture`](../musicalgestures/_posture.md), [`_physio`](../musicalgestures/_physio.md), [`_audiofeatures`](../musicalgestures/_audiofeatures.md), [`_mocap`](../musicalgestures/_mocap.md), [`_motionanalysis`](../musicalgestures/_motionanalysis.md)

## References

- Camurri, A., Mazzarino, B., & Volpe, G. (2004). Analysis of Expressive Gesture: The EyesWeb Expressive Gesture Processing Library. In *Gesture-based Communication in Human-Computer Interaction, LNAI 2915* (pp. 460–467). Berlin Heidelberg: Springer-Verlag. http://link.springer.com/chapter/10.1007/978-3-540-24598-8_42
- Collins, J. J., & De Luca, C. J. (1993). Open-loop and closed-loop control of posture: A random-walk analysis of center-of-pressure trajectories. *Experimental Brain Research*, 95(2), 308–318. https://doi.org/10.1007/BF00229788
- González Sánchez, V. E., Żelechowska, A., & Jensenius, A. R. (2018). Correspondences Between Music and Involuntary Human Micromotion During Standstill. *Frontiers in Psychology*, 9, 1382. https://doi.org/10.3389/fpsyg.2018.01382
- González Sánchez, V. E., Żelechowska, A., & Jensenius, A. R. (2020). Analysis of the Movement-Inducing Effects of Music through the Fractality of Head Sway during Standstill. *Journal of Motor Behavior*, 52(6), 734–749. https://doi.org/10.1080/00222895.2019.1689909
- Jensenius, A. R., Bjerkestrand, K. A. V., & Johnson, V. (2014). How still is still? Exploring human standstill for artistic applications. *International Journal of Arts and Technology*, 7(2/3), 207–222. https://doi.org/10.1504/IJART.2014.060943
- Peng, C.-K., Buldyrev, S. V., Havlin, S., Simons, M., Stanley, H. E., & Goldberger, A. L. (1994). Mosaic organization of DNA nucleotides. *Physical Review E*, 49(2), 1685–1689. https://doi.org/10.1103/PhysRevE.49.1685
- Prieto, T. E., Myklebust, J. B., Hoffmann, R. G., Lovett, E. G., & Myklebust, B. M. (1996). Measures of postural steadiness: differences between healthy young and elderly adults. *IEEE Transactions on Biomedical Engineering*, 43(9), 956–966. https://doi.org/10.1109/10.532130
- Riaz, M., Upham, F., Burnim, K., Bishop, L., & Jensenius, A. R. (2023). Comparing inertial motion sensors for capturing human micromotion. *Proceedings of the sound and music computing conference 2023*. https://doi.org/10.5281/zenodo.8316051
- Richman, J. S., & Moorman, J. R. (2000). Physiological time-series analysis using approximate entropy and sample entropy. *American Journal of Physiology-Heart and Circulatory Physiology*, 278(6), H2039–H2049. https://doi.org/10.1152/ajpheart.2000.278.6.H2039
