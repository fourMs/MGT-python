# Audio Analysis

Waveforms, spectrograms and the other audio pictures show the sound of a recording, so that it can be read beside the motion. The audio methods sit on `MgVideo.audio` and `MgAudio`. They return an `MgFigure`, save a PNG alongside the source file, and accept a `title` argument. The full tutorial is [chapter 9 of the wiki](https://github.com/fourMs/MGT-python/wiki/09-%E2%80%90-Audio%E2%80%90based-Processes).

```python
import musicalgestures as mg

audio = mg.MgVideo(mg.examples.dance).audio      # the sound of the bundled dance video
audio = mg.MgVideo('/path/to/video.avi').audio   # or of another video
audio = mg.MgAudio('/path/to/audio.mp3')         # or an audio file directly
```

## Waveform

```python
audio.waveform().show()
audio.waveform(raw=True)                    # raw sample values
audio.waveform(colored=True, cmap='jet')    # spectral-centroid colouring
```

Amplitude over time. `colored=True` draws the envelope coloured by spectral centroid. Any Matplotlib colormap name works for `cmap`.

![Waveform of the dance example's audio](../images/examples/waveform.png)

## Spectrogram

```python
audio.spectrogram().show()
audio.spectrogram(raw=True)
```

Mel spectrogram of frequency content over time.

![Mel spectrogram of the dance example's audio](../images/examples/spectrogram.png)

## Timbre over time (MFCC)

```python
audio.mfcc(n_mfcc=20).show()
coeffs = audio.mfcc(autoshow=False).data['mfcc']   # numpy array (n_mfcc, frames)
```

Mel-frequency cepstral coefficients: the spectral envelope, the measured counterpart of timbre. The coefficient matrix is in the figure's `.data`.

![MFCC of the dance example's audio](../images/examples/mfcc.png)

## Pitch classes over time (chromagram)

```python
audio.chromagram().show()
audio.chromagram(chroma_type='stft', norm=2, cmap='viridis')
chroma_data = audio.chromagram().data['chroma']    # shape (12, n_frames)
```

Energy on the 12 pitch classes over time. `chroma_type` selects the algorithm: `'cqt'` (default, the constant-Q transform of Brown, 1991, good for low frequencies), `'stft'` (fast), `'cens'` (largely invariant to timbre and dynamics). `norm=None` disables normalisation.

![Chromagram of the dance example's audio](../images/examples/chromagram.png)

## Separating harmonic and percussive sound (HPSS)

```python
audio.hpss(residual=True).show()
```

Harmonic Percussive Source Separation via median filtering. `residual=True` adds a third component between the two.

![Harmonic and percussive parts of the pianist's audio, as two mel spectrograms](../images/examples/audio_hpss.png)

## Tempogram

```python
audio.tempogram().show()
audio.tempogram(onset_strength=False)   # single panel, no onset-strength strip
```

Rhythmic periodicity from onset strength, with the estimated tempo in the plot title (e.g. `estimated tempo = 112.3 BPM`).

![Tempogram of the dance example's audio](../images/examples/tempogram.png)

## Tempo and beat tracking

```python
t = audio.tempo()
print(t.data['tempo'], t.data['beat_times'], t.data['beat_regularity'])
```

Waveform with beat markers, with the numbers in `.data`. Keys: `tempo`, `beat_times`, `ibi`, `beat_regularity`, `beat_phases`, `deviations_s`, `R_beat`, `mu_beat`, `T_fit`, `t0_fit`, `p_rayleigh`.

![Tempo and beat tracking of the dance example's audio](../images/examples/tempo.png)

## Beat statistics

```python
audio.beat_statistics().show()          # always the audio track
mv.beat_statistics(source='audio')      # on MgVideo the default is source='motion'
```

Circular statistics of beat-timing consistency (polar phase histogram, `R`, Rayleigh p-value). Each beat is measured against a local grid through the four beats on either side, so a slow change of tempo is not counted as timing deviation. It needs at least four detected beats. On `MgVideo` the default `source='motion'` analyses onsets in the quantity of motion, not the audio.

![Beat statistics of the pianist example: beat phase and each beat's deviation from a local grid](../images/examples/audio_beat_statistics.png)

## Self-Similarity Matrix (SSM)

```python
audio.ssm(features='spectrogram').show()
audio.ssm(features='chromagram', cmap='magma', norm=2)
```

Repeating structure from `'spectrogram'`, `'chromagram'`, or `'tempogram'` features. For SSMs on visual features see [Video Analysis](video-analysis.md#self-similarity-matrix-ssm).

![Tempogram of the pianist's audio and its self-similarity matrix, in which the passages near 10 s and 27 s resemble each other](../images/examples/audio_ssm.png)

## Audio descriptors

```python
audio.descriptors().show()
audio.descriptors(save_data=True, data_format='csv')   # <name>_descriptors.csv
mv.motionplots(audio_descriptors=True)                 # overlay on motion plots
```

RMS energy, spectral flatness, centroid, bandwidth, and rolloff over time in one figure. `save_data=True` writes the per-frame time series with columns Time, RMS, Centroid, Bandwidth, Rolloff, RolloffMin, Flatness.

![Audio descriptors of the dance example's audio](../images/examples/descriptors.png)

## Audio–motion comparison

`tempo_similarity()`, `phase_synchrony()`, `structure_comparison()`, `motion_audio_coupling()`, and `dynamics_coupling()` compare the sound with the motion of the same performer. They are methods of `MgVideo`, since they need both tracks, and [Audio–Video Analysis](audio-video.md) describes them.

## Signal-analysis utilities

The `musicalgestures` package exposes general-purpose helpers for analysing periodicity and onset timing in any 1-D signal (audio onset envelopes, quantity-of-motion curves, body-part speeds):

```python
import musicalgestures as mg

mg.smooth(x, w=5)                                  # moving-average smoothing
mg.bandpass(signal, lo, hi, fs)                    # zero-phase Butterworth band-pass
mg.dominant_frequency(signal, fps, fmin, fmax)     # FFT peak within a band (Hz)
mg.circular_stats(phases)                          # (R, mean_angle_deg)
mg.rayleigh_test(phases)                           # (Z, p) non-uniformity test
mg.synchrony(sig_a, sig_b, times_a, times_b)       # Pearson r after align + normalise
```

`dominant_frequency` and `bandpass` take the sampling rate as an argument and cannot check it,
since they never see the file. Pass `mv.fps`, not a literal number. See
[the frame rate](loading.md#the-frame-rate-and-what-it-costs-to-be-wrong-about-it).

`dominant_frequency` also reports the largest FFT bin in `[fmin, fmax]` whether or not there is
a peak there. On a spectrum that falls steeply with frequency the largest bin is near `fmin`
whatever the motion was doing, so the answer tracks the chosen band, not the body,
and it does not have to land on `fmin` to be doing that. `micromotion.spectral_peak` returns NaN
in that case and `micromotion.band_edge_sweep` tests an answer already in hand by moving the band
edge and seeing whether the answer follows.

## Further

- [Chapter 9 of the wiki](https://github.com/fourMs/MGT-python/wiki/09-%E2%80%90-Audio%E2%80%90based-Processes): the full audio tutorial
- [Working with Results](results.md): combine audio and video figures into stacked plots
- [API: MgAudio](../musicalgestures/_audio.md): complete audio method signatures
- [API: audio features](../musicalgestures/_audiofeatures.md): descriptor and feature internals

## References

- Brown, J. C. (1991). Calculation of a constant Q spectral transform. *The Journal of the Acoustical Society of America*, 89(1), 425–434. https://doi.org/10.1121/1.400476
- Fitzgerald, D. (2010). Harmonic/Percussive Separation Using Median Filtering. *Proceedings of the International Conference on Digital Audio Effects*, 7.
- Foote, J. T., & Cooper, M. L. (2003). Media segmentation using self-similarity decomposition. *Proceedings of SPIE*, 5021, 167–175. http://www.fxpal.com/publications/FXPAL-PR-03-186.pdf
- McFee, B., Raffel, C., Liang, D., Ellis, D., McVicar, M., Battenberg, E., & Nieto, O. (2015). librosa: Audio and Music Signal Analysis in Python. *Proceedings of the International Python in Science Conference*, 18–24. https://doi.org/10.25080/Majora-7b98e3ed-003
- Müller, M. (2015). *Fundamentals of Music Processing*. Springer International Publishing. https://doi.org/10.1007/978-3-319-21945-5
