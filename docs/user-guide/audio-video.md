# Audio–Video Analysis

MGT-python treats sound and movement as two views of the same performance. Its audio–video
tools cross the two domains. They convert between them, align them, and measure how similar a
performer's motion is to the sound they make. They suit the study of a single dancer who is also
the sound source.

All methods below are called on an `MgVideo`:

```python
import musicalgestures as mg
mv = mg.MgVideo(mg.examples.pianist)   # or another file
```

The analysis methods require the video to have an audio track and return an `MgFigure` (numeric
results in `.data`). Most also save a CSV next to the image.

---

## Audio–video processing

These methods convert or re-time across the two domains.

### Sonification (motion → sound)

`sonomotiongram()` sonifies the motiongram (Jensenius & Godøy, 2013): the motiongram matrix is treated as a magnitude
spectrogram (spatial position → frequency, motion intensity → amplitude) and resynthesised to audio
via an inverse STFT (Griffin–Lim; Griffin & Lim, 1984). It returns an [`MgAudio`](audio-analysis.md), which can be analysed
or played.

```python
son = mv.sonomotiongram(sonogram='vertical')   # the y-motiongram as sound; 'horizontal' for the x-motiongram
son.waveform().show()
son.spectrogram().show()
# rendered WAV at son.filename
```

### Beat-aligned video (warp)

`warp_audiomotion_beats()` temporally aligns the motion beats (the visual beats of Davis & Agrawala, 2018, extracted from directograms) with
the *audio* beats to produce a re-timed video in which movement and music fall together.

```python
warp = mv.warp_audiomotion_beats('/path/to/audio.wav')  # returns MgVideo
warp.show()
```

---

![The warp curve that maps the video's motion beats onto the audio's beats](../images/warp_curve.png)

## Audio–motion analysis

These reports estimate an audio envelope and a motion envelope from the same clip and compare
them, quantifying how similar the sound and the motion are.

### Tempo similarity

`tempo_similarity()` compares the audio tempo (from the onset-strength envelope) with the
motion tempo (from the quantity-of-motion envelope). The two-panel figure overlays the
normalised envelopes and shows their cross-correlation. The report lists audio BPM, motion BPM,
their ratio and nearest harmonic relationship, the peak cross-correlation and its lag, and the
zero-lag correlation. The motion tempo is the one `motiontempo()` reports, estimated in
windows on the cleaned signal. For motion without a tempo it is NaN, and so are the ratio and
the agreement. Of the [two example videos](../examples.md#the-two-example-videos) the pianist
has a tempo and the dancer has none.

```python
ts = mv.tempo_similarity()                     # returns MgFigure (+ CSV)
ts.show()
print(ts.data['audio_tempo_bpm'], ts.data['motion_tempo_bpm'])
print(ts.data['tempo_ratio'], ts.data['nearest_harmonic'])
```

![Audio–motion tempo similarity of pianist.avi](../images/examples/tempo_similarity.png)
*Top: audio onset strength vs. quantity of motion. Bottom: their cross-correlation, with the peak lag and tempo ratio annotated.*

### Phase synchrony

`phase_synchrony()` band-passes both the audio onset envelope and the quantity of motion to the tempo
band `[fmin, fmax]` Hz and compares their instantaneous phases (Hilbert transform). It reports the
phase-locking value (PLV, 0–1: how consistent the audio↔motion phase difference is) and draws
a polar histogram of the phase difference.

```python
ps = mv.phase_synchrony(fmin=0.5, fmax=4.0)    # returns MgFigure
ps.show()
print(ps.data)                                 # PLV, mean phase difference, …
```

![Audio–motion phase synchrony of the dance example](../images/examples/phase_synchrony.png)
*Left: the band-passed audio and motion signals. Right: a polar histogram of the phase difference with the PLV.*

### Structure comparison

`structure_comparison()` builds a self-similarity matrix (SSM; Foote & Cooper, 2003) of the audio (from MFCC frames) and
of the video (from low-resolution frame appearance), resampled to the same number of time points,
and shows them side by side with their absolute difference map. Bright regions in the difference
are where the audio structure and the video structure diverge. The method also reports an overall
structural-agreement score.

```python
sc = mv.structure_comparison(n=200, cmap='magma')   # returns MgFigure
sc.show()
```

![Audio vs. video structure comparison of the dance example](../images/examples/structure_comparison.png)
*Audio SSM (MFCC) vs. video SSM (frame appearance) and their absolute difference.*

### Motion–audio coupling

`motion_audio_coupling()` correlates each pose marker's speed with the audio onset envelope,
which shows the body parts most rhythmically tied to the music. The figure shows a body map (the
average pose with markers coloured by correlation) plus a ranked bar chart, and a CSV of per-marker
correlations. It reuses cached pose keypoints or runs `pose()` first (pose kwargs forwarded).

```python
bc = mv.motion_audio_coupling(cmap='coolwarm')   # returns MgFigure (+ CSV)
bc.show()
```

![Per-body-part motion–audio coupling of the dance example](../images/examples/body_audio_coupling.png)
*Each marker coloured by how strongly its speed correlates with the audio onset envelope, plus a ranked bar chart.*

### Dynamics coupling

`dynamics_coupling()` compares the audio RMS level with the quantity of motion (QoM). Does the
performer move more when the music is louder? It aligns the two envelopes and reports their
correlation at zero lag and at the best lag within `max_lag` seconds. The figure overlays the
normalised envelopes and shows an RMS-vs-motion scatter.

```python
dc = mv.dynamics_coupling(max_lag=2.0)         # returns MgFigure
dc.show()
```

![Audio RMS level vs. quantity of motion of the dance example](../images/examples/dynamics_coupling.png)
*Audio RMS level overlaid on quantity of motion, with the RMS-vs-motion scatter and correlation.*

---

## Related, single-domain rhythm tools

These tools analyse rhythm within one domain and complement the comparisons above:

- `beat_statistics(source='motion')`: circular timing statistics of the motion onsets (use
  `source='audio'` for the audio track). Its rate is the number of onsets the detector accepts
  per minute, not a periodicity. See [Audio Analysis](audio-analysis.md).
- `motiontempo()`: one motion tempo (Hz/BPM), the level strongest in most windows of the beat
  range, with the encoder's keyframe rhythm removed first. It is NaN when the motion has no clear
  tempo. See [Video Analysis](video-analysis.md).
- `motion_levels()` / `motion_tempogram()`: every periodicity in the motion, each marked as
  present in the recording's sound or not, and the two tempograms on the same axes. See
  [`_levels`](../musicalgestures/_levels.md).
- `tempogram()` / `tempo()`: audio tempo and beat tracking. See [Audio Analysis](audio-analysis.md).

## References

- Davis, A., & Agrawala, M. (2018). Visual rhythm and beat. *ACM Transactions on Graphics*, 37(4), 1–11. https://doi.org/10.1145/3197517.3201371
- Foote, J. T., & Cooper, M. L. (2003). Media segmentation using self-similarity decomposition. *Proceedings of SPIE*, 5021, 167–175. http://www.fxpal.com/publications/FXPAL-PR-03-186.pdf
- Griffin, D. W., & Lim, J. S. (1984). Signal estimation from modified short-time Fourier transform. *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 32(2), 236–243. https://doi.org/10.1109/TASSP.1984.1164317
- Jensenius, A. R., & Godøy, R. I. (2013). Sonifying the shape of human body motion using motiongrams. *Empirical Musicology Review*, 8(2), 73–83. http://urn.nb.no/URN:NBN:no-40244
