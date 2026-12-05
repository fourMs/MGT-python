# Working with Results

This page assumes that you know NumPy arrays and pandas DataFrames; if you do not, start with [NumPy for absolute beginners](https://numpy.org/doc/stable/user/absolute_beginners.html) and [10 minutes to pandas](https://pandas.pydata.org/docs/user_guide/10min.html).

Analysis methods return one of three result types: `MgFigure`, `MgImage`, or `MgList`. All three implement `show()`, can be combined into stacked, time-aligned figures, and are also stored as named attributes on the video they came from. This page is the task reference; the walk-through of the three types is [chapter 6 of the wiki](https://github.com/fourMs/MGT-python/wiki/6-%E2%80%90-Figures,-Images,-Lists).

## Showing results

```python
spectrogram = mv.audio.spectrogram()
spectrogram.show()
mv.show(key='plot')     # look up a stored result by key
```

Result objects do not auto-render as the last expression of a notebook cell; call `show()`. An HTML snippet is still available programmatically via `to_html()` on `MgImage`/`MgFigure`. `show(key=...)` finds a stored result only after the method that produces it has run.

## Saving and locating output files

```python
img = mv.average()      # MgImage
img.filename            # path of the saved PNG
img.of, img.fex         # path without extension, and '.png'
spectrogram.image       # MgImage pointing to the figure's saved PNG
```

Analyses save their files next to the source video as they run, so there is nothing extra to save. `MgImage` wraps the saved file, and an `MgFigure` carries its rendered PNG as `.image`.

## Composing an MgList

```python
my_list = mg.MgList(spectrogram, mv.audio.tempogram())
my_list += mv.audio.descriptors()       # append one item
everything = mv.videograms() + my_list  # concatenate into one flat MgList
everything.as_figure(title='My Video Analysis').show()
```

`MgList` supports indexing, `len()`, `show()`, `+=`, and `+`. `as_figure()` stacks the contents into one time-aligned `MgFigure`, first element at the top. Most figure-producing methods also take a `title` argument of their own.

## Accessing data and figure objects

```python
print(spectrogram)             # MgFigure(figure_type='audio.spectrogram')
print(spectrogram.data.keys()) # dict_keys(['hop_size', 'sr', 'of', 'S', 'length'])
```

`figure_type` identifies the kind of figure, `data` holds the raw arrays used to draw it, and `layers` holds child figures when the `MgFigure` is a composition. Reading `data` is how you get at the numbers without rerunning the analysis.

## Matplotlib interop

```python
fig = spectrogram.figure       # the underlying matplotlib.pyplot.Figure
fig.set_size_inches(12, 6)
fig.savefig('spectrogram_hires.png', dpi=300)
```

`MgFigure.figure` is a live Matplotlib figure, so anything Matplotlib can do—resizing, restyling, re-saving at another resolution—works on it directly.

## Results stored on the object

Every analysis method returns its result and also stores it on the video it was called on. The stored name says what the result is: `_video` for an `MgVideo`, `_image` for an `MgImage`, `_figure` for an `MgFigure`, `_audio` for an `MgAudio`. The attributes are declared on the class, so an editor completes them and a type checker follows them; they come into existence when the method that produces them runs.

| method | stores |
|---|---|
| `motion()`, `motiongrams()` | `motion_video`, `motion_plot_image`, `motiongram_x_image`, `motiongram_y_image`, `ssm_figure` |
| `motionvideo()` | `motion_video` |
| `videograms()` | `videogram_x_image`, `videogram_y_image` |
| `history()` | `history_video` |
| `blend()`, and its alias `average()` | `blend_image` |
| `motionhistory()` | `mhi_image` |
| `heatmap()` | `heatmap_image` |
| `stroboscope()` | `stroboscope_image` |
| `spacetime_volume()` | `spacetime_volume_figure` |
| `silhouette_waterfall()` | `silhouette_waterfall_figure` |
| `silhouette_panels()` | `silhouette_panels_image` |
| `time_composite()` | `time_composite_figure` |
| `activity_raster()` | `activity_raster_figure` |
| `folded()` | `folded_figure` |
| `motion_tempogram()` | `motion_tempogram_figure` |
| `slitscan()` | `slitscan_figure` |
| `pixelarray()` | `frameaverage_image` |
| `pixelarray_cv2()` | `frameaverage_cv2_image` |
| `ssm()` | `ssm_figure`, `ssm_combined_image` |
| `pose()` | `pose_video`, `pose_average_image`, `pose_trajectories_image` |
| `pose_waterfall()`, `pose_segments()`, `pose_center()`, `pose_distance()` | `pose_waterfall_figure`, `pose_segments_figure`, `pose_centered_figure`, `pose_distance_figure` |
| `subtract()` | `subtract_video` |
| `blur_faces()` | `blur_faces_video` |
| `eulerian()` | `eulerian_video` |
| `motionvectors()` | `motionvectors_video` |
| `sonomotiongram()` | `sonomotiongram_audio` |
| `motiondescriptors()` | `motiondescriptors_figure` |
| `beat_statistics()` | `movement_beat_statistics_figure` |
| `tempo_similarity()` | `tempo_similarity_figure` |
| `phase_synchrony()`, `structure_comparison()`, `motion_audio_coupling()`, `dynamics_coupling()` | `phase_synchrony_figure`, `structure_comparison_figure`, `motion_audio_coupling_figure`, `dynamics_coupling_figure` |
| `warp_audiomotion_beats()` | `warp_video` |

The gram attributes are named for the position axis each keeps: `motiongram_x_image` keeps horizontal position and is the tall picture with time downward, `motiongram_y_image` keeps vertical position and is the wide picture with time rightward. The picture-named attributes (`motiongram_vertical_image`, `motiongram_horizontal_image`, and the videogram pair) still resolve with a deprecation warning until 2.0.

### Renamed attributes

Older names still work and are removed in 2.0. If a script uses one, the value it reads is the same object the new name holds.

| old | new |
|---|---|
| `body_audio_coupling_figure` | `motion_audio_coupling_figure` |
| `body_audio_coupling()` | `motion_audio_coupling()` |
| `warp_audiovisual_beats()` | `warp_audiomotion_beats()` |
| `motion_plot` | `motion_plot_image` |
| `motiongram_x` | `motiongram_x_image` |
| `motiongram_y` | `motiongram_y_image` |
| `videogram_x` | `videogram_x_image` |
| `videogram_y` | `videogram_y_image` |
| `ssm_fig` | `ssm_figure` |
| `ssm_combined` | `ssm_combined_image` |
| `movement_beat_statistics` | `movement_beat_statistics_figure` |
| `pose_average` | `pose_average_image` |
| `pose_trajectories` | `pose_trajectories_image` |

!!! note "`pixelarray` is the one name without an alias"

    `pixelarray()` is the method that computes the frame average, and its result is
    stored as `frameaverage_image`; the cv2 variant stores `frameaverage_cv2_image`.
    There is deliberately no `pixelarray` result alias, since a result under the
    method's own name would shadow the method and make a second call fail.

## Method chaining

```python
mv.motionvideo().history().average().show()
```

Every analysis method returns its result object, so calls chain as long as the types are compatible. See [chapter 7 of the wiki](https://github.com/fourMs/MGT-python/wiki/7-%E2%80%90-Chaining) for the pattern.

## A player page with timed notes

```python
from musicalgestures import player_page, player_proxy
player_proxy('take1.mov', 'page/take1.mp4')            # H.264 copy every browser plays
player_page('page/index.html', [dict(
    label='Take 1', video='take1.mp4', duration=600.0,
    sections=[dict(name='Piece 1', start=10, end=200)],
    strips=[dict(name='spectrogram', image=spec, start=0, end=600)],
    curves=[dict(name='pitch', t=t, y=midi, ticks=[[48, 'C3'], [60, 'C4']])],
    annotations=[dict(start=42.0, end=43.0, kind='listen', text='Listen to this note.')])])
```

`player_page()` writes one self-contained HTML file that plays the video with a cursor
running over strips (images over time), curves and a lane of annotations, and lists the
annotations as sentences beside the video. Clicking any of them seeks the video. Keypoint
tracks (`keypoints=`) are drawn over the video as short trails. Several takes can be shown
side by side, and `sync=` pairs of matching times keep two takes at the same place in the
music. The video is referenced by a relative path and never embedded; an absolute path is
refused. For a page meant for a student, `trails=False` starts with the overlay off,
`description_label=` folds the explanation away so the video is visible on opening, and a strip
with `toggle=` stays hidden behind its own button (a research view). See
[`_playerpage`](../musicalgestures/_playerpage.md).

## A coherent display of a performance

```python
from musicalgestures import cqt_rows, relative_tempo, relative_loudness, coherent_figure
c = cqt_rows(y, sr, midi_lo=38, midi_hi=79)
rows = [dict(kind='cqt', label='pitch', height=2, **c, pitch=(t, midi), boxes=score_boxes),
        dict(kind='points', label='cents', t=onsets, y=cents, band=(-20, 20), colour_by_sign=True),
        dict(kind='line', label='tempo (%)', t=rt['t'], y=100 * (rt['ratio'] - 1), ref=0)]
coherent_figure(rows, 60, 120, target_name='piece.png')
```

One figure, one time axis: the pitch you played against the written notes, how far each note
was from its target, the tempo relative to another recording of the same music, the loudness
relative to the recording's own median, and any motion row. `relative_tempo()` returns nothing
when the two recordings do not match well enough to be the same music. See
[`_coherent`](../musicalgestures/_coherent.md).

## Trimming a recording to the performance

```python
from musicalgestures import trim_to_performance
trim_to_performance('take.mp4', 'take_trimmed.mp4', active=note_spans, avoid=speech_spans,
                    lead=2.0, tail=3.0)
```

Only the start and the end are cut, which is what an audition asking for one unedited take
allows: from a lead before the first active span (a played note) to a tail after the last,
never inside speech at either end. A stream copy keeps the original quality and starts on
the last keyframe before the lead; `precise=True` re-encodes for an exact start. The cut
points are written beside the output as JSON. See [`_trim`](../musicalgestures/_trim.md).

## Further

- [Chapter 6 of the wiki](https://github.com/fourMs/MGT-python/wiki/6-%E2%80%90-Figures,-Images,-Lists): the course chapter on figures, images, and lists
- [Video Analysis](video-analysis.md): full list of video analysis methods
- [Audio Analysis](audio-analysis.md): full list of audio analysis methods
- [API Reference](../musicalgestures/_utils.md): MgFigure and MgImage signatures
- [MgList Reference](../musicalgestures/_mglist.md): MgList method signatures
- [Show Reference](../musicalgestures/_show.md): `show()` and its `key` values
