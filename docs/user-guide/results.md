# Working with Results

Analysis methods return one of three result types: `MgFigure`, `MgImage`, or `MgList`. All three implement `show()`, can be combined into stacked, time-aligned figures, and are also stored as named attributes on the video they came from. The walk-through of the three types is in [chapter 6 of the wiki](https://github.com/fourMs/MGT-python/wiki/06-%E2%80%90-Figures,-Images,-Lists).

The examples assume familiarity with NumPy arrays and pandas DataFrames, which [NumPy for absolute beginners](https://numpy.org/doc/stable/user/absolute_beginners.html) and [10 minutes to pandas](https://pandas.pydata.org/docs/user_guide/10min.html) introduce.

## Showing results

```python
spectrogram = mv.audio.spectrogram()
spectrogram.show()
mv.show(key='plot')     # look up a stored result by key
```

Result objects do not render as the last expression of a notebook cell, so call `show()`. `to_html()` on `MgImage`/`MgFigure` gives an HTML snippet. `show(key=...)` finds a stored result only after the method that produces it has run.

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

![The stacked, time-aligned figure MgList builds](../images/examples/mglist_stack.png)

## Accessing data and figure objects

```python
print(spectrogram)             # MgFigure(figure_type='audio.spectrogram')
print(spectrogram.data.keys()) # dict_keys(['hop_size', 'sr', 'of', 'S', 'length'])
```

`figure_type` identifies the kind of figure, `data` holds the raw arrays used to draw it, and `layers` holds child figures when the `MgFigure` is a composition.

## Matplotlib interop

```python
fig = spectrogram.figure       # the underlying matplotlib.pyplot.Figure
fig.set_size_inches(12, 6)
fig.savefig('spectrogram_hires.png', dpi=300)
```

`MgFigure.figure` is a live Matplotlib figure, so resizing, restyling and re-saving work on it directly.

## Results stored on the object

Every analysis method returns its result and also stores it on the video it was called on. The stored name says what the result is: `_video` for an `MgVideo`, `_image` for an `MgImage`, `_figure` for an `MgFigure`, `_audio` for an `MgAudio`. The attributes are declared on the class, so an editor completes them and a type checker follows them. They come into existence when the method that produces them runs.

| method | stores |
|---|---|
| `motion()`, `motiongrams()` | `motion_video`, `motion_plot_image`, `motiongram_x_image`, `motiongram_y_image`, `ssm_figure` |
| `motionvideo()` | `motion_video` |
| `videograms()` | `videogram_x_image`, `videogram_y_image` |
| `history()` | `history_video` |
| `blend()`, and its alias `average()` | `blend_image` |
| `motionhistory()` | `mhi_image` |
| `heatmap()` | `heatmap_image` |
| `multishot()` | `multishot_image` |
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

The gram attributes are named for the position axis each keeps, as [chapter 6 of the wiki](https://github.com/fourMs/MGT-python/wiki/06-%E2%80%90-Figures,-Images,-Lists#results-are-also-kept-on-the-object) explains. The picture-named attributes (`motiongram_vertical_image`, `motiongram_horizontal_image`, and the videogram pair) still resolve with a deprecation warning until 2.0.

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

Analysis methods return their result objects, so calls chain as long as the types are compatible. See [chaining in chapter 6 of the wiki](https://github.com/fourMs/MGT-python/wiki/06-%E2%80%90-Figures,-Images,-Lists#chaining) for the pattern.

## Pages and figures for a performer

`player_page()` writes a page that plays a recording with its strips, curves and timed notes.
`coherent_figure()` stacks pitch, intonation, tempo, loudness and motion on one time axis, and
`trim_to_performance()` cuts a recording to the performance at its start and end. All three are
explained with an example in [chapter 12 of the wiki](https://github.com/fourMs/MGT-python/wiki/12-%E2%80%90-Segmentation-and-Annotation#a-player-page-for-the-person-in-the-recording).
See [`_playerpage`](../musicalgestures/_playerpage.md), [`_coherent`](../musicalgestures/_coherent.md)
and [`_trim`](../musicalgestures/_trim.md).

![A player page for the dancer, with keypoints on the video, a y-motiongram, wrist speed and held postures](../images/examples/dancer_player_page.png)

![The dancer's music as a constant-Q spectrum and relative loudness, above a y-motiongram and the heights of the wrists, on one time axis](../images/examples/dancer_coherent.png)

## Further

- [Chapter 6 of the wiki](https://github.com/fourMs/MGT-python/wiki/06-%E2%80%90-Figures,-Images,-Lists): the course chapter on figures, images, and lists
- [Video Analysis](video-analysis.md): full list of video analysis methods
- [Audio Analysis](audio-analysis.md): full list of audio analysis methods
- [API Reference](../musicalgestures/_utils.md): MgFigure and MgImage signatures
- [MgList Reference](../musicalgestures/_mglist.md): MgList method signatures
- [Show Reference](../musicalgestures/_show.md): `show()` and its `key` values
