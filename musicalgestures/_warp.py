from __future__ import annotations

import cv2
import os
import numpy as np
import librosa
import soundfile as sf
import tempfile

import musicalgestures
from musicalgestures._directograms import mg_directograms
from musicalgestures._impacts import impact_envelope
from musicalgestures._utils import MgProgressbar, generate_outfilename, audio_source, ffmpeg_cmd

# numba is imported lazily to keep `import musicalgestures` fast; `_ensure_numba()` JIT-compiles
# `beats_diff` on first use.
_numba_ready = False


def _ensure_numba():
    global beats_diff, _numba_ready
    if _numba_ready:
        return
    from numba import jit
    beats_diff = jit(nopython=True)(beats_diff)
    _numba_ready = True


def beats_diff(beats, media):
    beat = beats[0]
    diff = np.append(beat, np.diff(beats))
    beats_diff = np.append(diff, media.shape[0] - beats[-1])
    return beats_diff

def mg_warp_audiomotion_beats(self: "musicalgestures.MgVideo", audio_file: str, speed: tuple = (0.5, 2), data=None, filtertype: str = 'Adaptative', threshold: float = 0.05, kernel_size: int = 5, target_name: str | None = None, overwrite: bool = True) -> "musicalgestures.MgVideo":
    """
    Warp the motion beats of the video to align with the audio beats. Davis calls these visual beats, patterns of motion that can be shifted in time to control visual rhythm; in this toolbox's terms they are motion beats, since they are computed from the directogram rather than perceived.
    Visual beats are warped after computing a directogram which factors the magnitude of motion in the video into different angles.

    Source: Abe Davis -- [Visual Rhythm and Beat](http://www.abedavis.com/files/papers/VisualRhythm_Davis18.pdf) (section 5)

    Args:
        audio_file (str): Path to the audio file.
        speed (tuple, optional): Speed's change between the audio and motion beats which can be adjusted to slow down or speed up the visual rhythms. Defaults to (0.5,2).
        data (array_like, optional): Computed directogram data can be added separately to avoid the directogram processing time (which can be quite long). Defaults to None.
        filtertype (str, optional): 'Regular' turns all values below `threshold` to 0. 'Binary' turns all values below `threshold` to 0, above `threshold` to 1. 'Blob' removes individual pixels with erosion method. 'Adaptative' perform adaptative threshold as the weighted sum of 11 neighborhood pixels where weights are a Gaussian window. Defaults to 'Adaptative'.
        threshold (float, optional): Eliminates pixel values less than given threshold. Ranges from 0 to 1. Defaults to 0.05.
        kernel_size (int, optional): Size of structuring element. Defaults to 5.
        target_name (str, optional): Target output name for the warped video, always an .avi. Defaults to None (which assumes that the input filename with the suffix "_warped" should be used). Intermediate files go to a temporary folder and are removed.
        overwrite (bool, optional): Whether to allow overwriting existing files or to automatically increment target filenames to avoid overwriting. Defaults to True.

    Returns:
        MgVideo: The warped video with the sound, also stored as `warp_video` on the parent MgVideo.
    """

    # COMPUTE DIRECTOGRAMS ------------------------------------------------------------------------------------------------------

    # Intermediate files (the directogram figure, the extended sound, the silent warped
    # video) go to a temporary folder, so nothing is left beside the inputs.
    tmp = tempfile.TemporaryDirectory(prefix='mg_warp_')

    if data is None:
        directogram = mg_directograms(self, title=None, filtertype=filtertype, threshold=threshold, kernel_size=kernel_size, convert=False,
                                      target_name=os.path.join(tmp.name, 'directogram.png'), overwrite=True)
        directograms = directogram.data['directogram']
        fps = directogram.data['FPS']

    else:
        directograms = data
        vidcap = cv2.VideoCapture(self.filename)
        fps = float(vidcap.get(cv2.CAP_PROP_FPS))
        vidcap.release()

    # COMPUTE AUDIO AND VISUAL BEATS --------------------------------------------------------------------------------------------

    pb = MgProgressbar(total=130, prefix='Warping audio–motion beats:')
    pb.progress(0)
    # audio_source is a no-op for a real audio file and extracts the track if a video
    # is passed instead, which librosa 1.0 can no longer open by itself.
    signal, sr = librosa.load(audio_source(audio_file), mono=True)
    pb.progress(5)

    # Compute onset and impact envelopes
    onset_envelopes = librosa.onset.onset_strength(y=signal, sr=sr)
    pb.progress(10)
    impact_envelopes = impact_envelope(directograms)
    pb.progress(15)

    # Compute beats with librosa
    pb.progress(20)
    audio_beats = librosa.beat.beat_track(onset_envelope=onset_envelopes,sr=sr, hop_length=512, trim=False, units='samples')
    pb.progress(25)
    visual_beats = librosa.beat.beat_track(onset_envelope=impact_envelopes,sr=fps, hop_length=1.0, trim=False, units='samples')

    # WARP AUDIO AND VISUAL BEATS -----------------------------------------------------------------------------------------------

    _ensure_numba()  # JIT-compile beats_diff on first use
    audio_differences = beats_diff(audio_beats[1], signal)
    pb.progress(30)
    # One directogram row per frame: the end of the video is its row count, not the
    # number of values in the flattened array.
    visual_differences = beats_diff(visual_beats[1], np.asarray(directograms))
    pb.progress(35)

    # Asserting if the arrays have equal shape and elements
    assert np.array_equal(audio_beats[1], np.cumsum(audio_differences[:-1]))
    assert np.array_equal(visual_beats[1], np.cumsum(visual_differences[:-1]))

    pb.progress(40)
    audio_diff_size = audio_differences.size
    audio_differences_sync = []
    visual_differences_sync = []

    # Loop through each audio and visual beat difference index
    pb.progress(45)
    audio_index, visual_index = 0, 0
    audio_diff = audio_differences[audio_index]
    visual_diff = visual_differences[visual_index]

    pb.progress(50)
    while True:

        # Convert beat differences to time
        audio_time = audio_diff / sr
        visual_time = visual_diff / fps

        speed_change = visual_time / audio_time

        # If the visual beat difference is too short, merge it with the next one, as is
        # done for the audio below. Replacing it instead would drop a stretch of video
        # from the sum, and the cumulative visual beats would no longer be frames of it.
        if speed_change < speed[0]:
            visual_index += 1
            if visual_index == visual_differences.shape[0]:
                break
            visual_diff += visual_differences[visual_index]

        # If the audio beat difference is too short, we check the next index
        elif speed[1] < speed_change:   
            audio_index += 1
            # Iterate continuously over the audio indexes until visual indexes reach the size of the visual differences array
            audio_diff += audio_differences[audio_index % audio_diff_size]

        else:
            audio_index += 1
            visual_index += 1
            audio_differences_sync.append(audio_diff)
            visual_differences_sync.append(visual_diff)
            if visual_index == visual_differences.shape[0]:
                break
            audio_diff = audio_differences[audio_index % audio_diff_size]
            visual_diff = visual_differences[visual_index]

    pb.progress(55)
    audio_beats_sync = np.cumsum(audio_differences_sync[:-1])
    pb.progress(60)
    visual_beats_sync = np.cumsum(visual_differences_sync[:-1])
       
    # RENDER AUDIO-MOTION BEATS --------------------------------------------------------------------------------------------------
    pb.progress(65)
    of, fex = os.path.splitext(self.filename)

    if target_name is None:
        target_name = of + '_warped.avi'
    else:
        # enforce avi
        target_name = os.path.splitext(target_name)[0] + '.avi'
    if not overwrite:
        target_name = generate_outfilename(target_name)

    pb.progress(70)
    new_length = int(audio_beats_sync[-1] + 1)
    extended_file_name = os.path.join(tmp.name, 'extended.wav')

    pb.progress(75)
    # The sound, repeated as often as the warped beats need. `signal` is the same
    # librosa.load of the same file at the same rate.
    old_length = signal.shape[0]
    tail = new_length - old_length * (new_length // old_length)
    extended_data = np.hstack(tuple([signal] * (new_length // old_length) + [signal[:tail]]))
    sf.write(extended_file_name, extended_data, sr)

    pb.progress(85)
    temp_file_name = os.path.join(tmp.name, 'warped_silent.avi')

    pb.progress(90)
    vidcap = cv2.VideoCapture(self.filename)
    ret, frame = vidcap.read()
    pb.progress(95)
    output_stream = cv2.VideoWriter(temp_file_name, cv2.VideoWriter_fourcc(*'mp4v'), fps, (frame.shape[1], frame.shape[0]))

    pb.progress(100)
    if ret == True:

        # Iterate through each output frame until the final beat is reached
        last_audio_beat, last_visual_beat = 0, 0
        input_frame_index = 0

        for audio_beat, visual_beat in zip(audio_beats_sync, visual_beats_sync):
            # Output time range
            audio_start_time = last_audio_beat / sr
            audio_end_time = audio_beat / sr
            # Input time range
            visual_start_time = last_visual_beat / fps
            visual_end_time = visual_beat / fps
            # Conversion multiplier
            multiplier = (visual_end_time - visual_start_time) / (audio_end_time - audio_start_time)

            # Iterate through every output frame in the current beat range
            output_start_index = int(np.ceil(audio_start_time * fps))
            output_end_index = int(np.floor(audio_end_time * fps))

            for output_index in range(output_start_index, output_end_index + 1):

                output_time = output_index / fps
                input_time = (output_time - audio_start_time) * multiplier + visual_start_time
                input_index = round(input_time * fps)

                while input_frame_index < input_index:
                    ret, frame = vidcap.read()
                    input_frame_index += 1
                output_stream.write(frame)

            last_audio_beat, last_visual_beat = audio_beat, visual_beat

    # Close visual stream
    pb.progress(105)
    output_stream.release()
    pb.progress(110)
    vidcap.release()

    pb.progress(115)
    duration = visual_beats_sync[-1] / fps
    cmd = ['ffmpeg', '-y', '-i', temp_file_name, '-i', extended_file_name, '-c:v', 'copy', '-c:a', 'aac',
           '-t', str(duration), target_name]

    pb.progress(120)
    try:
        ffmpeg_cmd(cmd, duration, pb_prefix='Muxing warped video and sound:')
    finally:
        tmp.cleanup()
    pb.progress(130)

    # Save the warped video on the parent MgVideo. Use a distinct attribute name (not the method
    # name) so it doesn't shadow the warp_audiovisual_beats() method on the instance.
    self.warp_video = musicalgestures.MgVideo(target_name, color=self.color, returned_by_process=True)

    return self.warp_video
