import os

# Single source of truth for the package version: pyproject.toml reads
# this attribute rather than carrying its own copy. Two static copies
# drift the moment a bump touches one of them, which is how ambiscape
# shipped three releases misreporting themselves and musiscape one.
__version__ = "1.33.0"
from musicalgestures._input_test import mg_input_test
from musicalgestures._videoreader import mg_videoreader
from musicalgestures._flow import Flow
from musicalgestures._audio import MgAudio
from musicalgestures._video import MgVideo
from musicalgestures._360video import Mg360Video
from musicalgestures._utils import (
    MgFigure,
    MgImage,
    convert,
    convert_to_mp4,
    get_framecount,
    ffmpeg_cmd,
    get_length,
    generate_outfilename,
    get_cuda_device_count,
    cuda_build_available,
    cuda_unavailable_reason,
    show_progress,
    extract_wav,
)
from musicalgestures._mglist import MgList


class Examples:
    """Paths to the sample media shipped with the package, as `musicalgestures.examples`.

    `examples.dance` and `examples.pianist` are the two short videos the documentation and the
    tests use, and `examples.notebook` is the tutorial notebook. They are absolute paths resolved
    from the installed package, so they work from any working directory.
    """

    def __init__(self):
        module_path = os.path.realpath(os.path.dirname(__file__)).replace("\\", "/")
        # module_path = os.path.abspath(os.path.dirname(__file__))
        self.dance = module_path + "/examples/dancer.avi"
        self.pianist = module_path + "/examples/pianist.avi"
        self.notebook = module_path + "/MusicalGesturesToolbox.ipynb"


examples = Examples()

# --- Modern additions (v1.4.0) ---
from musicalgestures._enums import (
    FilterType,
    BlurType,
    CropMode,
    PoseModel,
    PoseDevice,
    DataFormat,
)
from musicalgestures._exceptions import (
    MgError,
    MgInputError,
    MgProcessingError,
    MgIOError,
    MgDependencyError,
)
from musicalgestures._logging import set_log_level
from musicalgestures._features import MgFeatures
from musicalgestures._contactsheet import mg_contact_sheet as contact_sheet
from musicalgestures._stream import MgVideoReader
from musicalgestures._pipeline import MgPipeline, MgStep
from musicalgestures._dataset import MgDataset, MgCorpus, MediaItem
from musicalgestures._pose_estimator import (
    PoseEstimator,
    PoseEstimatorResult,
    MediaPipePoseEstimator,
    OpenPosePoseEstimator,
    get_pose_estimator,
    get_pose_model_path,
)
from musicalgestures._analysis import (
    smooth,
    bandpass,
    dominant_frequency,
    circular_stats,
    rayleigh_test,
    synchrony,
)

# --- Sound--motion signal methods (ro / stillstanding / cymbal / Westney studies) ---
from musicalgestures._peaks import pick_peaks
from musicalgestures._performers import detect_people, on_stage, people_track, performer_count
from musicalgestures._masks import MaskTrack, track_masks, mask_holding, mask_motion
from musicalgestures._camera import camera_motion, camera_state_at, still_runs, make_proxy
from musicalgestures._laughter import laughter_score, laughter_segments
from musicalgestures._bodyshape import BODY_SHAPE_COLUMNS, body_shape
from musicalgestures._face import FACE_COMPOSITES, face_expressions, face_segments, face_events, head_angles, get_face_model_path
from musicalgestures._annotate import timeseries_to_elan
from musicalgestures._coaccentuation import (
    co_accentuation,
    co_accentuation_curve,
)
from musicalgestures._views import (
    filmstrip,
    concordance,
    tier_map,
    structure_map,
)
from musicalgestures._zoomview import zoomable_page
from musicalgestures._playerpage import player_page, player_proxy, timeline_pairs
from musicalgestures._trajectories import keypoint_trajectories
from musicalgestures._rodtrack import track_rod_tip
from musicalgestures._trim import performance_cut, trim_to_performance
from musicalgestures._posemodes import pose_modes
from musicalgestures._functions import ACTION_FUNCTIONS, function_spans, function_summary
from musicalgestures._coherent import coherent_figure, cqt_rows, relative_tempo, relative_loudness, phrase_contrast
from musicalgestures._mocapgram import pose_mocapgram, hue_key, marker_heights, marker_velocity
from musicalgestures._frameaverage import average_image, draw_typical, typical_frame
from musicalgestures._plate import (
    room_plate,
    room_plate_colour,
    occupancy_track,
    restless_map,
    restless_regions,
    plate_spread,
)
from musicalgestures._multishot import (
    multishot,
    choose_spaced,
    body_mask,
)
from musicalgestures._raster import activity_raster, region_activity, mask_activity
from musicalgestures._fold import estimate_period, tempo_over_time, fold_signal, folded_view
from musicalgestures._motiontempo import quantity_of_motion, remove_frame_locked
from musicalgestures._levels import motion_levels, sound_levels, motion_tempogram, motion_tempogram_view
from musicalgestures._videograms import slitscan
from musicalgestures._spacetime import (
    motion_time_map,
    time_composite,
    held_silhouette,
    held_axis,
    held_axes,
    silhouette_panels,
)
from musicalgestures._posetimeline import (
    pose_timeline,
    normalise_poses,
    region_angles,
)
from musicalgestures._noisefloor import (
    noise_floor,
    frame_difference_floor,
    motion_vector_floor,
)
from musicalgestures._pulse import (
    Cycle,
    group_strokes,
    segment_cycles,
    cycle_table,
    fit_accelerando,
    motion_onsets,
)
from musicalgestures._qom import (
    band_limited_qom,
    accel_to_speed,
    group_qom,
    pose_qom,
    body_scale,
    normalized_qom,
    grid_qom,
    envelope,
    bin_series,
)
# Pupil Labs Neon eye-tracking exports, aligned to a video's clock (the MgVideo methods
# eyetracking(), gazegrams() and eyetracking_timeline() wrap these).
from musicalgestures._pupillabs import (
    read_pupil_export,
    pupil_to_frames,
    eye_events,
    eyetracking_rates,
    gazegram,
    head_turns,
    PupilRecording,
    EyeEvent,
)
# Events of one stream against another (strokes against notes), and cross-recurrence of two
# series; the painting as a time series from a canvas video.
from musicalgestures._events import event_alignment, event_xcorr, EventAlignment
from musicalgestures._correlate import cross_recurrence
from musicalgestures._canvas import painting_content, composition

from musicalgestures._alignment import (
    xcorr_lag,
    envelope_lag,
    per_cycle_motion_delta,
    anchor_and_match,
    offset_stats,
    sliding_correlation,
    envelope_agreement,
    locate_probe,
    align_by_audio,
    envelope_from_audio,
)
from musicalgestures._audiofeatures import (
    rms_envelope,
    spectral_flux,
    spectral_flux_onsets,
    energy_onsets,
    t60_backward_decay,
    attack_spectral_centroid,
)
from musicalgestures._motionanalysis import motiongram_data
from musicalgestures._anglegram import anglegram_data, load_aem
from musicalgestures._posture import (
    cop_sway_metrics,
    confidence_ellipse_area,
    convex_hull_area,
    stabilogram_diffusion,
    dfa,
    sample_entropy,
    spectral_edges,
    sway_texture,
    sway_orientation,
    axial_rayleigh,
    spatial_extent,
    principal_axis_projection,
)
from musicalgestures._physio import (
    respiration_rate,
    spectral_band_fractions,
)
# NOTE: musicalgestures._mocap also defines `dominant_frequency` (a Welch-peak
# variant from the Westney study). To avoid shadowing the pre-existing
# `_analysis.dominant_frequency` exported above, it is intentionally NOT
# re-exported here; reach it as `musicalgestures._mocap.dominant_frequency`.
from musicalgestures._mocap import (
    read_qtm_tsv,
    read_trc,
    read_c3d,
    read_freemocap,
    compare_envelopes,
    compare_modality_envelopes,
)
# Landmark-trajectory pose tools. extract_pose_landmarks needs the optional
# mediapipe package ([pose] extra) but imports it lazily, so this is safe
# without it; the other helpers are numpy-only.
from musicalgestures._posetools import (
    extract_pose_landmarks,
    midpoint,
    limb_speed_from_landmarks,
    impact_events,
    fuse_pose_views,
)
