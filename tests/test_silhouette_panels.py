"""Silhouettes that include what the person holds, and the plate of panels made of them.

Nothing here loads model weights. The pure functions take arrays whose answer is known by
construction; the panels run on a synthetic room with a brightness threshold standing in
for the person segmenter.
"""
import cv2
import numpy as np
import pytest

from musicalgestures._spacetime import held_axis, held_silhouette, silhouette_panels

from _synth import held_bar_video

ANGLE = 30.0


def _scene(angle=ANGLE, far_blob=True):
    """A room, a person, a bar leaving the person's edge, and a blob that touches nothing."""
    rng = np.random.default_rng(1)
    plate = rng.integers(90, 160, size=(240, 320, 3), dtype=np.uint8)
    frame = plate.copy()
    person = np.zeros((240, 320), bool)
    person[60:180, 140:180] = True
    a = np.deg2rad(angle)
    start = (179, 100)
    end = (int(round(179 + 28 * np.cos(a))), int(round(100 - 28 * np.sin(a))))
    bar = np.zeros((240, 320), np.uint8)
    cv2.line(bar, start, end, 1, 4)
    bar = bar.astype(bool) & ~person
    frame[bar] = 15
    frame[person] = 235
    blob = np.zeros((240, 320), bool)
    if far_blob:
        blob[110:118, 118:126] = True          # inside the search box, 14 px from the body
        frame[blob] = 15
    return person, frame, plate, bar, blob


def test_the_silhouette_includes_the_bar_the_person_holds():
    person, frame, plate, bar, _ = _scene()
    combined = held_silhouette(person, frame, plate)
    assert combined[person].all(), "the person must stay in their own silhouette"
    assert combined[bar].mean() > 0.9, "the held bar is missing from the silhouette"
    assert combined.sum() > person.sum() + 0.8 * bar.sum()


def test_a_blob_away_from_the_body_is_left_out():
    person, frame, plate, _, blob = _scene()
    combined = held_silhouette(person, frame, plate)
    assert not combined[blob].any(), "something that does not touch the body got in"


def test_without_a_person_there_is_no_silhouette_and_no_axis():
    _, frame, plate, _, _ = _scene()
    nobody = np.zeros((240, 320), bool)
    assert not held_silhouette(nobody, frame, plate).any()
    assert held_axis(nobody, frame, plate) is None


def test_the_axis_lies_along_the_bar():
    person, frame, plate, bar, _ = _scene()
    x1, y1, x2, y2 = held_axis(person, frame, plate)
    measured = np.degrees(np.arctan2(-(y2 - y1), x2 - x1)) % 180
    assert abs(measured - ANGLE) < 4.0, f"axis at {measured:.1f} degrees, bar at {ANGLE}"
    length = np.hypot(x2 - x1, y2 - y1)
    assert 15 < length < 32, f"axis {length:.1f} px long for a 28 px bar"
    ys, xs = np.nonzero(bar)
    assert xs.min() - 3 <= min(x1, x2) and max(x1, x2) <= xs.max() + 3


def test_no_axis_when_nothing_sticks_out_of_the_body():
    person, _, plate, _, _ = _scene()
    frame = plate.copy()
    frame[person] = 235
    assert held_axis(person, frame, plate) is None


def test_the_plate_must_match_the_frame():
    person, frame, plate, _, _ = _scene()
    with pytest.raises(ValueError, match="plate"):
        held_silhouette(person, frame, plate[:100])


# --- the plate of panels -------------------------------------------------------------

def _bright(rgb):
    """The stand-in person segmenter: the person is the only bright thing in the room."""
    mask = rgb.mean(axis=2) > 200
    return mask.astype(np.float32) if mask.sum() > 200 else None


@pytest.fixture(scope="module")
def room(tmp_path_factory):
    return held_bar_video(tmp_path_factory.mktemp("panels") / "held.mp4", absent_from=50)


def test_panels_share_one_crop_and_one_size(room):
    times = [0.2, 0.6, 1.0, 1.4, 1.8]
    picture, info = silhouette_panels(room["path"], times=times, segmenter=_bright,
                                      width=320, cols=5, panel_height=120)
    assert info["found"].tolist() == [True] * 5 and info["n_empty"] == 0
    assert len(info["times"]) == 5
    pw, ph = info["panel_size"]
    assert ph == 120
    assert picture.shape[1] == 5 * (pw + info["pad"]) + info["pad"]
    #: One crop for all: it must span the person's whole travel, not one panel's body.
    x1, _, x2, _ = info["crop"]
    first, last = room["boxes"][5], room["boxes"][45]
    assert x1 <= first[0] and x2 >= last[2]
    assert x2 - x1 > 3 * (first[2] - first[0])


def test_the_held_bar_adds_ink_to_the_panels(room):
    kwargs = dict(times=[0.4, 1.0, 1.6], segmenter=_bright, width=320, panel_height=120)
    with_bar, a = silhouette_panels(room["path"], held=True, **kwargs)
    without, b = silhouette_panels(room["path"], held=False, **kwargs)
    assert a["ink"] > b["ink"] * 1.01
    assert (a["areas"] > b["areas"]).all()


def test_an_empty_panel_is_counted_and_left_empty(room):
    #: 2.2 s is frame 55, after the person has left the room.
    with pytest.warns(RuntimeWarning, match="1 of 3 panels"):
        picture, info = silhouette_panels(room["path"], times=[0.4, 1.0, 2.2],
                                          segmenter=_bright, width=320, cols=3,
                                          panel_height=120, paper=(233, 224, 204))
    assert info["found"].tolist() == [True, True, False]
    assert info["n_empty"] == 1
    pw, ph = info["panel_size"]
    x0 = info["pad"] + 2 * (pw + info["pad"])
    panel = picture[info["top"]:info["top"] + ph, x0:x0 + pw]
    assert (panel == np.array([204, 224, 233], np.uint8)).all(), "the empty panel is not paper"


def test_regular_intervals_from_start_and_step(room):
    _, info = silhouette_panels(room["path"], n_panels=4, start=0.2, step=0.4,
                                segmenter=_bright, width=320, panel_height=100)
    assert np.allclose(info["times"], [0.2, 0.6, 1.0, 1.4])


def test_nobody_in_any_panel_is_an_error(room):
    with pytest.raises(ValueError, match="no person"):
        silhouette_panels(room["path"], times=[2.1, 2.3], segmenter=_bright, width=320)


def test_a_stick_figure_is_drawn_when_landmarks_are_given(room):
    n = len(room["boxes"])
    landmarks = np.full((n, 17, 3), np.nan)
    for i, box in enumerate(room["boxes"]):
        if box is None:
            continue
        x1, y1, x2, y2 = box
        cx = (x1 + x2) / 2
        pts = {0: (cx, y1 + 8), 5: (x1 + 6, y1 + 30), 6: (x2 - 6, y1 + 30),
               11: (x1 + 10, y1 + 75), 12: (x2 - 10, y1 + 75),
               13: (x1 + 10, y1 + 95), 14: (x2 - 10, y1 + 95),
               15: (x1 + 10, y2 - 4), 16: (x2 - 10, y2 - 4)}
        for k, (x, y) in pts.items():
            landmarks[i, k] = [x, y, 1.0]
    kwargs = dict(times=[0.4, 1.0], segmenter=_bright, width=320, panel_height=160,
                  line=(252, 250, 245))
    plain, _ = silhouette_panels(room["path"], **kwargs)
    drawn, _ = silhouette_panels(room["path"], landmarks=landmarks, **kwargs)

    def light(img):
        return int((img.astype(int).min(axis=2) > 240).sum())

    assert light(drawn) > light(plain) + 100, "no stick figure appeared on the silhouettes"


def test_the_method_writes_the_picture(room, tmp_path):
    import musicalgestures

    mg = musicalgestures.MgVideo(room["path"])
    image = mg.silhouette_panels(times=[0.4, 1.0], segmenter=_bright, width=320,
                                 panel_height=100, target_name=str(tmp_path / "p.png"))
    assert cv2.imread(image.filename) is not None
    assert mg.silhouette_panels_image is image


def test_axes_through_a_video_line_up_with_frames_or_with_times(room):
    from musicalgestures._spacetime import held_axes

    by_frame = held_axes(room["path"], every=10, segmenter=_bright, width=320)
    assert by_frame.shape == (60, 4)
    measured = np.flatnonzero(np.isfinite(by_frame[:, 0]))
    assert set(measured) <= {0, 10, 20, 30, 40} and len(measured) >= 4, measured
    assert np.isnan(by_frame[50]).all(), "an axis was found in the empty room"
    x1, y1, x2, y2 = by_frame[20]
    angle = np.degrees(np.arctan2(-(y2 - y1), x2 - x1)) % 180
    assert abs(angle - room["angle"]) < 6.0, angle
    #: The person, and with it the bar, moves to the right between the two frames.
    assert by_frame[40, [0, 2]].mean() > by_frame[10, [0, 2]].mean() + 30

    by_time = held_axes(room["path"], times=[0.4, 0.8, 2.2], segmenter=_bright, width=320)
    assert by_time.shape == (3, 4)
    assert np.allclose(by_time[0], by_frame[10], atol=1e-6)
    assert np.isnan(by_time[2]).all()


def test_the_waterfall_takes_the_held_object_too(room, tmp_path):
    """`held=True` reaches the other silhouette pictures through the same path."""
    import musicalgestures

    mg = musicalgestures.MgVideo(room["path"])
    plain = mg.silhouette_waterfall(n_samples=6, method="bgsub", keep_largest=True,
                                    target_name=str(tmp_path / "a.png"))
    held = mg.silhouette_waterfall(n_samples=6, method="bgsub", keep_largest=True, held=True,
                                   target_name=str(tmp_path / "b.png"))
    assert held.data["profiles"].shape == plain.data["profiles"].shape
    assert mg._held_plate_cache[1].shape == (mg.height, mg.width, 3)
