"""Facial expression: the parts with a right answer, without the model.

`face_expressions()` itself needs MediaPipe and its model, so it is run on real video by
hand; what is tested here is the arithmetic around it and the ELAN export.
"""
import math
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pytest

import musicalgestures as mg
from musicalgestures._hierarchy import Hierarchy


def rot(yaw=0.0, pitch=0.0, roll=0.0):
    """A 4 x 4 transform from angles in degrees, in the order head_angles() undoes."""
    y, p, r = (math.radians(a) for a in (yaw, pitch, roll))
    rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    m = np.eye(4)
    m[:3, :3] = rz @ ry @ rx
    return m


@pytest.mark.parametrize("yaw,pitch,roll", [(0, 0, 0), (20, 0, 0), (0, -15, 0), (0, 0, 10), (25, 10, -5)])
def test_head_angles_recover_the_rotation(yaw, pitch, roll):
    got = mg.head_angles(rot(yaw, pitch, roll))
    assert got == pytest.approx((yaw, pitch, roll), abs=1e-6)


def table(values, fps=30.0, face=None):
    t = np.arange(len(values)) / fps
    return pd.DataFrame({"time_s": t, "face": face if face is not None else 1, "smile": values})


def test_face_segments_finds_the_span_and_closes_a_blink():
    v = np.zeros(300)
    v[60:150] = 0.8
    v[100:103] = 0.0          # a three-frame dip inside, shorter than min_gap_s
    spans = mg.face_segments(table(v), "smile", threshold=0.5)
    assert len(spans) == 1
    assert spans[0].start == pytest.approx(2.0, abs=0.05)
    assert spans[0].end == pytest.approx(5.0, abs=0.05)
    assert spans[0].labels["smile"] == "smile"
    assert spans[0].features["peak"] == pytest.approx(0.8)


def test_face_segments_missing_face_is_not_a_span_and_nothing_is_nothing():
    v = np.full(200, np.nan)
    assert mg.face_segments(table(v, face=0), "smile", threshold=0.1) == []
    assert mg.face_segments(table(np.zeros(200)), "smile", threshold=0.5) == []


def test_timeseries_to_elan_writes_tiers_tracks_and_links(tmp_path):
    video = tmp_path / "a video.mp4"
    video.write_bytes(b"")
    second = tmp_path / "b.mp4"
    second.write_bytes(b"")
    v = np.zeros(300)
    v[60:150] = 0.8
    df = table(v)
    df.loc[10, "smile"] = np.nan
    spans = mg.face_segments(df, "smile", threshold=0.5)
    eaf = mg.timeseries_to_elan(df, video, tmp_path / "out" / "set", ["smile"],
                                hierarchy=Hierarchy(levels={"smiling": spans, "notes": []}),
                                ranges={"smile": (0, 1)}, extra_media=[second])
    root = ET.parse(eaf).getroot()
    media = root.findall("HEADER/MEDIA_DESCRIPTOR")
    assert [m.get("RELATIVE_MEDIA_URL") for m in media] == ["./../a video.mp4", "./../b.mp4"]
    link = root.find("HEADER/LINKED_FILE_DESCRIPTOR")
    assert link.get("RELATIVE_LINK_URL") == "./set_tsconf.xml"
    tiers = {t.get("TIER_ID"): t for t in root.findall("TIER")}
    assert set(tiers) == {"smiling", "notes"}
    values = [a.text for a in tiers["smiling"].iter("ANNOTATION_VALUE")]
    assert values == ["smile"]
    rows = (tmp_path / "out" / "set_timeseries.csv").read_text().splitlines()
    assert len(rows) == 300 and rows[0] == "0.000,0.0000" and rows[10].endswith(",")
    conf = ET.parse(tmp_path / "out" / "set_tsconf.xml").getroot()
    track = conf.find("tracksource/track")
    assert track.get("name") == "smile"
    assert track.find("range").get("max") == "1.0000"
    assert conf.find("tracksource").get("time-column") == "0"


def test_timeseries_to_elan_audio_with_offset(tmp_path):
    import xml.etree.ElementTree as ET
    import pandas as pd
    import musicalgestures as mg
    video, audio = tmp_path / "cam.mp4", tmp_path / "piano.wav"
    video.write_bytes(b"")
    audio.write_bytes(b"")
    table = pd.DataFrame({"time_s": [0.0, 0.5, 1.0], "smile": [0.1, 0.5, 0.2]})
    eaf = mg.timeseries_to_elan(table, video, tmp_path / "out" / "s", ["smile"],
                                extra_media=[(audio, 0.033)])
    md = ET.parse(eaf).getroot().find("HEADER").findall("MEDIA_DESCRIPTOR")
    wav = [m for m in md if m.get("MEDIA_URL").endswith("piano.wav")][0]
    assert wav.get("MIME_TYPE") == "audio/x-wav"
    assert wav.get("TIME_ORIGIN") == "33"
    assert wav.get("RELATIVE_MEDIA_URL") == "./../piano.wav"


def _face_table(seconds=20, fps=30):
    """A synthetic face_expressions() table: lids half open with a raised baseline (a glance down)
    from 8 to 12 s, two brief blinks at 3 s and 10 s, a smile from 15 to 17 s, and the head
    dipping 10 degrees for half a second at 5 s."""
    import pandas as pd
    t = np.arange(int(seconds * fps)) / fps
    n = len(t)
    down = np.where((t > 8) & (t < 12), 0.7, 0.1)
    blink = 0.05 + 0.3 * ((t > 8) & (t < 12))
    for c in (3.0, 10.0):
        blink = blink + 0.6 * np.exp(-0.5 * ((t - c) / 0.04) ** 2)
    smile = np.where((t > 15) & (t < 17), 0.7, 0.02)
    pitch = -10 * np.exp(-0.5 * ((t - 5) / 0.12) ** 2)
    return pd.DataFrame({"time_s": t, "face": np.ones(n), "eyeBlinkLeft": blink, "eyeBlinkRight": blink,
                         "eyeLookDownLeft": down, "eyeLookDownRight": down, "smile": smile,
                         "head_pitch": pitch, "head_yaw": np.zeros(n)})


def test_face_events_finds_each_kind():
    import musicalgestures as mg
    ev = mg.face_events(_face_table())
    assert [round((a.start + a.end) / 2) for a in ev["blink"]] == [3, 10]   # the glance is not a blink
    assert len(ev["gaze down"]) == 1 and 7.5 < ev["gaze down"][0].start < 8.5
    assert len(ev["smile"]) == 1 and abs(ev["smile"][0].start - 15) < 0.1
    assert [round(a.start) for a in ev["head down"]] == [5] and ev["head up"] == []
    assert ev["head left"] == [] and ev["head right"] == []


def test_face_events_missing_face_starts_nothing():
    import musicalgestures as mg
    d = _face_table()
    cols = [c for c in d.columns if c not in ("time_s", "face")]
    d.loc[d.time_s.between(2, 4), cols] = np.nan        # the face is lost over the first blink
    d.loc[d.time_s.between(2, 4), "face"] = 0
    ev = mg.face_events(d)
    assert [round((a.start + a.end) / 2) for a in ev["blink"]] == [10]


def test_face_events_empty_table():
    import pandas as pd
    import musicalgestures as mg
    ev = mg.face_events(pd.DataFrame({"time_s": [0.0, 0.1]}))
    assert set(ev) >= {"blink", "gaze down", "smile"} and all(v == [] for v in ev.values())


def test_follow_boxes_track_and_stay_inside():
    from musicalgestures._face import _follow_boxes
    centres = np.column_stack([np.linspace(10, 500, 50), np.full(50, 100.0)])
    centres[20:25] = np.nan                                  # a gap in the pose is bridged
    b = _follow_boxes(centres, 50, 518, 496, size=90)
    assert (b[:, 2] == 90).all()
    assert b[0, 0] == 0 and b[-1, 0] == 518 - 90             # kept inside the frame
    assert (np.diff(b[:, 0]) >= 0).all()                     # follows the head


def test_follow_boxes_size_from_pose_ears():
    from musicalgestures._face import _follow_boxes
    lm = np.full((10, 33, 3), np.nan)
    lm[:, 0, :2] = [200, 150]
    lm[:, 7, :2] = [190, 150]
    lm[:, 8, :2] = [212, 150]                                # ears 22 px apart
    b = _follow_boxes({"landmarks": lm}, 10, 518, 496)
    assert (b[:, 2] == 88).all()


def test_face_expressions_rejects_crop_and_follow(tmp_path):
    import pytest
    import musicalgestures as mg
    with pytest.raises(ValueError):
        mg.face_expressions(tmp_path / "x.mp4", crop=(0, 0, 10, 10), follow=np.zeros((5, 2)))


def test_face_events_of_one_kind_never_overlap():
    import musicalgestures as mg
    d = _face_table()
    t = d.time_s.to_numpy()
    d["head_pitch"] += -10 * np.exp(-0.5 * ((t - 13.0) / 0.15) ** 2) - 10 * np.exp(-0.5 * ((t - 13.45) / 0.15) ** 2)
    ev = mg.face_events(d)
    for kind, acts in ev.items():
        for a, b in zip(acts, acts[1:]):
            assert b.start >= a.end, kind
    assert len(ev["head down"]) == 3                         # the one at 5 s and the close pair


def test_face_box_is_square_with_margin_and_inside_the_frame():
    from types import SimpleNamespace as P
    from musicalgestures._face import face_box
    lm = [P(x=0.4, y=0.4), P(x=0.6, y=0.5)]                 # 40 x 20 px in a 200 x 200 frame
    x0, y0, x1, y1 = face_box(lm, 200, 200)
    assert (x1 - x0, y1 - y0) == (52, 52)                    # the longer side, times 1.3
    assert face_box([P(x=0.0, y=0.0), P(x=0.1, y=0.1)], 200, 200)[:2] == (0, 0)


def test_affect_reads_valence_and_arousal_from_the_logits():
    from types import SimpleNamespace as P
    from musicalgestures._face import _affect

    class Fake:
        def predict_emotions(self, faces, logits=True):
            assert faces[0].shape == (224, 224, 3)
            return ["x"], np.array([[0] * 8 + [0.4, -0.2]])
    frame = np.zeros((100, 100, 3), np.uint8)
    out = _affect(Fake(), frame, [P(x=0.3, y=0.3), P(x=0.7, y=0.7)])
    assert out == {"valence": 0.4, "arousal": -0.2}
    assert _affect(Fake(), frame, [P(x=0.5, y=0.5), P(x=0.51, y=0.51)]) == {}   # too small
