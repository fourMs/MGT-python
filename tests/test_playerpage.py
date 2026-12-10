"""A self-contained player page: the video with its visualisations and notes on one clock.

The page is for someone looking at their own recording: a musician choosing between two takes,
a dancer reviewing a rehearsal. It plays the video and runs a cursor over the strips (a
spectrogram, a motiongram), the curves (pitch, a tracked point) and the annotations, and every
one of them can be clicked to go there. The video is referenced by a relative name and never
embedded, so the page stays small and the recording stays where its owner put it.
"""
import json
import re

import numpy as np
import pytest

from musicalgestures._playerpage import player_page, resample_curve, timeline_pairs


def _payload(html):
    m = re.search(r"const D = (\{.*?\});\n", html, re.S)
    assert m, "the page carries its data as one JSON object"
    return json.loads(m.group(1))


def _take(label="Take 1", video="take1.mp4", duration=60.0):
    t = np.linspace(0, duration, 600)
    return dict(
        label=label, video=video, duration=duration,
        sections=[dict(name="Piece A", start=5.0, end=30.0)],
        strips=[dict(name="spectrogram", image=np.random.default_rng(0).random((64, 300)),
                     start=0.0, end=duration)],
        curves=[dict(name="pitch", t=t, y=50 + np.sin(t), unit="MIDI",
                     ticks=[[50, "D3"], [51, "Eb3"]])],
        keypoints=dict(names=["right hand"], t=t,
                       xy=np.stack([np.full(len(t), 0.4), np.full(len(t), 0.5)], 1)[:, None, :]),
        annotations=[dict(start=12.0, end=13.0, kind="note", text="A wrong note: B3 for B-flat 3")],
    )


def test_the_page_is_written_and_names_the_video_by_relative_path(tmp_path):
    out = player_page(tmp_path / "p.html", [_take()], title="My takes")
    html = out.read_text()
    d = _payload(html)
    assert d["takes"][0]["video"] == "take1.mp4"
    assert "$('video'" in html and "<title>My takes</title>" in html
    assert "file:" not in html and str(tmp_path) not in html


def test_playing_never_scrolls_the_page(tmp_path):
    """The comment list follows the playhead inside its own box; the reader keeps the page."""
    html = player_page(tmp_path / "p.html", [_take()]).read_text()
    assert "scrollIntoView" not in html and "ol.scrollTop" in html


def test_an_absolute_video_path_is_refused():
    """A page that names a path on one machine breaks when the folder is sent on."""
    with pytest.raises(ValueError):
        player_page("x.html", [_take(video="/home/someone/take1.mp4")])


def test_annotations_sections_and_curves_are_carried(tmp_path):
    d = _payload(player_page(tmp_path / "p.html", [_take(), _take("Take 2", "take2.mp4")]).read_text())
    assert len(d["takes"]) == 2
    a = d["takes"][0]["annotations"][0]
    assert a["start"] == 12.0 and "wrong note" in a["text"]
    assert d["takes"][0]["sections"][0]["name"] == "Piece A"
    assert d["takes"][0]["curves"][0]["ticks"][0] == [50, "D3"]
    assert d["takes"][0]["strips"][0]["png"]      # the strip is embedded as an image


def test_keypoints_are_embedded_for_the_overlay(tmp_path):
    d = _payload(player_page(tmp_path / "p.html", [_take()]).read_text())
    k = d["takes"][0]["keypoints"]
    assert k["names"] == ["right hand"]
    assert 2 * len(k["t"]) == len(k["xy"][0])      # x and y interleaved per frame


def test_resample_curve_keeps_gaps_and_caps_the_length():
    t = np.linspace(0, 100, 100000)
    y = np.sin(t)
    y[1000:2000] = np.nan
    tt, yy = resample_curve(t, y, max_points=5000)
    assert len(tt) <= 5000
    assert np.isnan(yy).any()          # a gap stays a gap, not an interpolated line


def test_timeline_pairs_are_monotone_and_thinned():
    a = np.linspace(0, 100, 5000)
    b = a * 1.1 + 3
    p = timeline_pairs(a, b, max_pairs=200)
    assert len(p) <= 200
    assert np.all(np.diff([x[0] for x in p]) >= 0) and np.all(np.diff([x[1] for x in p]) >= 0)


def test_sync_between_takes_is_carried(tmp_path):
    pairs = [[0.0, 2.0], [60.0, 62.0]]
    d = _payload(player_page(tmp_path / "p.html", [_take(), _take("Take 2", "take2.mp4")],
                             sync=[dict(a=0, b=1, pairs=pairs)]).read_text())
    assert d["sync"][0]["pairs"] == pairs


def test_a_chosen_pair_is_carried_for_more_than_two_takes(tmp_path):
    takes = [_take(f"Take {i}", f"take{i}.mp4") for i in range(4)]
    html = player_page(tmp_path / "p.html", takes, pair=(2, 0)).read_text()
    assert _payload(html)["pair"] == [2, 0]
    assert "$('select'" in html             # the pickers for any pair


def test_a_pitch_strip_carries_its_line_and_score_boxes(tmp_path):
    tk = _take()
    tk["strips"] = [dict(name="pitch", image=np.zeros((60, 100)), start=0, end=60, ymin=40, ymax=80,
                         ticks=[[48, "C3"]], overlays=[dict(t=[0, 1, 2], y=[50, 50.2, None])],
                         boxes=[[0.5, 1.5, 50]])]
    st = _payload(player_page(tmp_path / "p.html", [tk]).read_text())["takes"][0]["strips"][0]
    assert st["ymin"] == 40 and st["boxes"] == [[0.5, 1.5, 50.0]]
    assert st["overlays"][0]["y"][2] is None          # a gap stays a gap


def test_a_research_strip_is_behind_a_toggle_and_the_trails_start_off(tmp_path):
    tk = _take()
    tk["strips"].append(dict(name="functions", image=np.zeros((5, 50, 3), np.uint8), toggle="show functions",
                             legend=[["producing", "#d95f02"]]))
    tk["keypoints"]["connections"] = [[0, 0]]
    d = _payload(player_page(tmp_path / "p.html", [tk], trails=False, labels=dict(trails="vis punkter")).read_text())
    st = d["takes"][0]["strips"][1]
    assert st["toggle"] == "show functions" and st["legend"] == [["producing", "#d95f02"]]
    assert d["trails"] is False and d["labels"]["trails"] == "vis punkter"
    assert d["takes"][0]["keypoints"]["connections"] == [[0, 0]]


def test_the_description_can_be_folded_away(tmp_path):
    html = player_page(tmp_path / "p.html", [_take()], description="Long text.",
                       description_label="Summary and how to read this").read_text()
    assert _payload(html)["description_label"] == "Summary and how to read this"
    assert "det.open = false" in html                          # closed when the page opens, every time


def test_long_text_is_folded_closed_and_short_text_is_not(tmp_path):
    long = "A paragraph of explanation. " * 20
    tk = _take(); tk["summary"] = long
    html = player_page(tmp_path / "p.html", [tk], description=long).read_text()
    d = _payload(html)
    assert d["fold_over"] == 200 and len(d["description"]) > d["fold_over"]
    # the description and a take's summary fold when longer than fold_over, with a title
    assert "D.description.length > D.fold_over" in html and "T.summary.length > D.fold_over" in html
    assert "'About this page'" in html and "'Summary'" in html
    short = player_page(tmp_path / "q.html", [_take()], description="Two takes.").read_text()
    assert _payload(short)["description_label"] is None and len(_payload(short)["description"]) < 200


def test_kind_colours_add_to_and_override_the_defaults(tmp_path):
    from musicalgestures._playerpage import KIND_COLOURS
    d = _payload(player_page(tmp_path / "p.html", [_take()],
                             kind_colours={"blink": "#123456", "note": "#000000"}).read_text())
    assert d["colours"]["blink"] == "#123456" and d["colours"]["note"] == "#000000"
    assert d["colours"]["error"] == KIND_COLOURS["error"]
