"""Action functions: labelled motion as spans, and the share of each function per window."""
import numpy as np

from musicalgestures._functions import ACTION_FUNCTIONS, function_spans, function_summary


def test_the_four_functions_in_taxonomy_order():
    assert list(ACTION_FUNCTIONS) == ["sound-producing", "sound-facilitating",
                                      "sound-accompanying", "communicative"]


def test_labels_become_spans_and_short_interruptions_are_bridged():
    t = np.arange(100) / 10.0
    lab = [""] * 10 + ["sound-producing"] * 30 + [""] * 2 + ["sound-producing"] * 30 + [""] * 28
    s = function_spans(t, lab, energy=np.ones(100), min_span=0.3, part="arm")
    assert len(s) == 1
    assert s[0]["start"] == 1.0 and abs(s[0]["end"] - 7.2) < 1e-9
    assert s[0]["part"] == "arm"


def test_detail_after_the_colon():
    t = np.arange(20) / 10.0
    s = function_spans(t, ["sound-facilitating: phrasing"] * 20)
    assert s[0]["function"] == "sound-facilitating" and s[0]["detail"] == "phrasing"


def test_a_run_shorter_than_min_span_is_dropped():
    t = np.arange(30) / 10.0
    s = function_spans(t, [""] * 10 + ["communicative"] * 2 + [""] * 18, min_span=0.3)
    assert s == []


def test_summary_shares_of_time_and_energy():
    t = np.arange(100) / 10.0
    lab = ["sound-producing"] * 50 + ["sound-facilitating"] * 50
    e = np.r_[np.full(50, 3.0), np.full(50, 1.0)]
    s = function_spans(t, lab, energy=e, part="arm")
    out = function_summary(s, {"piece": (0.0, 10.0)})["piece"]["arm"]
    assert out["sound-producing"]["time_pct"] == 50.0
    assert out["sound-producing"]["energy_pct"] == 75.0
