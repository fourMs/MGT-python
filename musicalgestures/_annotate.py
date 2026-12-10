"""Three exports from one tree, and a reader so the export is not a dead end.

ELAN is the format the nesting actually fits, so it is the one with a reader. Praat
TextGrid flattens to interval tiers and TSV flattens further; both are conveniences for
tools that cannot read `.eaf`, and neither is expected to round-trip the hierarchy.

**The `.eaf` links the full session video at session-time offsets, not excerpt clips.**
An annotation made against a clip is on the clip's clock, and every use of it
afterwards has to remap --- correctly, in both directions, forever. Session time is the
only clock that stays comparable across levels and across the six recordings.

Round-trip beyond `from_elan` --- taking a student's corrected file back into a
`Hierarchy` complete with their own tiers --- is wanted eventually and not now. The
reader here exists so the writer can be tested, and is the seam that fuller import
attaches to.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from xml.dom import minidom

from musicalgestures._actions import Action
from musicalgestures._hierarchy import Hierarchy

__all__ = ["to_elan", "from_elan", "to_textgrid", "to_tsv", "timeseries_to_elan"]

#: Coarse to fine. ELAN needs a parent before its child, and so does a reader.
_ORDER = ("part", "phrase", "action")


def _ordered(hierarchy: Hierarchy, levels=None) -> list[str]:
    names = [n for n in _ORDER if n in hierarchy.levels]
    extra = [n for n in hierarchy.levels if n not in _ORDER]
    chosen = names + sorted(extra)
    return [n for n in chosen if levels is None or n in levels]


def to_elan(hierarchy: Hierarchy, video, out, levels=None, nest: bool = True,
            vocabularies=None) -> Path:
    """Write an ELAN `.eaf`, one tier per level.

    Args:
        hierarchy: The levels to write. A level with no spans still gets its tier, so
            that a tier the annotator fills herself has the same name in every session
            instead of being created by hand.
        video: Path to the FULL session video. Annotations are on the session clock.
        out: Path to write.
        levels: Which levels to write, or None for all of them.
        nest (bool): Nest each level inside the previous one. True is right for a
            hierarchy --- actions inside phrases inside parts --- and wrong for layers
            that merely coincide. Speech is not inside motion, laughter is not inside
            speech, and another researcher's reference tier is not inside anything of
            ours; nesting those asserts a containment that does not exist and stops the
            annotator drawing a span where she needs one. Defaults to True so nothing
            already exported changes.
        vocabularies (dict): Level name to the list of allowed values, written as ELAN
            controlled vocabularies so the annotator picks from a dropdown. Free text
            produces `ENJOYMENT`, `enjoyment` and `Enjoyment` in one session and nothing
            groups afterwards. Defaults to None.

    Returns:
        Path: The file written.
    """
    vocabularies = dict(vocabularies or {})
    out_path: Path = Path(out)
    names = _ordered(hierarchy, levels)

    root = ET.Element("ANNOTATION_DOCUMENT", {
        "AUTHOR": "musicalgestures", "DATE": "1970-01-01T00:00:00+00:00",
        "FORMAT": "3.0", "VERSION": "3.0"})
    header = ET.SubElement(root, "HEADER",
                           {"MEDIA_FILE": "", "TIME_UNITS": "milliseconds"})
    vpath = Path(video)
    ET.SubElement(header, "MEDIA_DESCRIPTOR", {
        "MEDIA_URL": vpath.as_uri() if vpath.is_absolute() else f"file://{video}",
        "RELATIVE_MEDIA_URL": f"./{vpath.name}",
        "MIME_TYPE": "video/mp4"})

    order = ET.SubElement(root, "TIME_ORDER")
    slots, counter = {}, [0]

    def slot(t: float) -> str:
        """One time slot per distinct millisecond, as ELAN expects."""
        ms = int(round(t * 1000.0))
        if ms not in slots:
            counter[0] += 1
            sid = f"ts{counter[0]}"
            slots[ms] = sid
            ET.SubElement(order, "TIME_SLOT", {"TIME_SLOT_ID": sid,
                                               "TIME_VALUE": str(ms)})
        return slots[ms]

    #: Every boundary is registered before any tier is written, so the TIME_ORDER
    #: block is complete and in file order before anything refers into it.
    for name in names:
        for a in hierarchy.levels[name]:
            slot(a.start)
            slot(a.end)

    aid = [0]
    for i, name in enumerate(names):
        #: A ROOT TIER AND A CHILD TIER NEED DIFFERENT LINGUISTIC TYPES. ELAN requires
        #: that any tier with a PARENT_REF use a type carrying a CONSTRAINTS attribute,
        #: and refuses the file otherwise --- so exporting every tier with one
        #: unconstrained type produces a well-formed document that ELAN will not open,
        #: which is the only thing the export exists to do.
        if name in vocabularies:
            ltype = f"cv_{name}"
        elif nest and i:
            ltype = "subdivision"
        else:
            ltype = "segmentation"
        attrs = {"TIER_ID": name, "LINGUISTIC_TYPE_REF": ltype}
        if nest and i and name not in vocabularies:
            #: Nested, because the hierarchy is the point. A flat set of tiers would
            #: export the spans and lose what relates them.
            attrs["PARENT_REF"] = names[i - 1]
        tier = ET.SubElement(root, "TIER", attrs)
        for a in hierarchy.levels[name]:
            aid[0] += 1
            ann = ET.SubElement(tier, "ANNOTATION")
            al = ET.SubElement(ann, "ALIGNABLE_ANNOTATION", {
                "ANNOTATION_ID": f"a{aid[0]}",
                "TIME_SLOT_REF1": slot(a.start), "TIME_SLOT_REF2": slot(a.end)})
            value = a.labels.get(name, "")
            agreement = a.features.get("agreement")
            if agreement and agreement != "both":
                #: An uncertain boundary says so in the file as well as on the figure,
                #: so a student working only in ELAN still knows which to distrust.
                value = f"{value} [{agreement}]".strip()
            ET.SubElement(al, "ANNOTATION_VALUE").text = value

    #: An empty tier the student writes into. It exists in the exported file rather
    #: than being created by hand, so the tier name is the same in every session.
    #: An empty tier the student writes into, TIME-ALIGNABLE so they can draw their own
    #: spans inside an action --- which is what annotating gesture phases requires. It
    #: exists in the exported file rather than being created by hand, so the tier name
    #: is the same in every session.
    #: Only when nesting. In flat mode the caller declares its own tiers, empty ones
    #: included, and adding a second unexplained free-text tier beside theirs invites an
    #: annotator to put half her notes in each.
    if nest and "annotation" not in hierarchy.levels:
        ET.SubElement(root, "TIER", {"TIER_ID": "annotation",
                                     "LINGUISTIC_TYPE_REF": "subdivision",
                                     "PARENT_REF": names[-1] if names else "part"})

    ET.SubElement(root, "LINGUISTIC_TYPE", {"LINGUISTIC_TYPE_ID": "segmentation",
                                            "TIME_ALIGNABLE": "true",
                                            "GRAPHIC_REFERENCES": "false"})
    ET.SubElement(root, "LINGUISTIC_TYPE", {"LINGUISTIC_TYPE_ID": "subdivision",
                                            "TIME_ALIGNABLE": "true",
                                            "CONSTRAINTS": "Included_In",
                                            "GRAPHIC_REFERENCES": "false"})
    for name, values in vocabularies.items():
        #: TIME_ALIGNABLE stays true: she must be able to draw the span as well as pick
        #: its label, which is what annotating anything of her own requires.
        ET.SubElement(root, "LINGUISTIC_TYPE", {
            "LINGUISTIC_TYPE_ID": f"cv_{name}", "TIME_ALIGNABLE": "true",
            "GRAPHIC_REFERENCES": "false",
            "CONTROLLED_VOCABULARY_REF": f"cv_{name}_values"})

    #: The stereotype each constrained type names must itself be declared, and the
    #: element order matters: ELAN's schema puts CONSTRAINT after LINGUISTIC_TYPE.
    ET.SubElement(root, "CONSTRAINT", {
        "STEREOTYPE": "Included_In",
        "DESCRIPTION": "Time alignable annotations within the parent annotation's "
                       "time interval, gaps are allowed"})

    if vocabularies:
        #: EAF 3.0 resolves every LANG_REF against a LANGUAGE element in the document.
        #: Without this the file is well-formed XML that ELAN objects to, which is the
        #: same class of fault as an export ELAN will not open.
        ET.SubElement(root, "LANGUAGE", {
            "LANG_DEF": "http://cdb.iso.org/lg/CDB-00130975-001",
            "LANG_ID": "und", "LANG_LABEL": "undetermined (und)"})

    for name, values in vocabularies.items():
        cv = ET.SubElement(root, "CONTROLLED_VOCABULARY",
                           {"CV_ID": f"cv_{name}_values"})
        ET.SubElement(cv, "DESCRIPTION", {"LANG_REF": "und"}).text = name
        for j, value in enumerate(values):
            entry = ET.SubElement(cv, "CV_ENTRY_ML",
                                  {"CVE_ID": f"cve_{name}_{j}"})
            ET.SubElement(entry, "CVE_VALUE",
                          {"LANG_REF": "und"}).text = str(value)

    xml = minidom.parseString(ET.tostring(root)).toprettyxml(indent=" ")
    out_path.write_text(xml)
    return out_path


def from_elan(path) -> Hierarchy:
    """Read an `.eaf` back into a `Hierarchy`.

    This exists so `to_elan` can be tested against something other than its own
    output being well-formed, and is the seam a fuller importer attaches to.
    """
    root = ET.parse(str(path)).getroot()
    #: A slot without a TIME_VALUE is a malformed file. Skipping it and failing later
    #: on a missing key beats int(None) raising TypeError from inside a comprehension.
    times = {ts.get("TIME_SLOT_ID"): int(tv)
             for ts in root.iter("TIME_SLOT")
             if (tv := ts.get("TIME_VALUE")) is not None}
    levels: dict = {}
    for tier in root.iter("TIER"):
        name = tier.get("TIER_ID")
        spans = []
        for al in tier.iter("ALIGNABLE_ANNOTATION"):
            v = al.find("ANNOTATION_VALUE")
            label = (v.text or "").strip() if v is not None else ""
            spans.append(Action(start=times[al.get("TIME_SLOT_REF1")] / 1000.0,
                                end=times[al.get("TIME_SLOT_REF2")] / 1000.0,
                                source="elan",
                                labels={name: label} if label else {}))
        if spans:
            levels[name] = spans
    return Hierarchy(levels=levels)


def to_textgrid(hierarchy: Hierarchy, out, levels=None, xmax=None) -> Path:
    """Write a Praat TextGrid with one interval tier per level.

    Flattened: TextGrid has no nesting, so the hierarchy is exported as parallel tiers
    and the relationship between them is not carried. That is a property of the format
    and is stated rather than worked around.
    """
    out_path: Path = Path(out)
    names = _ordered(hierarchy, levels)
    spans = {n: sorted(hierarchy.levels[n], key=lambda a: a.start) for n in names}
    if xmax is None:
        xmax = max((a.end for v in spans.values() for a in v), default=0.0)

    lines = ['File type = "ooTextFile"', 'Object class = "TextGrid"', "",
             "xmin = 0", f"xmax = {xmax}", "tiers? <exists>",
             f"size = {len(names)}", "item []:"]
    for i, name in enumerate(names, start=1):
        #: Praat requires a partition with no holes, so the gaps between spans are
        #: written as empty intervals rather than omitted.
        intervals, t = [], 0.0
        for a in spans[name]:
            if a.start > t:
                intervals.append((t, a.start, ""))
            intervals.append((a.start, a.end, a.labels.get(name, "")))
            t = a.end
        if t < xmax:
            intervals.append((t, xmax, ""))

        lines += [f" item [{i}]:", '  class = "IntervalTier"',
                  f'  name = "{name}"', "  xmin = 0", f"  xmax = {xmax}",
                  f"  intervals: size = {len(intervals)}"]
        for j, (s, e, text) in enumerate(intervals, start=1):
            lines += [f"  intervals [{j}]:", f"   xmin = {s}", f"   xmax = {e}",
                      f'   text = "{text}"']
    out_path.write_text("\n".join(lines) + "\n")
    return out_path


def to_tsv(hierarchy: Hierarchy, out, levels=None) -> Path:
    """Write every span as a row, with what produced it and how sure it is.

    The flattest export, and the one that carries the most: `agreement` travels here
    even though TextGrid has nowhere to put it, so a boundary's status is not lost by
    choosing a different tool.
    """
    out_path: Path = Path(out)
    names = _ordered(hierarchy, levels)
    rows = ["\t".join(["level", "start", "end", "label", "source", "agreement",
                       "duration"])]
    for name in names:
        for a in sorted(hierarchy.levels[name], key=lambda x: x.start):
            rows.append("\t".join([
                name, f"{a.start:.3f}", f"{a.end:.3f}",
                str(a.labels.get(name, "")), a.source,
                str(a.features.get("agreement", "")), f"{a.duration:.3f}"]))
    out_path.write_text("\n".join(rows) + "\n")
    return out_path


#: ELAN's colours for time-series tracks, cycled: the RITMO petrol, red and turquoise first.
_TRACK_COLOURS = ("0,77,97", "255,80,47", "91,209,215", "120,120,120", "160,90,160", "60,140,60")


#: The MIME types ELAN itself writes for media, by file extension; anything else is video.
_ELAN_MIME = {".wav": "audio/x-wav", ".mp3": "audio/mpeg", ".flac": "audio/flac", ".m4a": "audio/mp4",
              ".aif": "audio/x-aiff", ".aiff": "audio/x-aiff", ".mp4": "video/mp4", ".mov": "video/quicktime",
              ".mpg": "video/mpeg", ".mpeg": "video/mpeg"}


def timeseries_to_elan(table, video, out, columns, hierarchy: Hierarchy | None = None,
                       vocabularies=None, ranges=None, units=None, extra_media=()) -> Path:
    """Write curves and spans for ELAN: an `.eaf` with tiers, linked to the curves.

    Three files are written beside each other, named from `out`:

    - ``<out>.eaf``: the video, one flat tier per level of `hierarchy` (layers, not
      nested, see `to_elan`), and a link to the time-series configuration;
    - ``<out>_timeseries.csv``: time in seconds in the first column, then one column per
      curve, no header, which is the form ELAN's CSV reader takes;
    - ``<out>_tsconf.xml``: ELAN's description of the tracks in that file, with a range
      and a colour each, so they appear in a time-series viewer under the video.

    In ELAN the tracks are shown with View > Time Series Viewer (or the viewer's menu,
    "Add track"). If ELAN does not pick up the configuration, the same CSV can be added
    by hand in Edit > Linked Files, with the first column as time.

    Args:
        table: A pandas DataFrame with a ``time_s`` column, such as `face_expressions()`
            returns, or any table of curves on the video's clock.
        video: The video the times refer to.
        out: Path without or with the `.eaf` suffix.
        columns: The curves to write, in order.
        hierarchy (Hierarchy, optional): Spans to write as tiers. Defaults to None, curves
            only.
        vocabularies (dict, optional): Passed to `to_elan`.
        ranges (dict, optional): Column to ``(min, max)`` for ELAN's vertical axis. Defaults
            to the column's own minimum and maximum.
        units (dict, optional): Column to a unit written in the track description.
        extra_media (sequence, optional): Further media files, such as a second camera or
            the sound recorded separately. Each is a path, or a `(path, offset_s)` pair for a
            file on another clock: `offset_s` is the file's own time at the video's zero, so a
            recorder started 0.033 s before the camera gives 0.033 (ELAN's `TIME_ORIGIN`).
            Audio files are added as audio, which ELAN plays and draws as a waveform.
            Defaults to none.

    Returns:
        Path: The `.eaf` file.
    """
    import numpy as np

    if hierarchy is not None:
        #: `to_elan` writes the label stored under the level's own name. A span labelled
        #: under another key (`face_segments` uses the channel) keeps that label.
        for name, spans in hierarchy.levels.items():
            for a in spans:
                if name not in a.labels and a.labels:
                    a.labels[name] = next(iter(a.labels.values()))

    out = Path(out)
    stem = out.with_suffix("") if out.suffix == ".eaf" else out
    eaf: Path = Path(f"{stem}.eaf")
    csv_path, conf = Path(f"{stem}_timeseries.csv"), Path(f"{stem}_tsconf.xml")
    eaf.parent.mkdir(parents=True, exist_ok=True)
    cols = list(columns)
    data = table[["time_s"] + cols].to_numpy(float)
    #: ELAN's reader takes numbers only; a missing value is written as an empty field.
    with open(csv_path, "w") as fh:
        for row in data:
            fh.write(f"{row[0]:.3f}," + ",".join("" if not np.isfinite(v) else f"{v:.4f}"
                                                  for v in row[1:]) + "\n")

    ranges, units = dict(ranges or {}), dict(units or {})
    ts = ET.Element("timeseries", {"date": "1970-01-01T00:00:00+00:00", "version": "1.0"})
    src = ET.SubElement(ts, "tracksource", {"sample-type": "Continuous Rate",
                                            "source-url": csv_path.resolve().as_uri(),
                                            "time-column": "0"})
    ET.SubElement(src, "property", {
        "key": "provider",
        "value": "mpi.eudico.client.annotator.timeseries.csv.CSVServiceProvider"})
    for i, col in enumerate(cols):
        vals = data[:, i + 1]
        lo, hi = ranges.get(col, (float(np.nanmin(vals)) if np.isfinite(vals).any() else 0.0,
                                  float(np.nanmax(vals)) if np.isfinite(vals).any() else 1.0))
        tr = ET.SubElement(src, "track", {"derivative": "0", "name": col})
        ET.SubElement(tr, "property", {"key": "detect-range", "value": "false"})
        pos = ET.SubElement(tr, "sample-position")
        ET.SubElement(pos, "pos", {"col": str(i + 1), "row": "0"})
        ET.SubElement(tr, "description").text = col
        ET.SubElement(tr, "units").text = units.get(col, "")
        ET.SubElement(tr, "range", {"min": f"{lo:.4f}", "max": f"{hi:.4f}"})
        ET.SubElement(tr, "color").text = _TRACK_COLOURS[i % len(_TRACK_COLOURS)]
    conf.write_text(minidom.parseString(ET.tostring(ts)).toprettyxml(indent=" "))

    to_elan(hierarchy or Hierarchy(levels={}), Path(video).resolve(), eaf, nest=False,
            vocabularies=vocabularies)
    #: The link sits in the header, after the media descriptor, as ELAN writes it itself.
    tree = ET.parse(eaf)
    header = tree.getroot().find("HEADER")
    assert header is not None
    for extra in extra_media:
        path, offset = (extra, 0.0) if isinstance(extra, (str, Path)) else extra
        ep = Path(path).resolve()
        attrs = {"MEDIA_URL": ep.as_uri(), "RELATIVE_MEDIA_URL": f"./{ep.name}",
                 "MIME_TYPE": _ELAN_MIME.get(ep.suffix.lower(), "video/mp4")}
        if offset:
            attrs["TIME_ORIGIN"] = str(int(round(1000 * float(offset))))
        ET.SubElement(header, "MEDIA_DESCRIPTOR", attrs)
    ET.SubElement(header, "LINKED_FILE_DESCRIPTOR", {
        "LINK_URL": conf.resolve().as_uri(), "RELATIVE_LINK_URL": f"./{conf.name}",
        "MIME_TYPE": "text/xml"})
    #: Relative links from the folder of the .eaf, so the set opens on another machine when
    #: the folder is copied with the videos in their place.
    import os
    for md in header.findall("MEDIA_DESCRIPTOR"):
        from urllib.parse import urlparse
        from urllib.request import url2pathname
        # url2pathname, not the bare URL path: on Windows that is "/D:/..." and not absolute
        target = Path(url2pathname(urlparse(md.get("MEDIA_URL", "")).path))
        if target.is_absolute():
            md.set("RELATIVE_MEDIA_URL", "./" + Path(os.path.relpath(target, eaf.resolve().parent)).as_posix())
    xml = minidom.parseString(ET.tostring(tree.getroot())).toprettyxml(indent=" ")
    eaf.write_text("\n".join(l for l in xml.splitlines() if l.strip()) + "\n")
    return eaf
