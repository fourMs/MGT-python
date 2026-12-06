# Annotation views

Figures that know about annotations: filmstrip, concordance, tier map, structure map.

The other views in the toolbox show the signal of a long recording. These figures, like
`Hierarchy` and the ELAN exporter, show the annotations made on it, which is what somebody
annotating hours of video works with.

## `tier_map`—where is there anything to look at

![Tier map](../images/examples/tier_map.png)

Every tier as a density band across the recording. Brightness is the fraction of each column
covered. Empty tiers are drawn as empty bands and not omitted, since the view is also meant to
show what has *not* been annotated.

## `concordance`—every instance of one category, side by side

![Concordance](../images/examples/concordance.png)

The linguist's concordance applied to video. Coding 183 proposals one at a time, hours apart,
lets a category drift, and seeing them together keeps it stable. The figure states what the
cap left out.

## `filmstrip`—what is actually happening here

![Filmstrip](../images/examples/filmstrip.png)

Keyframes on the time axis with the annotation tiers beneath them, pinned to the same
x-limits so a frame is never drawn above a span it does not belong to.

## `structure_map`—where a recording repeats itself

![Structure map](../images/examples/structure_map.png)

A self-similarity matrix with somebody's coding drawn on it. Read its warning before using
it. Its defaults were measured on a corpus, and video features failed on that corpus.

::: musicalgestures._views
