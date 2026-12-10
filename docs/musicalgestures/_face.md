# Face

Facial actions and head angles per frame, from video alone: MediaPipe's 52 blendshape scores (0 to 1), yaw, pitch and roll, and composites such as smile, brow raise and eye closure. The scores measure how far a part of the face moved; they do not name emotions. A frame without a face carries NaN, not a neutral face. `face_segments()` turns a channel into spans, and `timeseries_to_elan()` in [`_annotate`](_annotate.md) writes the curves and spans for ELAN.

::: musicalgestures._face
