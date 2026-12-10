# Face

Facial actions and head angles per frame, from video alone: MediaPipe's 52 blendshape scores (0 to 1), yaw, pitch and roll, and composites such as smile, brow raise and eye closure. The scores measure how far a part of the face moved; they do not name emotions. A frame without a face carries NaN, not a neutral face. `affect` adds a model's valence and arousal (an attribution, not a movement), `follow` crops around a moving head from its pose, `face_events()` finds the actions of the face with an onset and an end (blinks, gaze down, smiles, head movements), `face_segments()` turns any channel into spans, and `timeseries_to_elan()` in [`_annotate`](_annotate.md) writes the curves and spans for ELAN.

::: musicalgestures._face
