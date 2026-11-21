# Events as shapes: goal points with a spread, and fuzzy boundaries

ARJ, 21 November 2026: explore events "not as points in time, but as shapes. The beginning and end of the shapes would be fuzzy. The goal point with some distribution around them is the more interesting and perceptual reference." This plan says what that means in the toolbox, how it would be computed, and how to check that it is perceptual.

## The idea

MGT represents an action as an interval: `Action(start, end)` in `_actions.py`, made by `segment_actions` from where an envelope crosses a threshold. Events elsewhere are points: the peaks of `pick_peaks`, the impacts of `impact_detection`, the onsets compared in `_events.py`. Both force a hard edge where the motion has none.

Two lines of work suggest a different reference. Godøy's goal points and coarticulation: an action is organised around a goal, and neighbouring actions merge into each other instead of following one after another. The perceptual centre (P-centre) of a sound: the moment a sound is heard to happen is not its onset. The movement counterpart is that the moment an action is seen to happen is its goal (the impact, the apex, the turning point), and that the moment has a spread.

So an event becomes a shape: a goal point, a spread around it, and a membership curve that rises and falls with fuzzy ends.

## Data model

Additive, so nothing that reads `Action` today breaks:

| Field | What | Unit |
|---|---|---|
| `goal` | The goal point | seconds |
| `goal_sd` | The spread of the goal point | seconds |
| `membership` | The curve from 0 to 1 over the action's support, sampled at the envelope's rate | array, with its own time base |
| `start`, `end` | Kept, now defined as where `membership` crosses a level (default 0.5), so every existing export still works | seconds |
| `start_range`, `end_range` | Where the curve crosses a lower and a higher level (default 0.2 and 0.8), so a boundary is reported as a range | seconds, pairs |

Shapes may overlap. Two actions whose curves overlap are coarticulated, and the overlap is a measure, not an error to be resolved.

## Computing a shape

1. Goal point. Per kind of action, a kinematic rule, chosen by argument:
   - `peak`: the maximum of the smoothed envelope (quantity of motion, speed).
   - `stop`: the velocity minimum after a velocity peak, for reaching and placing.
   - `impact`: the acceleration maximum, for strikes, matching `impact_detection`.
2. Spread, from three sources that can be compared:
   - Sharpness: the curvature of the envelope at the goal point, converted to a width.
   - Scale: how far the goal point moves when the smoothing is varied over a range of scales.
   - Detectors: how far the goal points of different envelopes or pose backends lie from each other, reusing the detector-agreement tooling of the pose backends.
   The plan is to compute all three on the test recordings and see whether they agree before choosing a default.
3. Membership. The envelope between the neighbouring minima on either side of the goal point, normalised to 1 at the goal. A simple first version; a fitted shape (two half-Gaussians, or a skewed curve) can replace it if the raw envelope is too noisy.

## What it changes in the toolbox

- `_events.py`. `event_alignment` asks whether events of two streams fall near each other, using point distances against a surrogate. With shapes it can also ask how much the two streams' distributions overlap: a stroke and a note 80 ms apart are together when both are broad and apart when both are sharp. The surrogate test stays.
- Exports. The HED and BIDS events (#386, #387) get a `goal` column beside `onset` and `duration`. ELAN (`to_elan`) gets a point tier for the goal points beside the interval tier. `to_tsv` gets the new fields.
- Figures. The timeline (`_timeline.py`) draws an action as a filled curve, with the goal point marked, rather than as a box.
- Hierarchy. Phrase and part levels can be built from overlapping shapes; a part boundary becomes the region where the membership of both neighbours is low.

## Checking that it is perceptual

The goal point is only the perceptual reference if people agree with it. A small experiment, which also gives the toolbox a check that can fail:

1. Short video clips of single actions and of sequences: strikes, reaches, bowing, conducting, dance steps. With sound and without.
2. Participants tap along with the moment each action happens, several times per clip.
3. The distribution of the taps for each action is its measured perceptual shape: a mean and a spread.
4. Compare with the detected goal point and `goal_sd`: the error in the mean, and whether the detected spread grows where the taps spread.

The prediction to test: the taps cluster around the goal point, not the onset, and the spread of the taps follows the sharpness of the motion. If the taps cluster at the onset instead, the onset is the reference and the plan changes.

## Order of work

1. A notebook on two recordings (a percussionist and a pianist), computing goal points, the three spreads and the membership curves, with figures. No change to the toolbox yet.
2. If the spreads agree well enough to choose one: the new fields on `Action`, and a `shape_actions()` that adds them to the output of `segment_actions`.
3. The exports and the timeline figure.
4. Shape overlap in `_events.py`.
5. The tapping experiment, as a study of its own, with its own ethics and data plan.

## Questions

- [Should the default level for `start` and `end` be 0.5, or the threshold `segment_actions` uses now, so that existing results do not move? Recommendation: the current threshold by default, so results are unchanged until a study asks for the new definition.]
- [Is the tapping experiment a MishMash, RITMO or student project? Recommendation: a master's project in the fourMs Lab, with the clips from existing recordings so no new recording is needed.]
- [Which of Godøy's texts on goal points should the docs cite? Recommendation: ask Rolf Inge which he considers the reference.]
