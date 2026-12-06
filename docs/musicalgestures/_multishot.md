# Multi-shot

Many moments of one recording in a single picture: a chronophotograph.

The room is recovered as a [plate](_plate.md), what was there before anybody came in.
Bodies are cut out of frames spread through the recording, and all of them are laid back
onto it. One image then carries where somebody was, how they were shaped, and how far apart
the moments were.

![Multishot of the bundled dancer example](../images/examples/dancer_multishot.png)

*The bundled `dancer.avi`, six bodies. This dancer stays on one spot, so the selection
spreads over the gesture and not over the floor and the picture becomes a Marey-style
chronophotograph of the arms. A dancer who travels reads as separate figures across
the room.*

The build-up is available as a looping GIF with `animate=True`: the bare room first,
then one more body per frame in time order, with the finished composite held at the end.
The animation uses the same moments as the composite, chosen the same way.

![Animated multishot build-up of the bundled dancer example](../images/examples/dancer_multishot_build.gif)

As a method, like the rest of the object API:

```python
import musicalgestures as mg

video = mg.MgVideo("session.mp4")
video.multishot(n_bodies=8, start=1932, end=4478)   # -> MgImage
video.multishot(n_bodies=8, animate=True)           # -> looping GIF of the build-up
video.plate(width=1920)                             # the room on its own -> MgImage
```

Or as a function, when arrays are wanted and not a file:

```python
picture, plate = mg.multishot("session.mp4", n_bodies=8, start=1932, end=4478)
```

The method raises `ValueError` when no frame held a body of a plausible size. A picture of
an empty room would suggest an empty recording, when in fact the size bounds matched nothing.

## `stroboscope()` as an alias

`stroboscope()` draws silhouettes at evenly sampled times on a mean average frame, tinted
by time. It is a deprecated wrapper that delegates here until 2.0, since two functions that
make the same picture two ways would leave a reader to choose between them. Its picture is
available through the parameters of `multishot()`:

| `stroboscope()` picture | `multishot()` parameter |
|---|---|
| even sampling | `select='even'` |
| mean-average background | `background='average'` |
| time tint | `colorize=True` |
| flat or first-frame ground | `background='black' / 'white' / 'first'` |

```python
video.multishot(select='even', background='average', colorize=True)   # the stroboscope() picture
video.multishot()                                                    # the default
```

**The defaults are a design choice.** Even sampling makes two moments land in the same
place, and a mean average keeps a faint ghost of everyone who crossed, which a median plate
removes. Even spacing still answers a real question, how a body looked at regular instants
(the Muybridge reading), and a time tint belongs to that question. Spatial separation
answers where the body went.

## Frames are chosen for separation, not at intervals

Evenly spaced frames put bodies on top of each other as often as not, and two overlapping
silhouettes read as one smear, not as two moments. Candidates are scored by how far they
sit from the bodies already placed, and the greediest spacing wins.

**More bodies are not always better.** A room is finite, so each body after the first takes
the emptiest remaining spot and the spots run out. Past a dozen or so they overlap whatever
the selection does. Eight suits a studio. A long section with a lot of travel takes more.

## Give it a section, not a whole recording

A whole session is usually mostly setup, and the picture then fills with people standing
about and not with the work. `start` and `end` take seconds.

## It assumes a performer who moves through space

Separation is spatial, so a performer who stays put gives it nothing to separate. On a seated
pianist it returns heads and hands stacked in one place: the static torso is part of the
room by then, and only the moving parts survive the mask. The picture reflects what the
recording contains, which is the intended behaviour. It is then an overlay of moving limbs,
not a chronophotograph.

## What it cannot do

- **It composites whoever is in shot.** Somebody sitting at a laptop differs from the room
  like anybody else. Where that matters, mask the region or restrict the span.
- **It inherits the plate's faults exactly.** A prop that stood in the room through a break
  appears here as a hole or a ghost. `room_plate` spreads its sampling and warns when it
  cannot, and the warning should be heeded.
- **Figure-ground separation is the limit.** A dark costume against a dark background barely
  differs from the plate, and the silhouette goes semi-transparent. Rooms differ a lot
  in how well this works, and the room decides, not the setting.

::: musicalgestures._multishot
