# Spray on the boat's camera: the comparison with real clips

**The sections up to 25 Dec are about earlier models. Since 26 Dec 2026 the aim is an effect that looks right, judged by eye: see the last section.** The measures
below have not been run on it, so no match or miss is claimed for it.

**All numbers up to 25 Dec were measured while spray could fly through the boat** (found on 26 Dec: 38-45 % of the puffs' positions lay inside the hull; the older source was not counted). They
stay here as they were measured. What they say about how much is hidden, how long spray is seen and how the sensors agree must be measured again before it is used; the same
goes for lidar results of spray from before that day (tools/analysis/lidar_spray.py).

## Plan (committed before any picture of ours was made or measured; later text only adds to it)

Tool: `tools/perception/camera_clips.py`. Two openly licensed clips from Wikimedia Commons, kept outside the repo:
"Raz de Sein, passage du Trouz yar" (Calcineur, CC BY-SA 3.0), filmed on board a fast inflatable with the bow in view, sun, calm water;
"Fireball EC-WC 2013" (Blaž Režabek, CC BY 3.0), on board a dinghy, seconds 92 to 110, drops on the camera's housing.

**Spray in the air**: four bursts of the first clip, in the box left of the bow. Ours: at least 8 bursts of different boats in sea state 4, 3 m/s into
the waves, every setting of the spray cloud drawn at random as it is by default, every setting of the camera at its default, 720 x 420 at 90 degrees
(2.8 mrad a pixel in the middle; the clip about 2.5), a box beside the bow, the same picture without spray as background. Score: the median of our bursts.

| Measure | What it says | Real: four bursts | Ours is a miss outside |
|---|---|---|---|
| white | brightest tenth of the spray / sky | 0.49, 0.71, 0.73, 0.86 | 0.33 to 1.3 |
| life | seconds it is seen over a tenth of its largest area | 0.64, 0.32, 0.64, 0.44 | 0.21 to 0.96 |
| grain | unevenness finer than 2 pixels / mean light added | 0.18, 0.15, 0.23, 0.10 | 0.066 to 0.34 |
| lumps | the same, 2 to 12 pixels | 0.20, 0.18, 0.23, 0.15 | 0.097 to 0.34 |
| streaks | 0: specks alike in all directions, 1: lines | 0.22, 0.17, 0.13, 0.07 | above 0.33 |

**Drops on the lens**: one patch at the bottom of the second clip that stays for at least 11 s; four of six moments are usable (95, 100, 103, 106 s; in the
other two the crew is behind it). Ours: every single drop of 1 to 3 mm radius that can be measured alone, at default settings.

| Measure | What it says | Real: one patch, four moments | Ours is a miss outside |
|---|---|---|---|
| edge | how soft: 90 % to 10 % of its light / width at half height | 0.53, 0.54, 0.52, 0.48 | 0.32 to 0.81 |
| veil | light it adds over a dark background / mean of the picture | 0.10, 0.24, 0.23, 0.27 | 0.07 to 0.40 |

Limits: lowest and highest real value, stretched by 1.5 both ways (streaks: upwards only), because the boat, the light and the lens are not ours.

**Control.** The same measures on our spray made flat: even puffs, no grain, no lumps, no single drops, no shade. A measure that this passes too says
nothing for our model and is not counted as a match.

**What this can show:** whether our spray is as bright, as short-lived, as grainy and as uneven as one real boat's, and whether a drop on the lens is a
soft veil and not a sharp disc. **What it cannot:** how much spray there is (the clip's boat is faster and its speed unknown), how often drops land, how many,
how they run or dry (one patch, no landing seen), thick white bursts, other light. Video compression removes some of the grain, so the real grain is a lower
limit. Four bursts of one boat on one day and one patch on one lens are a check against gross errors, not a validation.
"10,5 Knoten" (a ferry's window) turned out to show no drops that can be measured.

## Added before measuring: what changed after looking at our first frames (nothing measured yet, the table above untouched)

The first frames from Isaac showed dark, round balls. Changed by eye, with the clip beside them: light leaves the spray by the easiest way (before: what
was shaded was lost); a puff is drawn as 16 uneven clumps with ragged edges; the light of single drops differs (GLINT 0.5). So the table can no longer be
called a blind test for "grain" and "lumps": they were built to look like this clip, though not fitted to its numbers.
Bursts to be measured: seed 11, slams of 1.5 m/s and more, the first 12; nobody has looked at them. Boxes: 250 x 270 pixels, left and right of the bow.
Flat control: `lumps=0, grain=False` and no shade (G = 1). Single drops: at the bottom of our dry pictures, whose lowest third is painted dark as the dinghy is.

## Result (20 Dec 2026, model as committed with the section above; the same numbers again with the final code)

*Measured while spray flew through the hull; see the top.*

23 views of 12 bursts (one side of one burst showed no spray); flat control: 20 views.

| Measure | Real | Ours, median | Flat control | Verdict by the plan |
|---|---|---|---|---|
| white | 0.49-0.86 | 0.91 | 0.82 | inside, but so is the control: says nothing |
| life | 0.32-0.64 s | 0.23 s | 0.23 s | inside, barely; so is the control: says nothing |
| grain | 0.10-0.23 | 0.38 | 0.075 | **miss** (limit 0.34): ours is about twice as grainy |
| lumps | 0.15-0.23 | 0.23 | 0.18 | inside, but so is the control: says nothing |
| streaks | 0.07-0.22 | 0.18 | 0.80 | **match** |
| edge (lens) | 0.48-0.54 | nothing to measure | nothing to measure | **miss** |
| veil (lens) | 0.10-0.27 | 0.00 | 0.00 | **miss** |

So one of seven measures matches in a way the flat control does not, three say nothing, and three miss.

**Why the lens misses.** A drop of 1 to 3 mm at the bottom, over a dark boat, adds no light with us, while the real patch is a light veil there. Our drops
are flat (25 degrees then, 32 now) and turn light by 13 degrees at most, so there they show more of the dark boat; and light from outside the picture (sky,
sun) is not in our model at all. What the patch on the dinghy is (one drop, many small ones, salt) the clip does not tell.

**Looked at afterwards, so not evidence of the same weight.** (1) Our frames sent through the clip's kind of compression (Theora, 0.7 Mbit/s): grain 0.36, still a
miss. (2) How soft the share of light behind water is at its edge: 0.39 (0.25 to 0.74), real patch 0.48-0.54, with a pinhole instead of a real pupil 0.04. The soft
shape is right, the light in it is not. (3) A coated lens, whose drops are round: veil 0.04 (0.02 to 0.24). (4) The angle of a drop at rest is now 0.8 of the
advancing angle, as measured in arXiv 2009.04059, instead of halfway between the two; it does not change any verdict.

Nothing was tuned to these numbers. GLINT (the light of single drops differs by half) is the first suspect for the grain.

## Changed after the check of 21 Dec (failed: camera and lidar did not agree on how much a puff hides)

*Measured while spray flew through the hull; see the top.*

With the defaults one puff hid 0.86 to 1.54 times what it hides from the lidar, depending on its depth (verifier). Now a puff is a flat pattern facing the camera whose
depth is set from a table so that it hides what the even ball hides, at every depth; near the camera it becomes the even ball. Grain is raised so that
the mean light lost stays, and near drops never take more than 0.9 of a pixel's light. Measured (tests/test_interference_camera.py and the verifier's
scripts): one puff within 6 % at depths 0.5 to 144, far and near; the 12 saved bursts 1.07 overall (was 1.28 by one of the verifier's scripts, 1.13 by the other
verifier's, now 1.07 by both). Colour, light and raggedness were left as they had been judged by eye; the pattern's spread (WIDTH 0.17) was picked between
agreement and raggedness. The same bursts with the new code (seed 11, first 12): white 0.95, life 0.23, grain 0.42, lumps 0.25, streaks 0.19: the verdicts
of the table above do not change (one match, three that say nothing, grain still a miss). A wall that cuts off all but the front of a thick puff: 11 % less.

## The cloud itself is lumpy (23 Dec 2026; written before the measures were run again)

*Measured while spray flew through the hull; see the top.*

The second check failed too: the ragged pattern reached 1.5 radii out, so the camera saw spray where the lidar sees none. The pattern, its table and the grain that
changed how much light is lost are gone. Now every puff is a handful of smaller even balls (`SprayCloud.balls`, `SprayCfg.lumps`), wholly inside it, and both sensors
trace those. Drops drawn one by one and grain change the light the spray gives, not what it hides. Volume of the lumps half the puff's, spread of ln(size) 0.3 and
of ln(water per m^3) 0.7: chosen before any picture; nine other settings were then drawn for two bursts (04 and 06 of seed 11) and looked at. None was
better at the outline of thick spray, so the first choice stayed. Measured next, with nothing changed for it: the table above on the same 12 bursts
(control: even puffs, no grain, no shade), and the lidar against the real road scans.

**Result (same day).** Agreement of the two sensors: camera / lidar 1.000 on every one of the 12 bursts that is in view, at 47, 60 and 90 degrees; one puff, 2,016 cases (1 to 16
lumps, depth 0.5 to 440, near, far, around the camera, whole or cut by a wall): 21 of 167 million rays differ by more than 0.01 of the light (the 12 worst
at depth 144 and 440, where the rim of a lump is at the edge of float32), totals within 0.01 %.

The clip measures again, misses first (12 bursts redrawn from their saved depth and puffs, 20 views; limits as in the plan):

| Measure | Real | Before (20-21 Dec) | Now, 8 lumps | 16 lumps | Flat control | Verdict |
|---|---|---|---|---|---|---|
| life | 0.32-0.64 s | 0.23 s | 0.20 s | 0.20 s | 0.23 s | **miss**, new (limit 0.21): the cloud looks smaller |
| grain | 0.10-0.23 | 0.42 | 0.35 | 0.38 | 0.075 | **miss** (limit 0.34) |
| edge (lens) | 0.48-0.54 | nothing | nothing | nothing | nothing | **miss** |
| veil (lens) | 0.10-0.27 | 0.00 | 0.00 | 0.00 | 0.00 | **miss** |
| white | 0.49-0.86 | 0.95 | 0.97 | 0.96 | 0.82 | inside, but so is the control: says nothing |
| lumps | 0.15-0.23 | 0.25 | 0.24 | 0.24 | 0.18 | inside, but so is the control: says nothing |
| streaks | 0.07-0.22 | 0.19 | 0.19 | 0.18 | 0.80 | **match** |

A new Isaac run (25 Dec, same boats and moments, but the cloud now also throws by side): life 0.18 s, grain 0.475, streaks 0.215, white 0.98, lumps 0.24; the same
verdicts, with grain further out; its flat control also misses life (0.20 s).

So 1 of 7 matches, 2 say nothing, 4 miss: one worse than before. **The look is worse too:** a thick burst now has the outline of a heap of smooth balls, where the
ragged pattern looked like torn water, and single drops near the lens no longer darken what is behind them. More lumps (up to 64) do not cure it: an even
ball of depth 5 or more has a sharp edge however small it is. What would: a ragged surface for each lump, as a fixed function of where a ray passes it, read by
both sensors. Tried on two bursts for the look only; not built.

A thick puff cut into lumps hides about half of what the even puff hides (0.97 at depth 0.05, 0.79 at 0.5, 0.58 at 2, 0.52 from 10 on), because the gaps stay open: the
12 bursts hide 0.69 times as much at 90 degrees and 0.44 times at 47. That holds for the lidar and the camera alike.

## Ragged lumps (25 Dec 2026; this paragraph written before the measures were run again)

*Measured while spray flew through the hull; see the top.*

Each lump now thins out towards its edge and is torn there: one chord formula in the cloud (`interference.chord`), read by the camera and both forms of the lidar.
Single drops, near the lens and in the pixels, darken or brighten what is behind them again; on average the picture loses what the lidar loses (`lost`), and `drawn`
says what one picture lost. The surface (FADE 4, SWING 1.2, five sizes of waves) was the first try and stayed after a look at three moments beside the
approved stills, with two other settings. Measured next, with nothing changed for it: the same clip measures and road scans, 8 and 16 lumps.

**Result.** Misses first (the same 12 boats and moments, new Isaac runs, 20 views; the kept setting is 16 lumps):

| Measure | Real | 16 lumps | 8 lumps | Flat control | Verdict for 16 |
|---|---|---|---|---|---|
| life | 0.32-0.64 s | 0.167 s | 0.167 s | 0.20 s | **miss** (limit 0.21), as the control |
| grain | 0.10-0.23 | 0.446 | 0.32 | 0.087 | **miss** (limit 0.34); 8 lumps are inside, but so is the control |
| edge, veil (lens) | 0.48-0.54, 0.10-0.27 | not run again: nothing there changed | | | two **misses** |
| white | 0.49-0.86 | 0.94 | 0.94 | 0.82 | inside, but so is the control: says nothing |
| lumps | 0.15-0.23 | 0.23 | 0.26 | 0.19 | inside, but so is the control: says nothing |
| streaks | 0.07-0.22 | 0.24 | 0.23 | 0.73 | **match** |

Still 1 of 7. The look is close to the approved one again: torn edges, dark drops before bright things. The clouds are smaller, because a lump may not leave
its puff, and some thick ones still show round lobes. The 12 bursts hide 0.63 of what even puffs hide at 90 degrees, 0.36 at 47. Camera against lidar: 1.000 on every burst
in view; one puff, 2,016 cases: 6 of 161 million rays differ by more than 0.01 (worst 0.03).

## A splash effect, judged by eye (26 Dec 2026)

The aim changed: a picture from the boat's camera that looks like spray, not a model proven against measures. New source (splash.py, thrown while the bow goes down), new
drawing (thousands of specks a few pixels wide, in fixed places, streaks along their way, fine spray between them), white water where spray lands, smaller and sharper
drops on the lens. All of it was set by eye beside the two clips above, in rounds on one recording (spray_record.py, 8 boats, 30 s, sea state 4, 3 m/s into the waves).

**A side by side with the inflatable's clip.** Its scene was drawn again: an inflatable in chop, through the clip's lens; the boat's height, the three moments and speeds its bow
meets the water and the way the water leans were placed by hand, not predicted. On that evidence, always at the default settings:

- What does not fit, by eye, in the three moments: at the first splash the lower right is almost empty, where the clip has a low speckled splash; the second is whiter and lower than the
  real one, without its pointed top; at the third, loose tufts fly off to starboard, detached from the plume, and the real plume stands higher.
- The boat is solid for spray. Without that rule 35-41 % of the puffs' positions lie inside the hull (64 boats, sea state 4, half of them in wind from any side). With it none of 3.2 million, and under
  0.03 % of the volume of what the sensors see. 2.4 % of the water comes down on the deck at 30 steps a second, 3 % at 10. A straight line between two steps still cuts the curved side by over
  0.15 m in 32 of 861,000 ways at 10 steps a second, in none at 30; the way itself bends round the hull.
- The water gathers into rounded plumes some way aft of the stem; the lower side throws more.
  Since 2 Jan 2027 they stand where splash.py throws the water (`SprayCfg.plume=None`): 0.05-0.11 boat lengths nearer the stem on our boat. The pictures and numbers in this file were made with the
  old place, `plume=(0.22, 0.38)`; beside this clip the two look nearly alike.
- Spray is as bright as the sky and half way to white from the colour of its brightest part. Over the dinghy's clip: ours 196 / 198 / 207 where thick, the clip's own brightest tenth
  213 / 213 / 211. Not checked there: place, size, shape.

**How large it is on our own boat, and what does not fit.** A slam's size is the largest share of the light that spray takes from one picture of the boat's camera, 90 degrees
wide; `lost` averaged over the picture. One recording: 8 boats, 30 s, sea state 4, 3 m/s into the waves, 61 slams, full setting. Wanted, by eye: 5 to 12 % for an ordinary slam (closing
speed under 3.5 m/s) in 17 m/s of wind. **23 of the 50 ordinary slams are inside, 23 hide less, 4 hide more** (14 to 17 %). That is one draw of the spray's random numbers; two others put 24 and 18 of the 50 inside. Four of the 50 hide under half a per cent. So the
middle slam fits, half of the slams do not.

| closing speed [m/s] | slams | under 5 % | 5-12 % | over 12 % | hidden at the most, 10 / 50 / 90 % of the slams | of the sky |
|---|---|---|---|---|---|---|
| under 1.5 | 21 | 11 | 10 | 0 | 1 / 5 / 9 | 0 / 1 / 4 |
| 1.5-2.5 | 19 | 10 | 7 | 2 | 0 / 5 / 12 | 0 / 2 / 6 |
| 2.5-3.5 | 10 | 2 | 6 | 2 | 5 / 9 / 15 | 0 / 3 / 8 |
| over 3.5 | 11 | 0 | 5 | 6 | 9 / 16 / 28 | 4 / 9 / 11 |

The same slams in 8 m/s of wind: 34 of the 50 under 5 %, 13 inside, 3 over (middle slams 3 / 3 / 7 / 12 % for the four rows). In the wind the recording was made for, 14 to 24 m/s
from boat to boat: 22 under, 22 inside, 6 over (5 / 6 / 9 / 18 %). Before a strong wind took new spray along little by little (`shelter`) and a plunge
threw more (`plunge`), the middle slams hid 2 / 2 / 5 / 11 % in that wind. The clip above has 6 m/s of wind and shallow slams, so neither rule acts in it: its three
stills are the same to the eye as before the change (at most 0.06 % of the picture differs by more than 20 of 255 levels), **and it cannot say whether the two rules look right.** On our boat,
three slams before and after look alike in kind, with more spray that is seen a little longer; 0.6 s after the slam it is gone all the same. One sea, one speed, one heading, one recording.

**The setting for training, `SprayCfg.light()`** (320 puffs of 10 soft pieces, no foam) against the full one: same slams, 128 x 96 pixels, each picture averaged over 16 throws of the dice.
Pictures in which the full setting hides over 2 %; "off" means by more than 20 %.

| camera | pictures | off | light / full, all pictures together | 10 / 50 / 90 % of the pictures |
|---|---|---|---|---|
| 47 degrees wide | 29 | **10** | 1.11 | 0.79 / 1.03 / 1.33 |
| 90 degrees wide | 76 | 6 | 0.97 | 0.88 / 0.96 / 1.05 |

It looks softer close up. Camera against lidar, by the light lost over a picture: full 28 of 29 (47 degrees) and 77 of 80 (90 degrees) within 20 %, light 35 of 36 and 76 of 82; over all
pictures the camera loses 1.03 and 0.91 times what the lidar loses, light 1.00 and 0.89. **This holds for the splash source only: with the older one, `source="wedge"`, the camera loses 1.23 to 1.40 times what the lidar loses.**

**Cost** at 2,048 boats on one RTX 4090, alone on the card, 17 % of the boats in spray, under 1 % of the lenses wet, 128 x 96 pixels: mean and worst step in ms. The wider the lens, the more spray is in the picture.

| setting | camera's lens | cloud | camera | water on the lens | lidar, 1 x 40 beams |
|---|---|---|---|---|---|
| light | 47 degrees wide | 20 (23) | 17 (24) | 2 (3) | 2 (2) |
| light | 90 degrees wide | 24 (61) | 28 (65) | 2 (9) | 2 (4) |
| full | 47 degrees wide | 28 (69) | 144 (189) | 2 (6) | 7 (9) |

**Cloud and camera together take 37 ms with the light setting at 47 degrees and 52 at 90**; at 90 the camera alone is at the 30 ms that were aimed for, and its worst step twice that. A second,
independent measurement of the light camera gave 19 and 30 ms. The full setting is for pictures, not for training; at 90 degrees it was not timed.

**Not checked:** the clip measures of the plan and the road scans on this source; the table of the lidar's false and missed returns; other seas, speeds and headings; whether a detector or a mapper fails the same
way on it as on real pictures; cost beside a running Isaac environment. A scenario creates both and joins them for the boat's camera (usv_lab/perception/boat_view.py).

## Rain and wind on the camera's glass (28 Dec 2026)

Rain wets the glass by the rule spray already followed: water lands as fast as it flies **into** the glass, seen from the camera, and not at all on a glass turned away from it. Heading, roll,
pitch, the camera's tilt, the boat's speed and the wind all follow from that; there is no table of cases. `LensWater.step(..., rain=10)` in mm/h, with `CameraCfg.weather("tracked")` for videos or
`CameraCfg.weather("noise")` for training. Without rain and with the default settings nothing changed, bit for bit. The effect is judged by eye; it was not compared with a real wet lens.

**What does not fit, first.**

- **Bow spray leaves to the sides and passes beside this camera; only rain wets it for now.** "Splash only" is 0 in every row below. In 19 runs of 48 boats, 60 s each
  (sea states 4 to 6, 3 to 6 m/s, wind 0 to 20 m/s, from ahead and 45 degrees; more mist, higher spray) no boat was wetted; with waves from ahead and the wind from 60 degrees none, from 90 degrees 1 of 48, by a little mist. The plumes leave about 2 m
  to the side and the wind carries them aft beside the boat; the closest puff of a run passed 0.43 to 0.87 m from the glass. Thrown higher (`lift` and `reach` 1) they rise above the camera, 2.4 m instead of 1.0 m, and still pass beside it.
- **`noise` against `tracked`, the share of the picture they cover (48 glasses, aimed at 20 %).** What misses: **strong wind 30 to 60 degrees off the bow (13 to 18 m/s) with heavy rain for more than about 20 s: `noise` covers 20 to 29 % more**, because the steady stream of running drops
  wipes `tracked` cleaner there. In a grid of winds (5, 10, 15, 18 m/s from 0, 30, 60, 90 degrees, 2 and 10 mm/h, both lenses, 5 to 40 s) half of the winds were used to set three constants and half kept out:
  where they were set 118 of 119 readings are inside, **on the winds kept out 120 of 121** (readings under 2 % cover left out). A second sweep (10 to 18 m/s from 0, 45, 70 and 90 degrees): 6 of 180 miss, five of them in that corner, one the other way (0.79).
  In the drive of the film, a full circle in 13 and 24 m/s of wind with rain of 2, 10 and 30 mm/h, the ratio stays between 0.88 and 1.09, but for one reading of 0.79 at the end of the strongest case. Thirteen more weathers with wind from ahead (rain, splash, drying): 155 of 156 readings inside,
  30 of them 0 against 0; the miss is 1 s after a very thick splash.
  An independent check found more, all accepted as they are: (a) **a glass that is already full when the wind turns to blow along it dries too slowly with `noise`**: after 30 s of 10 mm/h up to 1.43 times the cover of `tracked` (47 degree lens), and 1.5 to 1.65
  for most of one drive that began 10 s earlier; so a boat that turns its camera out of the rain sees it clear later in training than in a video. (b) 16 to 24 m/s from 55 to 75 degrees with 20 to 40 mm/h, 90 degree lens: 0.56 to 0.70, and after a thick splash of 1 mm drops 24 m/s from 55 to 100 degrees: 1.34 to 1.40. (c) Over 2,579 readings in
  weathers not used before (3 to 24 m/s, 1 to 40 mm/h, splash) 94.0 % are inside 20 %; up to 10 mm/h 96.0 %. The first version of `noise` ignored the wind along the glass and covered 1.5 times too much in that drive.
- **Cost, aimed at 5 ms, is 24**: 2,048 boats at 128 x 96, rain on every lens, 47 degrees wide, RTX 4090 alone on the card, `noise`: 3.9 ms for the water (1.8 without rain) and 20 ms to draw it (27.6 ms with the
  spray in the air, 7.5 with dry glass). At 90 degrees 3.6 and 36 ms, because its drops need twice as fine a grid; `tracked` 4.8 and 140 ms. All 25 million pixels have to be opened to light, mixed and closed again; about 7 ms of the 20 are pattern and big drops, the rest is that.
  What was cut for `noise`: boats without spray in view skip the drawing of spray; nodes every second pixel; a big drop is looked through once, at a blurred picture; squares and half floats in place of the power 2.2.
  Against the uncut drawing the share stays (0.361 against 0.360, no boat over 0.0031 apart) and a pixel moves by 2.0 of 255 levels where the water itself moves it by 11.2; by eye the drops are slightly softer.

**Share of the picture under water after 30 s on a dry glass**, in %, ASV camera, 90 degrees wide, wind 12 m/s at 10 m (10 at the camera), 32 boats, one seed; drops `tracked` / `noise`. The standard
error over the boats is 0.7 or less. tools/perception/lens_wetness.py table

| boat | wind from | splash only | rain 2 mm/h | rain 10 mm/h | slams a minute |
|---|---|---|---|---|---|
| still, flat water | ahead | 0.0 / 0.0 | 19.1 / 17.7 | 36.5 / 33.3 | 0 |
| still, flat water | 45 | 0.0 / 0.0 | 13.6 / 12.5 | 29.9 / 27.8 | 0 |
| still, flat water | 90, abeam | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0 |
| still, flat water | 135 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0 |
| still, flat water | astern | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0 |
| 3 m/s, flat water | ahead | 0.0 / 0.0 | 24.3 / 22.2 | 37.1 / 36.0 | 0 |
| 3 m/s, flat water | 45 | 0.0 / 0.0 | 18.9 / 17.6 | 35.5 / 32.6 | 0 |
| 3 m/s, flat water | 90, abeam | 0.0 / 0.0 | 5.4 / 4.8 | 13.5 / 12.3 | 0 |
| 3 m/s, flat water | 135 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0 |
| 3 m/s, flat water | astern | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0 |
| 3 m/s, sea state 3 | ahead | 0.0 / 0.0 | 23.8 / 22.1 | 36.5 / 36.0 | 0.3 |
| 3 m/s, sea state 3 | 45 | 0.0 / 0.0 | 18.6 / 17.1 | 34.1 / 32.4 | 0.1 |
| 3 m/s, sea state 3 | 90, abeam | 0.0 / 0.0 | 5.1 / 4.5 | 12.9 / 11.6 | 0.0 |
| 3 m/s, sea state 3 | 135 | 0.0 / 0.0 | 0.1 / 0.1 | 0.2 / 0.2 | 0.0 |
| 3 m/s, sea state 3 | astern | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 |
| 3 m/s, sea state 4 | ahead | 0.0 / 0.0 | 23.9 / 22.0 | 37.2 / 36.0 | 2.5 |
| 3 m/s, sea state 4 | 45 | 0.0 / 0.0 | 18.3 / 17.2 | 33.8 / 32.3 | 0.8 |
| 3 m/s, sea state 4 | 90, abeam | 0.0 / 0.0 | 5.5 / 4.8 | 13.5 / 12.0 | 0.1 |
| 3 m/s, sea state 4 | 135 | 0.0 / 0.0 | 0.0 / 0.0 | 0.1 / 0.1 | 0.0 |
| 3 m/s, sea state 4 | astern | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.1 |

With splash and rain together the numbers are those of rain alone, because no splash arrives. In numbers against a flat roof in 10 mm/h, boat at 3 m/s: 2.26 times the rain from ahead, 1.71 at
45 degrees, 0.39 abeam (the boat's own speed alone), 0 from further aft. Without wind the 10 degrees of down-tilt keep the glass of a still boat dry.
Pitching and rolling in sea states 3 and 4 change the share by 2 points at most.

**How it works.** Drop sizes and fall speeds by the usual formulas, scaled to the rate; 97 drops a second hit the video camera's glass in 10 mm/h from ahead. Drops under 1.5 mm are kept as an amount
of water per place and drawn as a pattern: a glass that fills with random drops which merge, worked out once. Full is 0.08 mm of water or 37 % covered; then drops start to run. The glass is not full before about 12 s of
heavy rain from ahead: after 10 s one drop had run, after 40 s 33. A drop that runs takes the small ones on its way along and leaves a trail of 15 % of them.
`tracked` follows the larger drops one by one. `noise` follows none, but loses water by the same rule, weight and wind together against the hold of the glass, largest drops first: fixed random numbers per boat, a few big drops that sit for seconds and then slide, and size, softness and cover that differ from boat to boat by up to 30 %.
Both count the same water. Between 12, 32 and 128 kept drops the covered share differs by less than 20 % (measured: 3 %).

**A hit renews the glass where it lands** (31 Dec). Before, the drops one saw hung on the amount of water alone, so after every splash the very same ones were there again. Now each cell of 2.5 mm that gets 0.02 mm
of spray within 0.1 s is under a sheet of water at once, in which edges wobble and smear; the sheet drains, opens from the upper edge down, is gone after 0.4 to 1.5 s and leaves other drops. Large ones are moved only from and to where the sheet hides all of them, so none is seen to jump: nearly all after a strong hit, a sixth to a fifth after a weak one. Cells that were not hit keep theirs: a weak hit takes a part of
the glass, a strong one all of it. A single drop from 1.5 mm up, of rain too, does the same on its own splat for a fifth of a second, so heavy rain renews a glass slowly. Thresholds and times are by eye. In rain of 50 mm/h 2 to 4 % more of the glass is covered than without renewal, from the
sheets of single drops. The water and the covered share after the sheet stay as they were; while it is there the wet share goes to 1 where it lies. `CameraCfg.weather(..., renew=False)` gives the old glass.

**Wind along the glass** pushes the drops, with gravity in the camera's own tilt and roll. The drag is a published fit for wind-driven drops (0.36 on their front); it equals the weight of the largest drop that holds at
12 m/s. Below that the drops still go down, at a slant. The same source finds that drops hold 1.8 times better against wind than against weight; that is left out, so ours start a little early.

**The look.** A drop now also carries 25 % of the picture's mean light, evenly over the drop: over a dark deck it is a light veil, as in the clip of the dinghy. More of it towards the rim, as first tried, drew a pale ring and read as a soap bubble. Outlines are uneven, and two drops that merged make a longer one.
Small drops are blurred by the lens: a single sharp sample of the scene per point had left small crosses over the deck.

**Not modelled:** the wind that a glass facing it sends towards its edges, lee behind the boat's own house, how a sheet of water flows (after a hit it only breaks up; waves over the camera: separate work), salt. `LensWater.cover(share)` sets the covered share from outside.
**Not checked:** a real camera in rain; other seeds of the table; whether a detector fails on it as on real drops. A scenario with rain and a camera uses it.
