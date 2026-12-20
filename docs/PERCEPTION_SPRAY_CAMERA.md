# Spray on the boat's camera: the comparison with real clips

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
