# What "realistic" means here, and what backs it

Six kinds of realism, in the order we care about them. Each has a question, its sources, real data to test against, and
where we stand. Goal: perception fails here as it fails at sea (docs/FIDELITY_PLAN.md).

How much was read: **R** read, **P** partly read (web text cut short or summarised), **S** only seen in search results:
read it before relying on it.

## 1. Spray: how much water goes where, and when? (physics, then perception)
| Source | Gives us | Read |
|---|---|---|
| Review of marine icing, 10.1080/20464177.2016.1216734 | bow spray measured on ships: drops under 10 um to ~3 mm, water content falling with height | S |
| Droplet size and velocity of wave-impact spray, S0165232X16302440 | size and speed vary together; one drop size is not enough | S |
| Droplet trajectories of wave-impact spray, S0165232X16300490 | paths of drops over a deck | S |
| Ochi's slamming criterion (via TU Delft and Curtin theses) | a slam needs the bow out of the water and a minimum re-entry speed, scaled with length; some authors dispute a sharp threshold | S |

**Real data:** openly licensed clips from Wikimedia Commons (kept outside the repo with a list of sources). Of the first ten, one is
filmed on board with water on the glass; the rest show wakes and storm water from outside. Onboard slam footage of a 5-8 m boat
is still missing. Water amounts: none for a boat our size.
**Now:** `usv_core/interference.py` throws a cloud of puffs from each bow slam (Wagner's wedge jet, drops with drag and wind, a water ledger); no
sensor sees it yet. Into the waves at 3 m/s: 46 / 444 / 595 / 574 kg a minute at SS2-5. At a fast boat's speed the wings match footage (2.7 boat widths
out, 1 up); at 3 m/s they are rounder. Water per slam and the share of mist (0.1-3 %) are wide ranges: nobody has measured a 6 m boat. The slams
themselves come from a hull without added mass or slam force, which heaves too much in waves near its own length; that is being fixed.
**Gap:** litres per slam for a 6 m boat. Draw it at random from a wide range until it is measured.

## 2. Sensors in wet air: what do lidar and camera receive? (perception)
| Source | Gives us | Read |
|---|---|---|
| SemanticSpray, arXiv 2305.16129, and SemanticSpray++, 2406.09945 | 16,565 real lidar scans with spray points labelled; dense clusters, fewer returns overall; cars, not boats | P |
| Road spray in lidar sensor models, 2212.08558 | spray as clusters inside a plume; open data (RoadSpray) | abstract |
| Spray augmentation for lidar, PMC8271385 | a particle model that matched real scans at 0.50-0.74 correlation | P |
| Fog on real lidar scans, 2108.05249 | open code for light lost and thrown back by fog; the same optics as fine spray | S |
| Snowfall on lidar, 2203.15118 | single particles met by each beam; closer to large drops | S |
| USVInland, 2103.05383, and Pohang Canal, 2303.05555 | lidar on real boats gets almost nothing back from the water surface | P |
| Raindrops on lenses: von Bernuth 2018; Hao 2019; Raindrop Clarity, 2407.16957 | how drops bend and blur an image; real pairs with and without drops | S |

**Real data:** SemanticSpray for beams; boat videos for lenses.
**Now:** lidar counts nearly every beam that meets water as a hit, against the boat data above. No spray, fog or lens water.
**Gap:** bow spray seen by a lidar on a boat. Nothing public was found.

## 3. Water surface: does it look and reflect like water? (visuals)
| Source | Gives us | Read |
|---|---|---|
| Ocean lighting from geometry to BRDF, Bruneton 2010 | the method: big waves as shape, ripples as normals, the rest as roughness | S |
| Cox and Munk 1954, quoted in 2210.05456 | ripples' slope from wind speed (1-14 m/s) | R (quote) |
| Whitecap cover, quoted in Albert et al. 2016 (ACP 16, 13725) | foam from wind speed, data mostly under 12 m/s | R (quote) |
| Impact of surface reflections (MRAD), 2410.08713 | the same 152 photos with and without reflections; most detectors improve without them, by up to 9.6 points | R |
| LaRS, 2308.09618 | ~4,000 labelled photos tagged for reflections, glitter, roughness, dusk, rain, dirty lenses | P |

**Now:** wind rule for roughness and foam written, not connected. Our mesh draws 13-31 % of the real surface slope.
**Gap:** real photos with wind and wave height recorded.

## 4. Light, sky and weather: is it the right hour and day? (visuals)
| Source | Gives us | Read |
|---|---|---|
| Hosek and Wilkie 2012, and their 2021 successor | sky colour from sun height and haze; better than older models at sunset | S |
| Comparison of clear-sky models, 1612.04336 | eight models checked against a measured sky | S |
| SeePerSea, 2404.18411 | lidar, camera, GPS and motion from real boats on lakes and sea, some with sun glare and sunset | P |
| SimuShips, 2211.05237 | simulated ships at several hours: how others did it | S |

**Now:** a painted sky with a sun placed by hand.
**Gap:** nobody found who renders glare by sun angle and then measures what it costs a detector on real footage.

## 5. Sea and boat motion: does it move right? (physics)
| Source | Gives us | Read |
|---|---|---|
| ECKV and JONSWAP spectra (docs/METHODS.md) | our waves | in use |
| ASTRA, 2611.21789 | measured surge and yaw drag of a real BlueBoat | P |

**Now:** displacement hull, bow too low, no gusts, currents or shallow water.
**Gap:** recorded motion of a boat in measured waves.

## 6. The verdict: does perception fail the same way? (perception, experiments)
| Source | Gives us | Read |
|---|---|---|
| ConvBKI, 2209.10663 and 2310.16020 | labelled 3D maps with uncertainty; compare the mistakes on real and simulated data | P |
| OceanSim, 2503.01074 | physics on top of the render, checked against a colour board | R |
| Scaling marine perception with synthetic data, 2609.20680 | add one realism factor at a time, test on real images | P |

**Tests we can run:** reflections on and off against MRAD; spray scans against SemanticSpray; a segmenter trained here, tested on
LaRS by tag; ConvBKI on both.

## Rules
- An effect belongs here only if it changes what a sensor receives or how the boat moves.
- Every effect names its source, its real test and its range of validity. Unknown numbers are drawn at random, never guessed once.
- Read a source marked S or P before an order depends on it.
