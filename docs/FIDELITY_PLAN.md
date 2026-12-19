# Fidelity plan: a sea that fools perception the way the real one does

Draft 19 Dec 2026, for Jiadong, Tim and Alan. Nothing here is built yet unless it says so.

## The idea

Do not aim for "looks real"; aim for **perception fails here the way it fails out there**. That is measurable, it says
which effects matter, and it is the part nobody in the papers below has done for surface boats. The centrepiece is
interference the boat makes itself: the bow slams, spray goes up, and the *same* spray blocks the lidar and wets the lens.

## What the papers give us

| Work | What it has | What it leaves open |
|---|---|---|
| OceanSim (arXiv 2503.01074) | physics formula on top of the Isaac render + depth, on the GPU; checked against a real colour board in the MHL tank | underwater only: no surface, waves or sun |
| Tim's link (2609.20680, "OceanSim 2.0") | adds realism one factor at a time and measures each on real images | same; its best synthetic result is still well below training on real images |
| ASTRA (2611.21789) | BlueBoat on Isaac Sim, measured surge/yaw drag, ROS 2, ConvBKI in sim and on a real pond recording | no sensor interference, little on water looks; Isaac Lab is its stated future work |
| ConvBKI (2209.10663, 2310.16020) | builds a labelled 3D map from lidar points + labels + poses | a *mapper*: it cannot generate splashes. It is the test of whether our splashes cause the right failures |
| IEEE 11246878 | could not be opened (login); probably OceanSim | |

## Two faults found already (tools/analysis/water_optics.py)

- **Mirror water.** Our glossy material has roughness 0.06. From wind and ripples it should be ~0.1-0.4 at SS2 and
  ~0.3-0.5 at SS3-5.
- **Foam ignores the weather.** We draw 0.22 % foam at every sea state; the whitecap fit gives ~0.04-0.7 % at SS2 and
  ~0.8-14 % at SS4.
- **Lidar sees water too well (real rate not looked up yet).** In our code every beam that meets water reports a hit
  (bar 1 % dropout). A real beam at a shallow angle should mostly glance off and return nothing. If so, our "43 % of
  beams on water at SS4" is too harsh, and every policy trained on it.

## Stages

1. **Honest water and light.** Lidar returns off water by angle and foam; roughness and whitecaps from wind; reflection
   at shallow angles with body colour looking down (neither mirror nor glass); sun and sky by date, hour, place, cloud;
   camera exposure. *Done when* the fits above are met, the sun is where an almanac puts it, and the old policies are
   re-tested with the new lidar rule.
2. **Interference engine.** Bow-slam detector -> spray cloud (~100 puffs per boat, GPU, ballistic + wind) -> lidar
   (blocked, weakened or false returns) and camera (spray in view; drops on the lens that run and dry). Fog, rain and haze
   from depth. Every affected pixel and beam is labelled. *Done when* spray grows with sea state and speed, stops in
   calm water, both sensors react to the same event, and the cost at 2,048 boats is measured.
3. **Does perception fail the same way?** (a) fits: stage 1; (b) train a segmenter on our images, add one effect at a
   time, test on real LaRS images; (c) ConvBKI on our data and on the real BlueBoat recording, compare confusions, false
   obstacles and map uncertainty. SAM2 / open vocabulary after (b) has a baseline.
4. **Benchmark it.** Goal rate over interference x sea state, lidar vs camera policy. Render cost first.
5. **Hull.** Raised bow, then a BlueBoat mesh: the one boat here with real recordings and measured drag. Spray depends on
   how the bow moves, so a wrong bow gives wrong spray.

## Not doing

Full fluid simulation (too slow, not tied to our sea); see-through water; nicer videos ahead of stage 1.

## Needed from Tim and Alan

1. The pond recording, and the ConvBKI weights and settings ASTRA used.
2. The exact camera and lidar on the real boat.
3. Should these effects be shared with ASTRA? Written as functions on image, depth and beams, they fit both.
4. Any footage with glare or spray; and whether a hose in front of the lidar and camera at the MHL tank is possible
   (the cheapest real check of stage 2).

## Open risks

The two fits are from memory. Road-spray lidar models (2212.08558) are for tyres, not bows. Isaac's renderer is closed, so
effects sit on top of its image. Cameras were limited to 2,048 boats at 128 x 96 in November.
