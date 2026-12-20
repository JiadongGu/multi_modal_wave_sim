# How changes get made

The project is split into sectors. Each has one owner, and every change is checked by someone who did not write it.

| Sector | Does |
|---|---|
| physics | waves, hull, buoyancy, drag, thrust, the ROM socket, frames and numerics |
| perception | lidar, cameras as sensors, interference (spray, lens, fog), segmentation and mapping tests |
| visuals | drawn water, foam, sky, light, materials, the viewer and videos; never changes the physics |
| learning | tasks, worlds, traffic, rewards, curricula, PPO settings, scripted pilots |
| experiments | queues, lab runs, evaluation, benchmarks, seeds, W&B, reports |
| verifier | owns nothing; tries to prove finished work wrong |
| lead | shared files, orders, merges, pushes |

`tools/team/sectors.json` lists the files. A test fails if a code file has no owner, or two.

## The path of a change

    order -> own branch and folder -> gate (automatic) -> verdict (independent) -> full tests on the merged result -> merge

- **Order**: the goal and a done-when a stranger could measure. It also names the proof needed: `mac` tests, a `lab` smoke
  of every stage touched, `results` recomputed from raw files with two seeds, or a `look` approved by the project owner.
- **Gate** (`team.py gate N`): only the sector's own files changed, its tests pass, the architecture log has a dated line,
  nothing private is added, and the report says what was not checked.
- **Verdict** (`team.py verdict N`): the verifier's own evidence for each promised level.
- **Merge** (`team.py merge N`): refused unless the gate and verdict belong to this exact commit. One later commit voids
  both. The full test suite then runs on the combined code, and a failure undoes the merge.
  If `test_host.json` in the team folder names another machine, `team.py` sends the tracked code there and runs the tests on it.

New behaviour is off by default, so earlier results still hold.
