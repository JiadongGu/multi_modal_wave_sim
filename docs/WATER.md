# Drawn water: three looks

The waves are the same in all three: the sea the physics uses. Only the picture differs, and none of them changes how a boat moves.

| Look | Where | For what |
|---|---|---|
| none | default; the picture shows a flat blue floor 3 m under the boat | training without a camera |
| fast | `usv_lab/tasks/water_fast.py`: sea and sky painted into the camera's picture, no mesh | training with a camera |
| film | an offline renderer, not in this repo | videos and final tests |

Beside them stands the older drawn water (`water_visual.py`): one mesh for each boat, drawn by Isaac. It serves the viewer and quick videos.

COSTS

