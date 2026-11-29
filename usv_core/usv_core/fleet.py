"""Several vessels per world.

A world (one environment) can hold more than one vessel: the boat being trained, a ship to come alongside,
traffic. Every vessel in a world shares that world's sea and its treadmill offset, so a tanker and the boat
beside it ride the same waves and keep their spacing when the treadmill moves the world back.

    VesselGroup   vessels of one kind (one hull, one set of force models). Row j is a vessel; world[j] says
                  which world it is in. Forces are computed for all rows at once, against each row's own world sea.
    Fleet         the groups of a scene plus the per-world treadmill offset, shared by every group.

Positions follow the existing convention: a vessel's position in the scene is its plot position (relative to
its world's origin); the physics uses its voyage position, plot position + its world's offset. The force
models themselves are unchanged: they get a sea view (waves.SeaView) in which row j is world[j]'s sea.

One vessel per world in a single group is exactly the single-boat setup used so far.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import torch

from .conventions import BodyState, Wrench
from .model import HullModel, ModelContext
from .waves import WaveField


@dataclass
class VesselGroup:
    """Vessels of one kind. `world` [R] is the world index of each row (vessel)."""

    name: str
    world: torch.Tensor
    model: HullModel
    _views: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.world = torch.as_tensor(self.world, dtype=torch.long)
        if self.world.dim() != 1:
            raise ValueError("world must be a 1-D tensor of world indices, one per vessel")

    @classmethod
    def per_world(cls, name: str, num_worlds: int, count: int, model: HullModel, device="cpu") -> "VesselGroup":
        """`count` vessels in every world, rows ordered world by world: (world 0: rows 0..count-1), (world 1: ...)."""
        world = torch.arange(num_worlds, device=device).repeat_interleave(count)
        return cls(name, world, model)

    @property
    def num_vessels(self) -> int:
        return self.world.numel()

    def sea(self, world_sea: WaveField) -> WaveField:
        """The world sea as these vessels see it (row j -> world[j]). Built once per world sea; keeps itself current."""
        key = id(world_sea)
        view = self._views.get(key)
        if view is None or view.parent is not world_sea:
            view = self._views[key] = world_sea.select(self.world)
        return view

    def rows_in(self, world_ids) -> torch.Tensor:
        """Rows (vessels) of this group that are in the given worlds."""
        world_ids = torch.as_tensor(world_ids, dtype=torch.long, device=self.world.device)
        return torch.isin(self.world, world_ids).nonzero(as_tuple=False).squeeze(-1)

    def voyage_state(self, plot: BodyState, world_offset: torch.Tensor) -> BodyState:
        """Plot-frame state [R] -> the state the physics sees: position + this vessel's world offset."""
        return replace(plot, pos=plot.pos + world_offset[self.world])

    def wrench(self, state: BodyState, ctx: ModelContext, world_sea: WaveField | None) -> Wrench:
        """Forces on every vessel of the group. `state` is the voyage state [R]; `ctx.actions` (if any) are per row.
        The context's sea is replaced by this group's view of the world sea, and it gets its own extras
        (models cache per-step results there)."""
        sea = None if world_sea is None else self.sea(world_sea)
        return self.model(state, replace(ctx, sea=sea, extras={}))

    def reset(self, world_ids=None) -> None:
        """Reset the models' memory (e.g. a ROM's history) for the vessels in the given worlds (None: all)."""
        self.model.reset(None if world_ids is None else self.rows_in(world_ids))


class Fleet:
    """The vessel groups of a scene and the treadmill offset of each world, shared by all of them."""

    def __init__(self, num_worlds: int, groups: list[VesselGroup], device="cpu", dtype=torch.float32) -> None:
        self.num_worlds = num_worlds
        self.groups = {g.name: g for g in groups}
        if len(self.groups) != len(groups):
            raise ValueError("vessel group names must be unique")
        for g in groups:
            if g.num_vessels and (int(g.world.min()) < 0 or int(g.world.max()) >= num_worlds):
                raise IndexError(f"group {g.name!r} refers to worlds outside 0..{num_worlds - 1}")
        self.world_offset = torch.zeros(num_worlds, 3, device=device, dtype=dtype)   # treadmill: distance moved back

    def __getitem__(self, name: str) -> VesselGroup:
        return self.groups[name]

    def treadmill_shift(self, anchor_plot_pos: torch.Tensor, radius: float) -> torch.Tensor:
        """[W, 3] how far to move each world back so its anchor vessel (usually the ego boat, [W, 3] plot
        position) is at the plot centre again. Zero for worlds whose anchor is within `radius`; horizontal only."""
        shift = torch.zeros_like(anchor_plot_pos)
        far = anchor_plot_pos[:, :2].norm(dim=-1) > radius
        shift[far, :2] = anchor_plot_pos[far, :2]
        return shift

    def apply_shift(self, shift: torch.Tensor) -> None:
        """Record a treadmill move: the scene moves every vessel of world w by -shift[w] (the caller does that,
        in the engine); here the world's offset grows by shift[w], so every voyage position is unchanged."""
        self.world_offset = self.world_offset + shift

    def reset_worlds(self, world_ids) -> None:
        """Worlds starting a new episode: offset back to zero, every group's model memory cleared there."""
        world_ids = torch.as_tensor(world_ids, dtype=torch.long, device=self.world_offset.device)
        keep = torch.ones(self.num_worlds, 1, device=self.world_offset.device, dtype=self.world_offset.dtype)
        keep[world_ids] = 0.0
        self.world_offset = self.world_offset * keep
        for g in self.groups.values():
            g.reset(world_ids)
