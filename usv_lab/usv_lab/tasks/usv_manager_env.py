"""The boat environment, built from Isaac Lab's manager pieces ("terms"). Every task uses this class.

Each step (same order as the retired direct env, checked identical 2026-11-30):
    action term   process_actions  once per policy step: lidar scan, treadmill, water drawing
                  apply_actions    every physics substep: actuators, then usv_core's forces
    observation terms               body velocities, gravity direction, actuator state (same 11 numbers)
    termination terms               capsized, non-finite, time out
    reward term                     zero (no task yet)
    water                           created by the env just before the simulation first starts (_init_sim)
    event term    reset            new sea, boat back to its plot centre on the wave surface
The pieces are in usv_lab/mdp/ (imported by settings files before Isaac starts, so they must not import any env
class: that loads USD too early). The sea, force model, treadmill offset and lidar live on the env, so every term
(and the scripts) reads them by name (`boat_state()`, `sea`, `geo`, `sim_time`, ...).

Treadmill (keeping boats on their plot)
---------------------------------------
Each boat has a plot of `env_spacing` metres around its env origin. When a boat
gets more than `recenter_radius` from the plot centre, it is moved back to the
centre with its velocity, heading and tilt unchanged, and the distance it was
moved is added to its `sea_offset`. Every position the physics sees is
plot position + sea_offset, so the boat keeps meeting the waves it would have
met had it kept going: forces depend only on the sea there and on relative
positions, so the move is invisible to the physics. The boat feels open sea;
in the scene it never leaves its plot.
"""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv

from usv_core import (Actuators, AddedMass, Autopilot, BodyState, ColumnBuoyancy, Composite, FlatWater, Fleet,
                      HullGeometry, HydroDamping, SeaLidar, SineWaveField, TorchModel, Traffic, TwinThruster, VesselBoxes,
                      VesselGroup, WorldObjects, cruise_command, encounter, footprint_outline, quat_from_euler,
                      without_heave_pitch, yaw_of)
from usv_core.interference import SprayCfg, SprayCloud
from usv_core.weather import Weather
from usv_core.windage import Windage

from usv_lab.mdp import create_water
from usv_lab.perception.boat_view import BoatView, keep, prepare_scene, put_back, wanted

from .timing import StepTimer
from .water_look import foam_cover


class UsvManagerEnv(ManagerBasedRLEnv):
    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        self.timer = StepTimer()
        self.reset_count = 0
        self.water = None                                    # created just before the simulation first starts
        self.feed = None
        if wanted(cfg):                                      # the boat's camera sees the scenario: one sun for picture and scene
            prepare_scene(cfg)
        elif cfg.scenario is not None and getattr(cfg.scene, "top_cam", None) is not None:
            print("[scenario] Isaac draws the water here (draw_water_envs), so the boat's camera shows neither the scenario's sky nor its rain", flush=True)
        super().__init__(cfg, render_mode, **kwargs)
        self.sim.step = self.timer.wrap(self.sim.step, "physics")
        self.sim.render = self.timer.wrap(self.sim.render, "render")
        self.scene.write_data_to_sim = self.timer.wrap(self.scene.write_data_to_sim, "write_sim")
        self.scene.update = self.timer.wrap(self.scene.update, "scene_update")
        if cfg.live_feed:
            from .live_feed import LiveFeed

            self.feed = LiveFeed(self)

    def _init_sim(self):
        """Isaac Lab builds the scene and starts the simulation in here. The water meshes must exist before that
        first start (Fabric, which the renderer draws from, is filled then), and a "prestartup" event is refused
        with replicated scenes, so the first sim.reset() creates the water and then runs as usual."""
        real_reset = self.sim.reset

        def reset_with_water(*args, **kwargs):
            self.sim.reset = real_reset
            create_water(self)
            self._author_hull_mass()
            return real_reset(*args, **kwargs)

        self.sim.reset = reset_with_water
        super()._init_sim()

    def _author_hull_mass(self) -> None:
        """Write each hull's mass, inertia and centre of mass into the stage before the simulation starts.

        The hulls have no collision shape, so PhysX derives a placeholder inertia from the mass alone (independent
        of size: ~170x too small for the ego, ~56,000x for the tanker). The values set through the tensor API in
        _init_usv / _init_tanker only reach the solver after the first physics step, so that one step ran on the
        placeholder and spun the hulls up (the 'spawn kick', bug_log 2026-11-30). Authored here, PhysX starts
        with the right numbers."""
        from pxr import Gf, UsdPhysics

        from isaaclab.sim.utils.queries import find_matching_prims

        hulls = [("boat", self.cfg.hull)]
        if self.cfg.tanker is not None:
            hulls.append(("tanker", self.cfg.tanker.hull))
        for name, hull in hulls:
            geo = HullGeometry(hull, dtype=torch.float64)
            ixx, iyy, izz = (float(v) for v in geo.inertia())
            prims = find_matching_prims(self.scene[name].cfg.prim_path, stage=self.sim.stage)
            if not prims:
                raise RuntimeError(f"no prims for {name} at {self.scene[name].cfg.prim_path}")
            for prim in prims:
                mass = UsdPhysics.MassAPI.Apply(prim)
                mass.CreateMassAttr().Set(float(geo.mass))
                mass.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(ixx, iyy, izz))
                mass.CreatePrincipalAxesAttr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
                mass.CreateCenterOfMassAttr().Set(Gf.Vec3f(0.0, 0.0, 0.0))

    def load_managers(self):
        """Runs after the simulation has started and before the terms are built: the terms read this state."""
        self._init_usv()
        super().load_managers()

    def _init_usv(self) -> None:
        cfg, dev = self.cfg, self.device
        self.boat = self.scene["boat"]
        self.imu = self.scene.sensors.get("imu")
        self.camera = self.scene.sensors.get("top_cam")
        self.geo = HullGeometry(cfg.hull, device=dev, dtype=torch.float32)
        # Mass and inertia from the hull, not the engine: the body has no collision shape, so PhysX would fall back to
        # a tiny default inertia (~170x too small) and the hull capsizes on flat water.
        inertia = torch.diag(torch.tensor(self.geo.inertia(), device=dev)).reshape(1, 1, 9).repeat(self.num_envs, 1, 1)
        self.boat.set_masses_index(masses=torch.full((self.num_envs, 1), self.geo.mass, device=dev))
        self.boat.set_inertias_index(inertias=inertia)
        self.weather = Weather(cfg.scenario, self.num_envs, device=dev, seed=cfg.sea_seed) if cfg.scenario is not None else None
        if self.weather is not None:
            self.sea = self.weather.sea
        else:
            self.sea = (SineWaveField(cfg.sea, self.num_envs, device=dev, seed=cfg.sea_seed) if cfg.sea is not None
                        else FlatWater(self.num_envs, device=dev))
        added_mass = None if cfg.rom is not None and cfg.rom.mode == "replace" else cfg.added_mass   # that ROM is all of it
        models = {
            "buoyancy": ColumnBuoyancy(self.geo, slanted=added_mass is not None),
            "damping": HydroDamping(self.geo, without_heave_pitch(self.geo, cfg.damping) if added_mass else cfg.damping),
            "thrust": TwinThruster(self.geo, cfg.thruster),
        }
        if cfg.rom is not None:
            rom = TorchModel(cfg.rom.path, self.num_envs, device=dev, mode=cfg.rom.mode)
            if cfg.rom.mode == "replace":
                del models["buoyancy"], models["damping"]
            rom.wrench = self.timer.wrap(rom.wrench, "rom")
            models["rom"] = rom
        self.windage = None
        if self.weather is not None and self.weather.wind is not None:
            self.windage = models["wind"] = Windage(self.geo, self.weather.wind)
        self.model = Composite(models)
        if added_mass is not None:
            self.model = AddedMass(self.geo, self.model, added_mass)
        self.actuators = Actuators(self.num_envs, cfg.actuators, device=dev)
        self.requested = torch.zeros(self.num_envs, 2, device=dev)
        self.lidar = SeaLidar(cfg.lidar, device=dev) if cfg.lidar is not None else None
        if self.lidar is not None:
            self.lidar_ranges = torch.full((self.num_envs, self.lidar.num_rays), float("inf"), device=dev)
            self.lidar_hits = torch.full((self.num_envs, self.lidar.num_rays, 3), float("inf"), device=dev)
            self._next_lidar_time = 0.0
        self.spray = None
        if self.weather is not None and cfg.scenario.spray.detail != "off":
            detail = SprayCfg() if cfg.scenario.spray.detail == "video" else SprayCfg.light()
            self.spray = SprayCloud(cfg.hull, self.num_envs, detail, device=dev, seed=cfg.sea_seed)
        self._spray_time, self._unlooked = None, None
        self.sim_time = 0.0
        self._down = torch.tensor([0.0, 0.0, -1.0], device=dev).expand(self.num_envs, 3)
        h = cfg.hull
        self._ego_outline = footprint_outline(h.length, h.beam, n=12, style="ellipse").to(dev)   # Wigley planform
        self.objects, self.obstacle_bodies = None, []
        if cfg.obstacles is not None:
            from .obstacles_cfg import SLOTS
            self.obstacle_slots = SLOTS
            self.objects = WorldObjects(self.num_envs, len(SLOTS), device=dev)
            self.obstacle_bodies = [self.scene[f"obstacle_{k}"] for k in range(len(SLOTS))]
        if getattr(cfg, "corridor", None) is not None:      # a harbour channel: walls + clutter, no per-slot bodies
            from usv_core import corridor_slots
            self.obstacle_slots = []
            self.objects = WorldObjects(self.num_envs, corridor_slots(cfg.corridor.channel), device=dev)
            if self.lidar is not None and cfg.corridor.lidar_history > 0:
                sectors = self.lidar.num_rays // cfg.lidar.channels
                self.lidar_stack = torch.full((self.num_envs, cfg.corridor.lidar_history, sectors), float("inf"), device=dev)
        self.traffic, self.traffic_bodies = None, []
        if getattr(cfg, "traffic", None) is not None:
            self.traffic = Traffic(self.num_envs, cfg.traffic.slots, device=dev)
            self.traffic_bodies = [self.scene[f"traffic_{k}"] for k in range(cfg.traffic.slots)]
            self._traffic_com_z = float(cfg.traffic.hull.com[2])
            # Drawing only matters to cameras and viewers: headless training without cameras skips the pose writes
            # (~0.8 ms per boat per step at 1,024 worlds); the lidar and collisions read usv_core's table anyway.
            self._draw_traffic = bool(self.sim.is_rendering)
        groups = [VesselGroup.per_world("ego", self.num_envs, 1, self.model, device=dev)]
        self.tanker = None
        if cfg.tanker is not None:
            groups.append(self._init_tanker())
        # one treadmill offset per world, shared by every vessel in it (sea_offset is the same tensor)
        self.fleet = Fleet(self.num_envs, groups, device=dev)
        self.boat_view = BoatView(self) if wanted(cfg) else None         # what the boat's camera shows
        if self.water is not None:
            self.water.bind_fabric()

    def _init_tanker(self) -> VesselGroup:
        """The second vessel: its own hull, forces, actuators and autopilot; shares the world's sea and treadmill."""
        c, dev, n = self.cfg.tanker, self.device, self.num_envs
        self.tanker = self.scene["tanker"]
        self.tanker_geo = HullGeometry(c.hull, device=dev, dtype=torch.float32)
        inertia = torch.diag(torch.tensor(self.tanker_geo.inertia(), device=dev)).reshape(1, 1, 9).repeat(n, 1, 1)
        self.tanker.set_masses_index(masses=torch.full((n, 1), self.tanker_geo.mass, device=dev))
        self.tanker.set_inertias_index(inertias=inertia)
        model = Composite({
            "buoyancy": ColumnBuoyancy(self.tanker_geo, slanted=c.added_mass is not None),
            "damping": HydroDamping(self.tanker_geo, without_heave_pitch(self.tanker_geo, c.damping) if c.added_mass
                                    else c.damping),
            "thrust": TwinThruster(self.tanker_geo, c.thruster),
        })
        if c.added_mass is not None:
            model = AddedMass(self.tanker_geo, model, c.added_mass)
        self.tanker_actuators = Actuators(n, c.actuators, device=dev)
        self.tanker_autopilot = Autopilot(n, c.autopilot, device=dev)
        self.tanker_cruise = float(cruise_command(self.tanker_geo, c.damping, c.thruster, c.speed))
        # hull boxes for the lidar (ego rows 0..n-1, tanker rows n..2n-1) and the tanker as an obstacle for clearance
        h, t = self.cfg.hull, c.hull
        self._box_world = torch.arange(n, device=dev).repeat(2)
        self._box_half_length = torch.tensor([h.length / 2] * n + [t.length / 2] * n, device=dev)
        self._box_half_beam = torch.tensor([h.beam / 2] * n + [t.beam / 2] * n, device=dev)
        self._box_deck = torch.tensor([(h.draft + h.freeboard) / 2] * n + [(t.draft + t.freeboard) / 2] * n, device=dev)
        self._tanker_obstacle = WorldObjects(n, 1, device=dev)
        return VesselGroup.per_world("tanker", n, 1, model, device=dev)

    @property
    def sea_offset(self) -> torch.Tensor:
        """[N, 3] treadmill offset per world: voyage position = plot position + sea_offset, for every vessel."""
        return self.fleet.world_offset

    @sea_offset.setter
    def sea_offset(self, value: torch.Tensor) -> None:
        self.fleet.world_offset = value

    # ------------------------------------------------------------------ physics helpers

    def plot_position(self) -> torch.Tensor:
        """[N, 3] CoM position relative to the boat's own plot centre (what the scene shows)."""
        return self.boat.data.root_com_pos_w.torch - self.scene.env_origins

    def boat_state(self) -> BodyState:
        """The boats as the physics sees them: plot position + treadmill offset (the 'true' voyage position)."""
        d = self.boat.data
        return BodyState(
            pos=self.plot_position() + self.sea_offset,
            quat=d.root_link_quat_w.torch,
            lin_vel=d.root_com_lin_vel_w.torch,
            ang_vel=d.root_com_ang_vel_w.torch,
        )

    def tanker_state(self) -> BodyState:
        """The tanker in the voyage frame (its plot position + the world's treadmill offset)."""
        d = self.tanker.data
        return BodyState(
            pos=d.root_com_pos_w.torch - self.scene.env_origins + self.sea_offset,
            quat=d.root_link_quat_w.torch,
            lin_vel=d.root_com_lin_vel_w.torch,
            ang_vel=d.root_com_ang_vel_w.torch,
        )

    def vessel_boxes(self):
        """(VesselBoxes of every hull, the ego's own slot [N]) for the lidar: ego, tanker, then traffic."""
        ego, n, h = self.boat_state(), self.num_envs, self.cfg.hull
        if self.tanker is not None:
            tanker = self.tanker_state()
            boxes, slot = VesselBoxes.build(n, self._box_world, torch.cat([ego.pos, tanker.pos]),
                                            torch.cat([ego.quat, tanker.quat]), self._box_half_length,
                                            self._box_half_beam, self._box_deck)
        else:
            boxes, slot = VesselBoxes.build(n, torch.arange(n, device=self.device), ego.pos, ego.quat, h.length / 2,
                                            h.beam / 2, (h.draft + h.freeboard) / 2)
        if self.traffic is not None:
            boxes = VesselBoxes.cat(boxes, self.traffic.boxes(self.sea, self.sim_time))
        return boxes, slot[:n]

    def resample_sea(self, env_ids: torch.Tensor) -> None:
        """New seas for env_ids. With a sea-state curriculum (mdp.sea_state_levels sets env.sea_level [N] and
        env.sea_level_cfgs {level: SeaCfg}), each world's new sea is drawn from its own level. With a scenario: new weather,
        the spray of these worlds is gone and the glass of their cameras dry."""
        if self.weather is not None:
            self.weather.resample(env_ids)
            with torch.inference_mode():                             # as when they were last written
                if self._unlooked is not None and self._spray_time == self.sim_time:
                    put_back(self._unlooked)                         # a picture was asked for before this reset: as if nobody had looked
                    self._spray_time = self._unlooked = None
                if self.spray is not None:
                    self.spray.reset(env_ids)
                if self.boat_view is not None:
                    self.boat_view.reset(env_ids)
            return
        level = getattr(self, "sea_level", None)
        if level is None or not hasattr(self.sea, "cfg"):
            self.sea.resample(env_ids)
            return
        base = self.sea.cfg
        try:
            for lv in level[env_ids].unique().tolist():
                self.sea.cfg = self.sea_level_cfgs[int(lv)]
                self.sea.resample(env_ids[level[env_ids] == lv])
        finally:
            self.sea.cfg = base

    def update_spray(self, looking: bool = False) -> None:
        """Spray, and the water on the camera's glass, up to now: at the start of a step, for its scan, or when a picture is asked for before
        that (`looking`). Nothing moves in between, so it is the same spray, and a second call at the same time does nothing. If a reset comes
        in between, `resample_sea` takes the look back: spray, its random numbers and the scans are the same whether anybody looks or not."""
        if self.sim_time == self._spray_time:
            return
        self._unlooked = keep(self.spray, self.boat_view.glass) if looking else None
        self._spray_time = self.sim_time
        if self.spray is not None:
            wind = None if self.weather.wind is None else self.weather.wind.at
            with self.timer("spray"), torch.inference_mode():
                self.spray.step(self.boat_state(), self.sea, self.sim_time, self.step_dt, wind)
        if self.boat_view is not None:
            with self.timer("glass"):
                self.boat_view.step()

    def traffic_gap(self) -> torch.Tensor:
        """[N] smallest gap between the ego's footprint and any traffic hull [m]; below 0 they touch."""
        ego = self.boat_state()
        return self.traffic.objects().clearance(ego.pos, ego.quat, self._ego_outline)[0]

    def place_traffic(self, env_ids: torch.Tensor, ego_yaw: torch.Tensor) -> None:
        """Reset: the first `count` slots (drawn per world) each on an encounter with the ego, which starts at its
        plot centre heading ego_yaw. Kind, meeting time, passing distance and side, and speed drawn per boat."""
        if getattr(self.cfg, "corridor", None) is not None:   # corridor traffic is placed by mdp.place_corridor
            return
        c, tr, dev, n = self.cfg.traffic, self.traffic, self.device, env_ids.numel()
        u = lambda lo_hi: lo_hi[0] + (lo_hi[1] - lo_hi[0]) * torch.rand(n, device=dev)
        start = self.sea_offset[env_ids, :2]                       # the ego's voyage position at reset
        ego_speed = torch.full((n,), c.ego_speed, device=dev)
        level = getattr(self, "traffic_level", None)
        if level is not None and c.levels:                         # traffic curriculum: each world's own level
            from usv_lab.mdp.transit import traffic_plan
            used, cpa_lo, cpa_hi = traffic_plan(c.levels, level[env_ids])
        else:
            used = torch.randint(c.count[0], c.count[1] + 1, (n,), device=dev)
            cpa_lo, cpa_hi = torch.full((n,), c.cpa[0], device=dev), torch.full((n,), c.cpa[1], device=dev)
        # Traffic never steers, so a course through an obstacle or another boat would sail straight through it:
        # re-draw such boats up to c.tries times, then leave the slot empty (bug_log 2026-12-02).
        from usv_core import course_conflicts
        obstacles = None
        if c.avoid_obstacles and getattr(self, "objects", None) is not None:
            o = self.objects
            extent = torch.where(o.radius > 0, o.radius, o.b.norm(dim=-1))
            obstacles = (o.a[env_ids], extent[env_ids], o.active[env_ids])
        placed = []                                                 # (pos, vel, half length, active) per slot
        half = c.hull.length / 2
        for k in range(c.slots):
            pos, heading = torch.zeros(n, 2, device=dev), torch.zeros(n, device=dev)
            speed = torch.zeros(n, device=dev)
            todo = k < used
            for _ in range(c.tries):
                rows = todo.nonzero(as_tuple=False).squeeze(-1)
                m = rows.numel()
                if m == 0:
                    break
                kind = torch.randint(len(c.kinds), (m,), device=dev)
                lo_hi = lambda r: r[0] + (r[1] - r[0]) * torch.rand(m, device=dev)
                t_meet, sp = lo_hi(c.t_meet), lo_hi(c.speed)
                cpa = (cpa_lo[rows] + (cpa_hi[rows] - cpa_lo[rows]) * torch.rand(m, device=dev)) * torch.where(
                    torch.rand(m, device=dev) < 0.5, -1.0, 1.0)        # sign = side
                p_m, h_m = torch.zeros(m, 2, device=dev), torch.zeros(m, device=dev)
                for i, name in enumerate(c.kinds):
                    sel = kind == i
                    if bool(sel.any()):
                        r = rows[sel]
                        p_m[sel], h_m[sel] = encounter(name, start[r], ego_yaw[r], ego_speed[r], t_meet[sel], cpa[sel], sp[sel])
                v_m = sp[:, None] * torch.stack([torch.cos(h_m), torch.sin(h_m)], -1)
                others = None
                if placed:
                    others = tuple(torch.stack([q[i] for q in placed], 1)[rows] for i in range(4))
                bad = course_conflicts(p_m, v_m, self.cfg.episode_length_s, half,
                                       obstacles=None if obstacles is None else tuple(x[rows] for x in obstacles),
                                       others=others)
                good = rows[~bad]
                pos[good], heading[good], speed[good] = p_m[~bad], h_m[~bad], sp[~bad]
                todo[good] = False
            active = (k < used) & ~todo                             # still conflicting after c.tries: slot left empty
            tr.set_steady_rows(env_ids, k, pos, heading, speed, length=c.hull.length, beam=c.hull.beam,
                               deck=c.hull.freeboard, ride=c.ride, active=active)
            vel = speed[:, None] * torch.stack([torch.cos(heading), torch.sin(heading)], -1)
            placed.append((pos, vel, torch.full((n,), half, device=dev), active))
        self.draw_traffic(env_ids, self.sim_time)

    def update_traffic(self) -> None:
        """Once per policy step, after the treadmill: move the traffic to the end of this step and draw it there."""
        self.traffic.step(self.step_dt)
        self.draw_traffic(None, self.sim_time + self.step_dt)

    def draw_traffic(self, env_ids, t: float) -> None:
        """Put each slot's body where usv_core.Traffic says (voyage frame -> this world's plot), riding the waves;
        unused slots parked far below the sea."""
        if not self._draw_traffic:
            return
        tr = self.traffic
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
        pos3, quat = tr.pose(self.sea, t)                           # [W, M, 3] (z = waterline height), [W, M, 4]
        origins, offset = self.scene.env_origins[ids], self.sea_offset[ids, :2]
        for k, body in enumerate(self.traffic_bodies):
            on = tr.active[ids, k]
            pose = torch.empty(ids.numel(), 7, device=self.device)
            pose[:, :2] = origins[:, :2] + pos3[ids, k, :2] - offset
            pose[:, 2] = origins[:, 2] + torch.where(on, pos3[ids, k, 2] + self._traffic_com_z,
                                                     torch.full_like(pose[:, 2], -100.0))
            pose[:, 3:7] = quat[ids, k]
            body.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)

    def tanker_gap(self) -> torch.Tensor:
        """[N] smallest gap between the ego's footprint and the tanker's hull box [m]; below 0 they touch."""
        t = self.tanker_state()
        half = torch.tensor([self.cfg.tanker.hull.length / 2, self.cfg.tanker.hull.beam / 2], device=self.device)
        self._tanker_obstacle.set_boxes(0, t.pos[:, :2], half.expand(self.num_envs, 2), yaw_of(t.quat),
                                        self.cfg.tanker.hull.freeboard)
        ego = self.boat_state()
        return self._tanker_obstacle.clearance(ego.pos, ego.quat, self._ego_outline)[0]

    def obstacle_gap(self) -> torch.Tensor:
        """[N] smallest gap between the ego's footprint and any active obstacle [m]; below 0 they touch."""
        ego = self.boat_state()
        return self.objects.clearance(ego.pos, ego.quat, self._ego_outline)[0]

    def place_obstacle_bodies(self, env_ids: torch.Tensor) -> None:
        """Draw each slot where the WorldObjects table says (voyage frame -> this world's plot), or parked if unused."""
        from .obstacles_cfg import PARKED_Z
        o = self.objects
        for k, (body, slot) in enumerate(zip(self.obstacle_bodies, self.obstacle_slots)):
            pose = body.data.default_root_pose.torch[env_ids].clone()
            on = o.active[env_ids, k]
            plot = o.a[env_ids, k] - self.sea_offset[env_ids, :2]
            pose[:, :2] = self.scene.env_origins[env_ids, :2] + plot
            pose[:, 2] = self.scene.env_origins[env_ids, 2] + torch.where(on, torch.full_like(plot[:, 0], slot.centre_z),
                                                                          torch.full_like(plot[:, 0], PARKED_Z))
            yaw = o.yaw[env_ids, k]
            pose[:, 3:7] = torch.stack([torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2), torch.cos(yaw / 2)], -1)
            body.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)

    def update_lidar(self) -> None:
        """Scan when the lidar is due, before any treadmill move so position and offset agree."""
        if self.lidar is None or self.sim_time < self._next_lidar_time:
            return
        foam = 0.0
        if self.cfg.lidar.water == "angle":                  # whitecaps send light back, clear water hardly any
            now = self.sea.sea_state()
            foam = foam_cover(now["hs"], now["tp"])
        if self.tanker is None and self.traffic is None:
            scan = self.lidar.scan(self.boat_state(), self.sea, self.sim_time, objects=self.objects, foam=foam,
                                   spray=self.spray)
        else:
            boxes, own = self.vessel_boxes()
            scan = self.lidar.scan(self.boat_state(), self.sea, self.sim_time, objects=self.objects, vessels=boxes,
                                   rows=torch.arange(self.num_envs, device=self.device), self_slot=own, foam=foam,
                                   spray=self.spray)
        self.lidar_ranges, self.lidar_hits = scan.ranges, scan.hits
        self.lidar_source = scan.source
        if getattr(self, "lidar_stack", None) is not None:   # keep the last scans as sector ranges (oldest first)
            from usv_core.lidar import sectors
            self.lidar_stack = torch.cat([self.lidar_stack[:, 1:], sectors(scan.ranges, self.cfg.lidar)[:, None]], 1)
        self._next_lidar_time = self.sim_time + self.cfg.lidar.update_period

    def recenter(self) -> None:
        """Treadmill: move boats that strayed back to their plot centre and remember how far."""
        plot = self.plot_position()
        far = plot[:, :2].norm(dim=-1) > self.cfg.recenter_radius
        if not bool(far.any()):
            return
        ids = far.nonzero(as_tuple=False).squeeze(-1)
        shift = torch.zeros_like(plot)
        shift[ids, :2] = plot[ids, :2]                      # horizontal only; height and attitude untouched
        self.fleet.apply_shift(shift)                       # one offset per world: every vessel in it moves together
        for body in (self.boat, self.tanker, *self.obstacle_bodies):   # obstacles ride the treadmill like vessels
            if body is None:
                continue
            pose = body.data.root_link_pose_w.torch[ids].clone()   # (x, y, z, qx, qy, qz, qw)
            pose[:, :3] -= shift[ids]
            body.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)   # velocities are not touched

    def place_tanker(self, env_ids: torch.Tensor, ego_yaw: torch.Tensor) -> None:
        """Reset: the tanker at `offset` in the ego's frame, same heading, already at cruise speed, on the waves."""
        c, n = self.cfg.tanker, env_ids.numel()
        cos, sin = torch.cos(ego_yaw), torch.sin(ego_yaw)
        jx, jy = c.offset_jitter
        ox = c.offset[0] + jx * (2 * torch.rand(n, device=self.device) - 1)
        oy = c.offset[1] + jy * (2 * torch.rand(n, device=self.device) - 1)
        xy = torch.stack([cos * ox - sin * oy, sin * ox + cos * oy], -1)            # plot frame (ego at the centre)
        roll = pitch = torch.zeros_like(ego_yaw)
        if c.spawn_on_waves:
            # least-squares plane z = a + b x + c y through the sea under a 7 x 3 grid on the hull (body x, y)
            gx, gy = torch.meshgrid(torch.linspace(-c.hull.length / 2, c.hull.length / 2, 7, device=self.device),
                                    torch.linspace(-c.hull.beam / 2, c.hull.beam / 2, 3, device=self.device), indexing="ij")
            bx, by = gx.reshape(-1), gy.reshape(-1)                                   # [P] body frame
            wx = xy[:, None, 0] + cos[:, None] * bx - sin[:, None] * by
            wy = xy[:, None, 1] + sin[:, None] * bx + cos[:, None] * by
            probe = torch.zeros(self.num_envs, bx.numel(), 2, device=self.device)
            probe[env_ids] = torch.stack([wx, wy], -1) + self.sea_offset[env_ids, None, :2]
            z = self.sea.height(probe, self.sim_time)[env_ids]                       # [n, P]
            A = torch.stack([torch.ones_like(bx), bx, by], -1)                       # [P, 3]
            coef = z @ torch.linalg.pinv(A).T                                        # [n, 3]
            eta = coef[:, 0]
            pitch, roll = -torch.atan(coef[:, 1]), torch.atan(coef[:, 2])            # bow up = negative pitch (FLU)
        else:
            probe = torch.zeros(self.num_envs, 1, 2, device=self.device)
            probe[env_ids, 0] = xy + self.sea_offset[env_ids, :2]
            eta = self.sea.height(probe, self.sim_time)[env_ids, 0]
        pose = self.tanker.data.default_root_pose.torch[env_ids].clone()
        pose[:, :2] = self.scene.env_origins[env_ids, :2] + xy
        pose[:, 2] = self.scene.env_origins[env_ids, 2] + c.hull.com[2] + eta
        pose[:, 3:7] = quat_from_euler(roll, pitch, ego_yaw)
        vel = torch.zeros(n, 6, device=self.device)
        vel[:, 0], vel[:, 1] = c.speed * cos, c.speed * sin
        self.tanker.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        self.tanker.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=env_ids)
        self.tanker_autopilot.set(env_ids, c.speed, ego_yaw, self.tanker_cruise)
        self.tanker_actuators.reset(env_ids)
        self.tanker_actuators.state[env_ids, 0] = self.tanker_cruise       # screws already turning at cruise
        self.fleet["tanker"].reset(env_ids)

    def reset(self, *args, **kwargs):
        """With cfg.random_episode_start, the first reset also spreads the boats over their episode (as rsl_rl's
        init_at_random_ep_len): otherwise all of them time out on the same step and PPO sees them in lockstep."""
        out = super().reset(*args, **kwargs)
        if getattr(self.cfg, "random_episode_start", False) and not getattr(self, "_spread", False):
            self._spread = True
            self.episode_length_buf[:] = torch.randint_like(self.episode_length_buf, high=int(self.max_episode_length))
        return out

    def step(self, action):
        self.update_spray()                                          # up to now, so the scan of this step sees it
        obs, rew, terminated, truncated, extras = super().step(action)
        # one world whose physics blew up must not poison the whole PPO batch with NaN (guard.py; 7-8 Dec)
        from .guard import sanitize_step
        obs, rew, bad_r, bad_o = sanitize_step(obs, rew, getattr(self.cfg, "nonfinite_reward", 0.0))
        bad = bad_r | bad_o
        self.nonfinite_count = getattr(self, "nonfinite_count", 0) + int(bad.sum())
        if bool(bad.any()) and not getattr(self, "_nonfinite_reported", False):
            self._nonfinite_reported = True
            w = int(bad.nonzero()[0, 0])
            s = self.boat_state()
            print(f"NONFINITE first at sim time {self.sim_time:.2f} s: {int(bad.sum())} worlds, e.g. world {w}: "
                  f"reward bad {bool(bad_r[w])}, obs bad {bool(bad_o[w])}, pos {s.pos[w].tolist()}, "
                  f"vel {s.lin_vel[w].tolist()}, action {self.action_manager.action[w].tolist()}", flush=True)
        log = extras.setdefault("log", {})
        log["Diagnostics/nonfinite_worlds"] = torch.tensor(float(bad.sum()), device=self.device)
        log["Diagnostics/nonfinite_total"] = torch.tensor(float(self.nonfinite_count), device=self.device)
        if self.feed is not None:
            self.feed.tick()
        return obs, rew, terminated, truncated, extras
