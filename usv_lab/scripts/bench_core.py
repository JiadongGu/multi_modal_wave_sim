"""Section C of docs/ISAAC_TEST_PLAN.md: the new usv_core code (fleet, SeaView, world clearance, treadmill) on the GPU.

    python3 usv_lab/scripts/bench_core.py --out ~/bench/core       # plain python with torch + cuda, no Isaac

Prints one line per check and writes results.csv. Correctness is compared with the same inputs on the CPU.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import os
import time

import torch

from usv_core import (BodyState, ColumnBuoyancy, Composite, Fleet, HullCfg, HullGeometry, HydroDamping, ModelContext,
                      SeaCfg, SineWaveField, TwinThruster, VesselGroup, WorldObjects, box, circle, footprint_outline)

EGO = HullCfg(shape="wigley", length=6.1, beam=2.72, draft=0.6, freeboard=0.4, columns=(8, 4), com=(0.0, 0.0, -0.1))
TANKER = HullCfg(shape="wigley", length=60.0, beam=10.0, draft=4.0, freeboard=3.0, columns=(8, 4), com=(0.0, 0.0, -0.5))


def forces(cfg, dev):
    geo = HullGeometry(cfg, device=dev, dtype=torch.float32)
    return Composite({"b": ColumnBuoyancy(geo), "d": HydroDamping(geo), "t": TwinThruster(geo)})


def boats(n, seed, spread=20.0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(n, 4, generator=g) * torch.tensor([0.1, 0.1, 1.0, 1.0])
    return BodyState(pos=torch.randn(n, 3, generator=g) * torch.tensor([spread, spread, 0.3]),
                     quat=q / q.norm(dim=-1, keepdim=True), lin_vel=torch.randn(n, 3, generator=g),
                     ang_vel=torch.randn(n, 3, generator=g) * 0.3)


def to(x, dev):
    if dataclasses.is_dataclass(x):
        return dataclasses.replace(x, **{f.name: to(getattr(x, f.name), dev) for f in dataclasses.fields(x)
                                         if isinstance(getattr(x, f.name), torch.Tensor)})
    return x.to(dev)


def sea_on(sea_cpu, dev):
    return SineWaveField.from_components(to(sea_cpu.waves, dev))


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(fn, reps=50, warm=5):
    """Median ms per call (cuda-synchronised)."""
    for _ in range(warm):
        fn()
    times = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        times.append((time.perf_counter() - t0) * 1e3)
    return sorted(times)[len(times) // 2]


def setup(W, kinds, dev, seed=0):
    """A fleet with one vessel of each kind per world, its states, actions and a sea; CPU twin for comparison."""
    sea_cpu = SineWaveField(SeaCfg(hs=(1.0, 3.0), tp=(5.0, 10.0)), W, seed=seed)
    out = {}
    for d in ("cpu", dev):
        groups = [VesselGroup.per_world(k, W, 1, forces(cfg, d)) for k, cfg in kinds]
        states = [to(boats(W, seed + 10 + i), d) for i in range(len(kinds))]
        acts = [(torch.rand(W, 2, generator=torch.Generator().manual_seed(seed + 20 + i)) * 2 - 1).to(d)
                for i in range(len(kinds))]
        out[d] = (Fleet(W, groups, device=d), states, acts, sea_cpu if d == "cpu" else sea_on(sea_cpu, d))
    return out


def wrenches(fleet, states, acts, sea):
    return [g.wrench(s, ModelContext(t=4.2, dt=1 / 120, actions=a), sea)
            for g, s, a in zip(fleet.groups.values(), states, acts)]


def close(a, b, tol=1e-4):
    """allclose with an absolute floor scaled to the force size (a tanker's buoyancy is ~1e6 N)."""
    return all(torch.allclose(x.force.cpu(), y.force, rtol=tol, atol=tol * y.force.abs().max().item())
               and torch.allclose(x.torque.cpu(), y.torque, rtol=tol, atol=tol * y.torque.abs().max().item())
               for x, y in zip(a, b))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="~/bench/core")
    p.add_argument("--worlds", default="1024,4096")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    out = os.path.expanduser(args.out)
    os.makedirs(out, exist_ok=True)
    dev = args.device
    print(f"CORE {dev} {torch.cuda.get_device_name() if dev == 'cuda' else ''} torch {torch.__version__}", flush=True)
    rows = []

    def rec(check, W, what, value, ok=""):
        rows.append({"check": check, "worlds": W, "what": what, "value": value, "pass": ok})
        print(f"CORE {check} W={W:5d} {what:38s} {value}  {ok}", flush=True)

    for W in [int(x) for x in args.worlds.split(",")]:
        # C1: wrench per group, 1 vs 2 groups per world, GPU == CPU
        for kinds in ([("ego", EGO)], [("ego", EGO), ("tanker", TANKER)]):
            s = setup(W, kinds, dev)
            ok = close(wrenches(*s[dev]), wrenches(*s["cpu"]))
            ms = timed(lambda: wrenches(*s[dev]))
            rec("C1", W, f"wrench, {len(kinds)} group(s) ms", f"{ms:.3f}", "PASS" if ok else "FAIL")

        # C2: SeaView overhead (ego group through view vs the model on the plain sea)
        fleet, states, acts, sea = setup(W, [("ego", EGO)], dev)[dev]
        g = fleet["ego"]
        c = ModelContext(t=4.2, dt=1 / 120, actions=acts[0])
        plain = timed(lambda: g.model(states[0], dataclasses.replace(c, sea=sea, extras={})))
        view = timed(lambda: g.wrench(states[0], c, sea))
        extra = (view - plain) / plain * 100
        rec("C2", W, "SeaView extra per force call %", f"{extra:+.1f} ({view:.3f} vs {plain:.3f} ms)",
            "PASS" if extra < 5 else "FAIL")

        # C3: clearance, 16 objects per world x 12-point footprint
        objs = {d: WorldObjects(W, 16, device=d) for d in ("cpu", dev)}
        gen = torch.Generator().manual_seed(3)
        for w in range(W):
            xy = (torch.rand(16, 2, generator=gen) * 200 - 100).tolist()
            shapes = [circle(x, y, 2.0) if i % 2 else box(x, y, 4.0, 2.0, yaw=0.3 * i) for i, (x, y) in enumerate(xy)]
            for d in objs:
                objs[d].set(w, shapes)
        outline = footprint_outline(6.1, 2.72, n=12)
        st = boats(W, 4, spread=60.0)
        gap_cpu = objs["cpu"].clearance(st.pos, st.quat, outline)[0]
        pos, quat = st.pos.to(dev), st.quat.to(dev)
        gap_gpu = objs[dev].clearance(pos, quat, outline.to(dev))[0]
        ok = torch.allclose(gap_gpu.cpu(), gap_cpu, atol=1e-3)
        ms = timed(lambda: objs[dev].clearance(pos, quat, outline.to(dev)))
        rec("C3", W, "clearance 16 obj x 12 pts ms", f"{ms:.3f}", "PASS" if ok else "FAIL")

        # C4: treadmill with two vessels per world: forces unchanged after shift + apply_shift
        fleet, states, acts, sea = setup(W, [("ego", EGO), ("tanker", TANKER)], dev)[dev]
        states[0].pos[:, :2] *= 10.0                                      # many egos far from the plot centre
        before = [g.voyage_state(s, fleet.world_offset) for g, s in zip(fleet.groups.values(), states)]
        shift = fleet.treadmill_shift(states[0].pos, radius=50.0)
        moved = [dataclasses.replace(s, pos=s.pos - shift[g.world]) for g, s in zip(fleet.groups.values(), states)]
        fleet.apply_shift(shift)
        after = [g.voyage_state(s, fleet.world_offset) for g, s in zip(fleet.groups.values(), moved)]
        same_pos = all(torch.allclose(a.pos, b.pos, atol=1e-3) for a, b in zip(before, after))
        w_before = [g.wrench(s, ModelContext(t=4.2, dt=1 / 120, actions=a), sea)
                    for g, s, a in zip(fleet.groups.values(), before, acts)]
        w_after = [g.wrench(s, ModelContext(t=4.2, dt=1 / 120, actions=a), sea)
                   for g, s, a in zip(fleet.groups.values(), after, acts)]
        ok = same_pos and close([w.__class__(w.force.cpu(), w.torque.cpu()) for w in w_after],
                                [w.__class__(w.force.cpu(), w.torque.cpu()) for w in w_before])
        n_shift = int((shift[:, :2].norm(dim=-1) > 0).sum())
        rec("C4", W, f"treadmill ({n_shift} worlds shifted)", "voyage pos + forces unchanged" if ok else "changed",
            "PASS" if ok else "FAIL")

    with open(os.path.join(out, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"CORE DONE {sum(r['pass'] == 'PASS' for r in rows)}/{len(rows)} PASS -> {out}/results.csv", flush=True)


if __name__ == "__main__":
    main()
