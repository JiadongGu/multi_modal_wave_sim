# multi_modal_wave_sim (usv-core) — decisions

Settled choices. Format: date — decision — why — alternatives rejected.

- 2026-11-25 — Isaac Lab manager-based env (D1), physics in pure-torch `usv_core` — reusable term library,
  usv_core testable on the Mac — direct env with our own registry.
- 2026-11-30 — skrl PPO via Isaac Lab's train entry point, TensorBoard logs; W&B mirrored from the Mac — standard
  path, no key on the shared lab account — Forge-only tracking, rsl_rl.
- 2026-12-01 — Discount 0.998 (~17 s horizon at 30 Hz) for all multi-second tasks — 0.99 (~3 s) hid the
  approach and the cost of losing the tanker; fixed T1 (45 -> 94 %), station keeping, path following — 0.99.
- 2026-12-01 — Every reward change is checked on the Mac first with scripted episodes (good > lazy > wait > crash) —
  caught waiting, ramming and freezing loopholes before GPU time — tuning by training runs alone.
- 2026-12-01 — Plain controllers are each hard task's reference result (SlotKeeper T1, TransitPilot T2) — a learned
  policy only counts if it beats one — zero/random baselines only.
- 2026-12-02 — Residual RL on SlotKeeper parked — v1-v5 stayed below the controller; direct PPO with the right
  horizon beats it at SS3-4 — more residual tuning.
- 2026-12-02 — T2 layout: traffic placed first, obstacles re-drawn off every traffic course — dropping traffic whose
  course crossed an obstacle removed ~79 % of encounters — re-drawing traffic, reactive traffic (later option).
- 2026-12-02 — 2,048-world cap on the lab stays — both full crashes (30 Nov, 2 Dec) happened in 4,096-world runs,
  the second with the failing core offline — lifting it after the core diagnosis.
- 2026-12-02 — Training stays headless; a separate viewer (watch_policy.py) plays the newest checkpoint — drawing
  thousands of worlds would slow training — rendering the training env.
- 2026-12-02 — W&B destination astra-rl/usv-benchmark (chosen by Jiadong) — the key cannot write to `models` or a
  personal space — other spaces.
- 2026-12-08 — Environment first, on the 6 m Wigley: build the corridor environment
  (static + moving obstacles) now; the vessel model, sensor rung and scenario settings stay swappable, so the GPPH or
  a ROM drops in later — building on the GPPH first (it cannot steer yet: sway, roll, yaw locked).
- 2026-12-08 — Corridor sensor: a 2D lidar (horizon-level, 40 sectors, last 5 scans), optional 2.5D (2-3 rows),
  for ranging / obstacle detection only  — replaces the 5 Dec "full 3D lidar" choice — the full lidar
  (kept for sensor studies; Warp makes it affordable).
- 2026-12-08 — One queue at a time on the lab: runq takes a machine-wide lock; chain with `runq.py run Q --wait` —
  tmux waiter loops (one ran a queue twice on 7 Dec).
- 2026-12-09 — Worlds on the lab: 2,048 per job, 4,096 in total, only with CPU turbo off — stable for a week that way —
  2,048 in total.
- 2026-12-09 — Traffic is placed so no two boats ever meet during an episode — crossing hulls made scenes unfair —
  letting them pass through each other.
- 2026-12-10 — Corridor lidar defaults to 0.6 m above the water — at 1.4 m it cannot see 1 m buoys — 1.4 m (still an
  option: the -L14 tasks, used for the main heatmap).
- 2026-12-10 — Videos and viewer use the plain look with subtle foam — picked from five side by side — painted sky,
  glossy water.
- 2026-12-12 — A choice between options needs complete results for every option — crashed tests once handed the pick to
  the only height that ran — picking among whatever finished.
- 2026-12-12 — Train at a fixed SS3 when one policy must do everything — best from flat to SS3 over two seeds — calm
  training (collapses at SS4), curriculum (better only at SS5).
- 2026-12-19 — Realism is judged by whether perception fails as it does at sea (docs/FIDELITY_PLAN.md) — measurable —
  judging by looks.
- 2026-12-19 — Changes go through work orders with an automatic gate and an independent verdict (docs/TEAM.md) — skipped
  checks caused the costliest mistakes — trusting the author's own test.
