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
