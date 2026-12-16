# Lab machine protocol: keep it up, and know why when it is not

The lab machine (Ubuntu, RTX 4090, shared account `multy-surya`) went silent three times in three weeks:
13 Nov (hung), 19 Nov (Wi-Fi gave up; fixed), 30 Nov 23:12 (during a 4,096-world benchmark; cause pending the
post-mortem). This page is what to do at the machine, what to install, and the rules our tools follow.
`docs/LAB_RECOVERY.md` has the step-by-step for bringing a dead machine back.

What software can and cannot do here: nothing running on a hung machine can rescue it. Only three things can:
the kernel and a watchdog rebooting it (needs admin, part B), a person at the machine, or not hanging it in the
first place (part C). Everything else makes the next outage short and explained.

## A. At the machine, every time it comes back (5 minutes, no admin)

- [ ] Monitor on the RTX 4090's ports. Frozen (Caps Lock dead)? Alt+SysRq then R E I S U B, or hold power 10 s.
- [ ] Log in, open a terminal, then:

```bash
cd ~/dev/mmws-usv-core && git pull
```
```bash
python3 tools/lab/postmortem.py --hours 24 | tee ~/health/postmortem-$(date +%F).txt
```
```bash
bash tools/lab/install_user.sh --at-boot
```
```bash
bash tools/lab/install_user.sh --status
```

- [ ] Note the verdict (stopped / network only / clean stop) and the last 30 minutes of GPU temperature and power
      it prints; tell Claude, or let Claude read `~/health/postmortem-<date>.txt`.
- [ ] `hostname -I`: the campus IP, the way in from campus if Tailscale is down.

`install_user.sh --at-boot` starts the health logger and netwatch now and adds two crontab lines (marked
`# usv-lab`, nothing else touched) so both restart after every reboot. Undo with `--remove`.

## B. Ask the admin once (one script, reviewed, reversible)

Applied 2 Dec 2026 (with `OFFLINE_CPUS="10 11"`); verified in bug_log. The hand items below are still open.

```bash
sudo bash tools/lab/admin_hardening.sh             # dry run: prints every change, changes nothing
```
```bash
sudo bash tools/lab/admin_hardening.sh --apply
```

| Part | What it does | Against |
|---|---|---|
| Persistent journal | System logs survive reboots | Hangs that leave no trace (13 Nov) |
| Kernel self-reboot | Reboot 10 s after a panic, an oops or a CPU soft lockup; SysRq fully on | Sitting hung for days (11 Nov oops, 13 Nov, 30 Nov?) |
| Watchdog | systemd pets a watchdog every 60 s; no answer, reboot | Whole-system freezes |
| Wi-Fi power saving off | Wi-Fi stays awake | The 19 Nov "inactivity" drop |
| Network control for this user | netwatch can reconnect without a password | Network gone for hours with nobody at the machine |
| GPU persistence + 350 W cap | Less heat under 24/7 runs (stock 450 W; a few % slower) | Thermal or power-supply trouble under load |
| No automatic reboots from updates | Updates never restart the machine mid-run | Silent restarts |
| Tailscale on at boot | Comes back on the tailnet by itself | Unreachable after a reboot |

Undo everything: `sudo bash tools/lab/admin_hardening.sh --undo`. Also ask, by hand:
- **an Ethernet cable** (a "lab" wired profile already exists; `enp2s0` has none): the biggest single fix for drops;
- BIOS "Restore on AC power loss = Power On";
- Tailscale admin console: disable key expiry for this machine;
- a driver update to 580 or newer when convenient (Isaac Lab 3.0's minimum; 565.77 runs with a local patch).

Limits, said plainly: a software watchdog (`softdog`) cannot fire if the kernel itself is frozen with interrupts
off; a hardware watchdog (Intel boards usually have `iTCO_wdt`) can. The script uses whichever exists. With
`panic_on_oops` a kernel oops reboots the machine and ends the running job, which is the point: an oops leaves the
system half-broken and it is what preceded trouble on 11 Nov.

## C. Rules our tools enforce (in `tools/runs/runq.py`, on by default)

1. **No evidence, no run.** The queue refuses to start when the health logger has not written in 3 minutes.
2. **Cool-down.** Before each job, if the GPU is at 83 C or more, wait until it is below 75 C (up to 30 min).
3. **Size cap: 2,048 worlds.** Jobs above it are skipped with a note on the dashboard. Raise it on purpose:
   `USV_MAX_ENVS=4096 python3 tools/runs/runq.py run ...`. Lifted on 2 Dec for one T2 run; the machine reset
   itself at 12:01 during it, the second full crash during a 4,096-world run (30 Nov, 2 Dec) with the failing
   core already off. Keep the cap until that is explained. 5 Dec 21:26: a third silent reset, at 2,048 worlds and
   moderate load (GPU 39 C, ~70 W): the cap does not prevent it. Cause still unknown (`sudo ls /sys/fs/pstore`).
   **9 Dec (Jiadong): 2,048 per job, 4,096 across jobs running at once** (`runq --slots N`;
   `USV_MAX_TOTAL_ENVS`, default 4,096). Basis: three resets on 8 Dec within 45 min with turbo on, none in the
   27 h since `intel_pstate/no_turbo=1` (19:05 on 8 Dec), which points at the degraded i9-14900KF. The earlier
   4,096-world crashes (30 Nov, 2 Dec) were with turbo on. Turbo-off does not survive a reboot yet: after any
   reboot, check `cat /sys/devices/system/cpu/intel_pstate/no_turbo` is 1 before starting paired trainings.
4. **A gap between Isaac runs** (12 s): Isaac sometimes segfaults when started right after another one.
4a. **One queue at a time** (8 Dec): runq holds `~/runs/runq.lock`; a second queue is refused. Chain with
   `runq.py run next.json --wait`, never with a tmux loop (on 7 Dec a waiter loop ran a queue twice).
5. **Overnight batches report progress in the dashboard**, so an outage shows exactly which job it hit.

## D. Watching it from the Mac

```bash
ssh -N -L 8770:127.0.0.1:8770 multy-surya@100.77.125.24
```
Then http://localhost:8770: the Machine view shows the newest health line (GPU temperature, power, Wi-Fi, Tailscale)
and how long ago it was written; a stale line means the machine stopped or the network did. netwatch's log
(`~/health/netwatch-*.csv`) says which: lines continuing while Tailscale is offline mean the machine was alive.

## F. The failing CPU core (found 1 Dec)

The crashes have one shape: the kernel or a Python process executes garbage, always on CPU 10 or 11, the two
threads of physical core 5, one of the two cores that boost to 6.1 GHz:

| When | What | Where |
|---|---|---|
| 11 Nov 23:45 | python3 "invalid opcode" inside libpython | |
| 11 Nov 23:52 | python3 segfault in PyTorch | CPU 10 |
| 11 Nov 23:54 | kernel oops (executed a non-code page) | CPU 10 |
| 16 Nov 12:59 | python3 segfault | CPU 10 |
| 30 Nov 23:10 | kernel oops twice, then frozen 13 h | CPU 11 |

That is the known Intel 13th/14th-generation instability (this is an i9-14900KF): the highest-boost cores degrade
and then fail under bursts of load. Microcode 0x133 (loaded) stops further damage but does not repair it. Not heat:
the GPU was at 65 C and 90 W. In order of effect:

1. **Now, no admin:** our runner keeps every job off those CPUs:
   `USV_AVOID_CPUS=10,11 python3 tools/runs/runq.py run ...` (the kernel can still use the core).
2. **Admin, minutes (done 2 Dec):** switch the core off at every boot:
   `sudo OFFLINE_CPUS="10 11" bash tools/lab/admin_hardening.sh --apply` (costs 1 of 24 cores; undo with `--undo`).
3. **Admin, an hour:** update the BIOS from Dell's support page for the Alienware Aurora R16 (installed: 2.12.0,
   September 2024) and choose Intel's default power settings; this caps the boost voltage that does the damage.
4. **Replacement:** Intel extended the warranty on affected 13th/14th-gen desktop CPUs; on an Alienware the claim
   goes through Dell. The log table above is the evidence to send.

To prove it before a replacement: a short compute test pinned to CPU 10, then to CPU 2, checking every result.
Errors or a crash only on CPU 10 settle it. It can crash the machine, so only with someone nearby.

## E. If it keeps happening

Move long training and sweeps to Great Lakes (the cluster) and keep the lab machine for development and
interactive viewing. The queue files and run folders work the same anywhere Isaac Lab runs.
