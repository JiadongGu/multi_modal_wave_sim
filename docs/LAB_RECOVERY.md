# Lab machine: getting it back, and finding out why it went

The lab machine (Ubuntu, RTX 4090, shared account `multy-surya`, Tailscale name `ubuntu`, 100.77.125.24) has gone
silent twice: 2026-11-13 06:30 and 2026-11-19 23:27 (EST), both times with the system log simply stopping. This is
what to do at the machine, and what to run afterwards. No admin rights needed except where marked.

## 1. At the machine

1. **Is it on?** Fans and lights. If off, power it on and go to step 4.
2. **Screen:** plug the monitor into the **RTX 4090's** ports (the horizontal row low on the back of the case).
   The motherboard's own video ports are dead on this CPU (i9-14900KF has no integrated graphics).
   Press the monitor's input button to pick the port you used.
3. **Frozen?** Press Caps Lock: if its light does not toggle, the system is hung.
   - Gentle reboot: hold **Alt + SysRq** (often the Print Screen key) and type **R E I S U B**, a second apart.
   - If nothing happens: hold the **power button ~10 s**, then power on.
   - It is a shared machine: a hard reset kills anything others were running. After days unreachable, nothing useful is.
4. **If the screen goes dark right after the Ubuntu boot menu:** in the menu choose *Advanced options for Ubuntu* and
   the older kernel; or press `e` on *Ubuntu*, add ` nomodeset` at the end of the `linux` line, Ctrl + X.
5. **Log in** (Wi-Fi saved under the user account may only connect after login).

## 2. Right after it is up (terminal at the machine, or SSH once it answers)

```bash
tailscale status | head -3          # should list this machine as online
hostname -I                          # campus IP: the backup route if Tailscale drops (SSH works from campus)
nvidia-smi                           # GPU healthy?
python3 ~/dev/mmws-usv-core/tools/lab/postmortem.py      # what happened (reads the logs, prints a verdict)
tmux new -d -s health "python3 ~/dev/mmws-usv-core/tools/lab/health.py"   # start the health logger
```

Tailscale logged out: `sudo tailscale up` (**needs admin**), then open the printed link and sign in.

## 3. Reading the post-mortem

| Verdict | Meaning | Next |
|---|---|---|
| network only | Health log kept writing while Tailscale was offline: the machine was alive | Wi-Fi or Tailscale problem: wired network, Tailscale key expiry (admin console: disable key expiry) |
| stopped | Log stops: froze or lost power. Check the last 30 min: rising GPU/CPU temperature, power draw, throttle flags, memory running out | Thermal, power supply or driver; tell the admin, with the report |
| clean stop | Previous boot shut down normally | Someone or something turned it off (updates, power settings, a person) |
| no health log | The logger was not running | Start it (step 2) |

The logger only helps if it is running: **start it after every boot** (not automatic, by choice: the account is shared).

## 4. Prevention checks (once)

```bash
systemctl is-enabled tailscaled                                            # should print: enabled
gsettings get org.gnome.settings-daemon.plugins.power sleep-inactive-ac-type   # 'nothing' = never sleeps on AC
cat /proc/net/wireless                                                     # Wi-Fi signal (a wired link would be steadier)
```

**19 Nov was the Wi-Fi, not a freeze** (found 30 Nov): the machine stayed up; NetworkManager dropped MWireless,
the eduroam fallback failed, and it stopped retrying after its default 4 attempts. Fixed at the machine (SSH cannot
change it):

```bash
nmcli connection modify MWireless connection.autoconnect-retries 0   # 0 = retry forever
nmcli connection modify eduroam connection.autoconnect no            # its saved login fails anyway
```

Worth raising with whoever administers the machine: a **wired network connection**, and the two silent drop-offs
(if the post-mortem says "stopped", it is likely hardware, power or driver, not anything a user did).
