#!/bin/bash
# Lab machine hardening, for whoever has admin (sudo) rights. See docs/LAB_PROTOCOL.md.
#
#   sudo bash tools/lab/admin_hardening.sh            # dry run: print what would change, change nothing
#   sudo bash tools/lab/admin_hardening.sh --apply    # make the changes (safe to run again)
#   sudo bash tools/lab/admin_hardening.sh --undo     # remove every file this script added
#
# Every change is a separate file named *usv* under /etc, so it is easy to see and to remove. Nothing here touches
# other users' files, installs packages, or reboots. What each part is for:
#   1 persistent journal      system logs survive a reboot, so the next hang leaves its last messages
#   2 kernel reboots itself   reboot 10 s after a kernel panic, an oops or a CPU soft lockup; Alt+SysRq fully on
#   3 watchdog                systemd pets a watchdog; if the whole system stops answering, it reboots
#   4 Wi-Fi power saving off  the 19 Nov drop began as an "inactivity" disconnect
#   5 network control         lets multy-surya's netwatch reconnect Wi-Fi without a password prompt
#   6 GPU limits              persistence mode, 350 W power cap (stock 450 W): less heat under 24/7 benchmarks
#   7 no automatic reboots    unattended upgrades never reboot by themselves
#   8 tailscale on at boot
#   9 (only with OFFLINE_CPUS="10 11") switch failing CPUs off at every boot (docs/LAB_PROTOCOL.md section F)
#       sudo OFFLINE_CPUS="10 11" bash tools/lab/admin_hardening.sh --apply
set -u
MODE=dry
case "${1:-}" in --apply) MODE=apply ;; --undo) MODE=undo ;; "") ;; *) echo "usage: $0 [--apply|--undo]"; exit 2 ;; esac
[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 1; }
USER_NAME=multy-surya
FILES=(/etc/systemd/journald.conf.d/usv-persistent.conf /etc/sysctl.d/90-usv-lab.conf
       /etc/systemd/system.conf.d/usv-watchdog.conf /etc/modules-load.d/usv-softdog.conf
       /etc/NetworkManager/conf.d/usv-wifi-powersave.conf
       /etc/polkit-1/localauthority/50-local.d/usv-netwatch.pkla
       /etc/systemd/system/usv-gpu-limits.service /etc/apt/apt.conf.d/52usv-no-auto-reboot
       /etc/systemd/system/usv-cpu-offline.service)

if [ "$MODE" = undo ]; then
  for f in "${FILES[@]}"; do [ -e "$f" ] && { rm -v "$f"; }; done
  systemctl disable --now usv-gpu-limits.service usv-cpu-offline.service 2>/dev/null
  sysctl --system >/dev/null; systemctl daemon-reload
  echo "removed. A reboot clears the watchdog and kernel settings that were live."
  exit 0
fi

put() {  # put <path> <content>: write a file, or show it in a dry run
  local path=$1 content=$2
  if [ -e "$path" ] && [ "$(cat "$path")" = "$content" ]; then echo "  unchanged  $path"; return 1; fi
  if [ "$MODE" = dry ]; then echo "  would write $path:"; echo "$content" | sed 's/^/      /'; return 1; fi
  mkdir -p "$(dirname "$path")"; printf '%s\n' "$content" > "$path"; echo "  wrote      $path"; return 0
}
run() { if [ "$MODE" = dry ]; then echo "  would run  $*"; else echo "  run        $*"; "$@"; fi; }

echo "== 1 persistent journal"
put /etc/systemd/journald.conf.d/usv-persistent.conf "[Journal]
Storage=persistent" && { mkdir -p /var/log/journal; systemctl restart systemd-journald; }

echo "== 2 kernel reboots itself after a panic, oops or soft lockup"
put /etc/sysctl.d/90-usv-lab.conf "# usv lab: never sit hung for days
kernel.panic = 10
kernel.panic_on_oops = 1
kernel.softlockup_panic = 1
kernel.sysrq = 1" && sysctl --system >/dev/null

echo "== 3 watchdog (reboot if the whole system stops answering)"
if ls /dev/watchdog* >/dev/null 2>&1; then echo "  hardware or existing watchdog: $(ls /dev/watchdog* | tr '\n' ' ')"
else put /etc/modules-load.d/usv-softdog.conf "softdog" && modprobe softdog; fi
put /etc/systemd/system.conf.d/usv-watchdog.conf "[Manager]
RuntimeWatchdogSec=60
RebootWatchdogSec=10min" && systemctl daemon-reexec

echo "== 4 Wi-Fi power saving off (applies at the next reconnect)"
put /etc/NetworkManager/conf.d/usv-wifi-powersave.conf "[connection]
wifi.powersave = 2" && echo "  (takes effect when Wi-Fi next reconnects; no restart forced now)"

echo "== 5 let $USER_NAME manage NetworkManager without a password (for tools/lab/netwatch.py)"
put /etc/polkit-1/localauthority/50-local.d/usv-netwatch.pkla "[usv: $USER_NAME may reconnect the network]
Identity=unix-user:$USER_NAME
Action=org.freedesktop.NetworkManager.*
ResultAny=yes
ResultInactive=yes
ResultActive=yes" || true

echo "== 6 GPU: persistence mode and a 350 W power cap, at every boot"
put /etc/systemd/system/usv-gpu-limits.service "[Unit]
Description=usv lab GPU limits (persistence mode, 350 W cap)
After=nvidia-persistenced.service

[Service]
Type=oneshot
ExecStart=/usr/bin/nvidia-smi -pm 1
ExecStart=/usr/bin/nvidia-smi -pl 350
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target" && { systemctl daemon-reload; systemctl enable --now usv-gpu-limits.service; }

echo "== 7 unattended upgrades never reboot on their own"
put /etc/apt/apt.conf.d/52usv-no-auto-reboot 'Unattended-Upgrade::Automatic-Reboot "false";' || true

echo "== 8 tailscale starts at boot"
if [ "$(systemctl is-enabled tailscaled 2>/dev/null)" = enabled ]; then echo "  already enabled"; else run systemctl enable --now tailscaled; fi

echo "== 9 failing CPUs off at every boot"
if [ -n "${OFFLINE_CPUS:-}" ]; then
  lines=""; for c in $OFFLINE_CPUS; do lines="${lines}ExecStart=/bin/sh -c 'echo 0 > /sys/devices/system/cpu/cpu${c}/online'
"; done
  put /etc/systemd/system/usv-cpu-offline.service "[Unit]
Description=usv lab: keep failing CPUs (${OFFLINE_CPUS}) offline

[Service]
Type=oneshot
${lines}RemainAfterExit=yes

[Install]
WantedBy=multi-user.target" && { systemctl daemon-reload; systemctl enable --now usv-cpu-offline.service; }
  for c in $OFFLINE_CPUS; do echo "  cpu$c online: $(cat /sys/devices/system/cpu/cpu$c/online 2>/dev/null)"; done
else echo "  skipped (set OFFLINE_CPUS, e.g. OFFLINE_CPUS=\"10 11\")"; fi

echo
echo "Not doable from software (please do by hand):"
echo "  - BIOS: 'Restore on AC power loss' = Power On (comes back by itself after a power cut)"
echo "  - plug in an Ethernet cable (a 'lab' wired profile already exists; enp2s0 has no cable)"
echo "  - Tailscale admin console: disable key expiry for this machine"
echo "  - plan a driver update to >= 580 (Isaac Lab 3.0's minimum; 565.77 runs with a local patch)"
echo "  - CPU: update the BIOS from Dell's Aurora R16 support page (installed: $(cat /sys/class/dmi/id/bios_version 2>/dev/null), $(cat /sys/class/dmi/id/bios_date 2>/dev/null)),"
echo "    choose Intel's default power profile, and ask Dell/Intel about a replacement (docs/LAB_PROTOCOL.md section F)"
[ "$MODE" = dry ] && echo && echo "DRY RUN: nothing changed. Re-run with --apply."
