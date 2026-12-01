#!/bin/bash
# User-level part of the lab protocol (no admin rights). See docs/LAB_PROTOCOL.md.
#
#   bash tools/lab/install_user.sh             # start the health logger and netwatch now (tmux), if not running
#   bash tools/lab/install_user.sh --at-boot   # ... and restart both after every reboot (two marked crontab lines)
#   bash tools/lab/install_user.sh --remove    # stop both and remove the crontab lines
#   bash tools/lab/install_user.sh --status
#
# The account is shared: the crontab lines carry the marker "# usv-lab" and nothing else in the crontab is touched.
set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
HEALTH="python3 $REPO/tools/lab/health.py"
NETW="python3 $REPO/tools/lab/netwatch.py"
MARK="# usv-lab"

start() {
  tmux has-session -t health 2>/dev/null && echo "health logger: already running" || { tmux new -d -s health "$HEALTH"; echo "health logger: started"; }
  tmux has-session -t netwatch 2>/dev/null && echo "netwatch: already running" || { tmux new -d -s netwatch "$NETW"; echo "netwatch: started"; }
}
status() {
  for s in health netwatch dash; do printf "%-9s %s\n" "$s" "$(tmux has-session -t $s 2>/dev/null && echo running || echo stopped)"; done
  echo "newest health line: $(tail -1 "$(ls -t ~/health/health-*.csv 2>/dev/null | head -1)" 2>/dev/null | cut -c1-60)"
  echo "crontab: $(crontab -l 2>/dev/null | grep -c "$MARK") usv-lab line(s)"
}
case "${1:-}" in
  "") start ;;
  --at-boot)
    start
    { crontab -l 2>/dev/null | grep -v "$MARK"
      echo "@reboot sleep 60; tmux new -d -s health \"$HEALTH\" $MARK"
      echo "@reboot sleep 90; tmux new -d -s netwatch \"$NETW\" $MARK"; } | crontab -
    echo "crontab: health logger and netwatch now restart after every reboot (lines marked '$MARK')" ;;
  --remove)
    tmux kill-session -t netwatch 2>/dev/null; tmux kill-session -t health 2>/dev/null
    crontab -l 2>/dev/null | grep -v "$MARK" | crontab -
    echo "stopped; usv-lab crontab lines removed" ;;
  --status) status ;;
  *) echo "usage: $0 [--at-boot|--remove|--status]"; exit 2 ;;
esac
