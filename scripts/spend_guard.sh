#!/usr/bin/env bash
# Spending guard: after N hours, STOP this Vast instance (GPU billing ends; the disk with every run, checkpoint and
# log is kept). Stop, not destroy: nothing is lost, and a stopped run resumes from its last checkpoint after a restart.
# Run it in its own tmux window right after renting (Ctrl-b c); Ctrl-C cancels it.
#
#   export VAST_API_KEY=...                     # from cloud.vast.ai -> Account -> API keys
#   bash scripts/spend_guard.sh 20              # stop after 20 hours
#   bash scripts/spend_guard.sh 20 12345678     # instance id given explicitly
#
# 30 minutes before the deadline it writes a warning to runs/GUARD.txt and the screen. Restart later from the laptop:
# vastai start instance <id>  (the same GPU may be rented out meanwhile; the disk always stays).
# Disk storage is still billed while stopped (a few cents an hour): destroy once pull_results.ps1 said SAFE TO DESTROY.
set -u
cd "$(dirname "$0")/.."
hours=${1:?usage: bash scripts/spend_guard.sh <hours> [instance_id]}
id=${2:-${CONTAINER_ID:-}}
[ -z "$id" ] && [ -n "${VAST_CONTAINERLABEL:-}" ] && id=${VAST_CONTAINERLABEL#C.}
[ -n "$id" ] || { echo "No instance id: pass it as the second argument (vastai show instances)."; exit 1; }
[ -n "${VAST_API_KEY:-}" ] || { echo "Set VAST_API_KEY first (cloud.vast.ai -> Account -> API keys)."; exit 1; }
command -v vastai > /dev/null || pip install -q vastai
vastai set api-key "$VAST_API_KEY" > /dev/null

secs=$(awk -v h="$hours" 'BEGIN { printf "%d", h * 3600 }')
deadline=$(( $(date +%s) + secs ))
mkdir -p runs
msg() { echo "$(date '+%F %T') $*" | tee -a runs/GUARD.txt; }
msg "spend guard armed: instance $id will be STOPPED at $(date -d @$deadline '+%F %T') ($hours h). Ctrl-C to cancel."
warned=0
while [ "$(date +%s)" -lt "$deadline" ]; do
  left=$(( deadline - $(date +%s) ))
  if [ "$warned" = 0 ] && [ "$left" -le 1800 ]; then
    msg "WARNING: instance stops in $(( left / 60 )) min. Pull results now (pull_results.ps1) or restart this guard with more hours."
    warned=1
  fi
  sleep 60
done
msg "deadline reached: stopping instance $id (disk and all runs are kept; training resumes from its last checkpoint)"
vastai stop instance "$id"
