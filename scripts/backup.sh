#!/usr/bin/env bash
# Off-machine backup while the GPU machine runs: every N minutes, upload new or changed files of every run folder (runs/:
# logs, results, checkpoints, filtered data) to a PRIVATE Hugging Face repo (created if missing). Losing the machine then costs at most N
# minutes, even if the laptop is asleep. Run it in its own tmux window (Ctrl-b c); stop it with Ctrl-C.
#
#   export HF_TOKEN=hf_...        # a token with write access: huggingface.co/settings/tokens
#   bash scripts/backup.sh <your-hf-user>/t2s-rl-backup [minutes, default 15]
#
# Restore on a new machine (after unzipping script/ and dataset/ as before), from /workspace/script:
#   hf download <your-hf-user>/t2s-rl-backup --local-dir .
#   RUN=<run_id> bash scripts/pipeline.sh base   # re-merges Arm 1 from its adapter (merged weights are not backed up)
#   RUN=<run_id> bash scripts/pipeline.sh <stage>    # finished steps are skipped, GRPO resumes from the last complete checkpoint
set -euo pipefail
cd "$(dirname "$0")/.."
repo=${1:?usage: bash scripts/backup.sh <hf-user>/<repo> [minutes]}
every=${2:-15}
: "${HF_TOKEN:?set HF_TOKEN to a write token first}"
echo "Backing up to $repo (private) every $every min. Merged Arm 1 weights are skipped (rebuilt from the adapter)."
exec hf upload "$repo" . . --private --every "$every" \
  --include "runs/*" --include "requirements.lock.txt" \
  --exclude "*/merged/*" --exclude "*.tmp/*" --exclude "*.tmp"
