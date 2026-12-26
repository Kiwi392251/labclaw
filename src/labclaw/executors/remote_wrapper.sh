#!/bin/sh
# _labclaw_run.sh - POSIX-compliant detached experiment wrapper for SSH hosts.
# Survives SSH disconnects and laptop lid-close without requiring tmux or Docker.
set -u

JOB_DIR="$1"
shift

cd "$JOB_DIR" || exit 1
mkdir -p artifacts

echo "running" > status
date -u +"%Y-%m-%dT%H:%M:%SZ" > started_at
echo "$$" > pid

export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
export LABCLAW_EXP_DIR="$JOB_DIR"
export LABCLAW_METRICS_PATH="$JOB_DIR/metrics.json"

"$@" > stdout.log 2> stderr.log
RC=$?

echo "$RC" > exit_code
date -u +"%Y-%m-%dT%H:%M:%SZ" > finished_at
if [ "$RC" -eq 0 ]; then
  echo "completed" > status
else
  echo "failed" > status
fi
exit "$RC"
