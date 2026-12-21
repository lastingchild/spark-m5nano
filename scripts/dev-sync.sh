#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Fast dev-loop sync: rsync Python overlay files to Spark nodes' ~/vllm-m5nano-dev/vllm
# (used with DEV_TREE=1 in tp2.sh). First run seeds ~/vllm-m5nano-dev from the image.
#   scripts/dev-sync.sh [node ...]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ -f "$ROOT/.env.local" ] && source "$ROOT/.env.local"

REV="$(tr -d '[:space:]' < "$ROOT/overlay/VLLM_REV")"
IMAGE="${IMAGE_NAME:-spark-m5nano}:${REV}"
VLLM_DEV="${VLLM_DEV:-\$HOME/vllm-m5nano-dev}"

if [ "$#" -gt 0 ]; then
  NODES=("$@")
elif [ -n "${NODES:-}" ]; then
  read -r -a NODES <<< "$NODES"
else
  NODES=("${HEAD:-spark-head}" "${WORKER:-spark-worker}")
fi

for node in "${NODES[@]}"; do
  if ! ssh "$node" "test -d \"$VLLM_DEV/vllm\""; then
    echo "[$node] seeding $VLLM_DEV from $IMAGE (one-time, preserves compiled .so)..."
    ssh "$node" "mkdir -p \"$VLLM_DEV\" && docker run --rm --entrypoint '' -v \"$VLLM_DEV:/out\" $IMAGE cp -a /opt/spark-ernie55/vllm/. /out/ && sudo chown -R \$(id -u):\$(id -g) \"$VLLM_DEV\""
  fi
done

for node in "${NODES[@]}"; do
  rsync -rtz --include='*/' --include='*.py' --exclude='*' \
    "$ROOT/overlay/vllm/" "$node:$VLLM_DEV/vllm/"
  echo "[$node] synced $ROOT/overlay/vllm -> $VLLM_DEV/vllm"
done
