#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Build the spark-m5nano Docker image locally or on a remote DGX Spark node.
#   scripts/build.sh [local|<ssh-node>] [--sync-to <ssh-peer>] [--base-image <tag>]
# Defaults: node = HEAD from .env.local (or local if unset).
# Tag = spark-m5nano:<overlay/VLLM_REV>.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ -f "$ROOT/.env.local" ] && source "$ROOT/.env.local"

NODE="local"
SYNC_TO=""
BASE_IMAGE="${BASE_IMAGE:-spark-ernie55:8f3312602}"
if [ $# -ge 1 ] && [[ "$1" != --* ]]; then
  NODE="$1"
  shift
elif [ -n "${HEAD:-}" ]; then
  NODE="$HEAD"
fi
while [ $# -gt 0 ]; do
  case "$1" in
    --sync-to) SYNC_TO="${2:?missing peer}"; shift 2 ;;
    --base-image) BASE_IMAGE="${2:?missing base image}"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

REV="$(tr -d '[:space:]' < "$ROOT/overlay/VLLM_REV")"
IMAGE="${IMAGE_NAME:-spark-m5nano}:${REV}"

echo "Building image $IMAGE on $NODE (base $BASE_IMAGE, vLLM rev $REV)..."

if [ "$NODE" = "local" ]; then
  DOCKER_BUILDKIT=1 docker build \
    -t "$IMAGE" \
    --build-arg "BASE_IMAGE=$BASE_IMAGE" \
    --build-arg "VLLM_REV=$REV" \
    "$ROOT"
else
  tar -C "$ROOT" -cf - \
    Dockerfile \
    csrc \
    overlay \
    patches \
    | ssh "$NODE" "DOCKER_BUILDKIT=1 docker build -t $IMAGE --build-arg BASE_IMAGE=$BASE_IMAGE --build-arg VLLM_REV=$REV -"
fi

echo "Built $IMAGE on $NODE"

if [ -n "$SYNC_TO" ]; then
  SYNC_PORT="${SYNC_PORT:-29599}"
  if [ -n "${WORKER_SYNC_IP:-}" ]; then
    echo "Streaming $IMAGE from $NODE to $SYNC_TO directly over ConnectX-7 ${WORKER_SYNC_IP}:${SYNC_PORT} (zstd)..."
    SEND_PY="import socket,sys,time
for i in range(60):
    try:
        c = socket.create_connection(('${WORKER_SYNC_IP}', ${SYNC_PORT}), timeout=5.0)
        break
    except OSError:
        if i == 59:
            raise
        time.sleep(0.25)
inp = sys.stdin.buffer
for d in iter(lambda: inp.read(4 << 20), b''):
    c.sendall(d)
c.close()"
    ssh "$SYNC_TO" "python3 -c 'import socket,sys; s=socket.create_server((\"${WORKER_SYNC_IP}\",${SYNC_PORT}),reuse_port=True); c,_=s.accept(); s.close(); out=sys.stdout.buffer; [out.write(d) for d in iter(lambda:c.recv(4<<20),b\"\")]; out.flush()' | zstd -d | docker load" &
    RECV_PID=$!
    if [ "$NODE" = "local" ]; then
      docker save "$IMAGE" | zstd -T0 -1 | python3 -c "$SEND_PY"
    else
      ssh "$NODE" "docker save $IMAGE | zstd -T0 -1 | python3 -c $(printf '%q' "$SEND_PY")"
    fi
    wait "$RECV_PID"
  else
    echo "Streaming $IMAGE from $NODE to $SYNC_TO via SSH (zstd)..."
    if [ "$NODE" = "local" ]; then
      docker save "$IMAGE" | zstd -T0 -1 | ssh "$SYNC_TO" "zstd -d | docker load"
    else
      ssh "$NODE" "docker save $IMAGE | zstd -T0 -1" | ssh "$SYNC_TO" "zstd -d | docker load"
    fi
  fi
  echo "Synced $IMAGE to $SYNC_TO"
fi
