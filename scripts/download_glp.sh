#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Download a GLP (GGUF Layer Projection) weightless steering file from Hugging Face
# for Mistral 5 Nano co-serving (same contract as spark-ds41f / vllm.weightless).
#
# Usage:
#   HF_TOKEN=hf_... scripts/download_glp.sh [--dest DIR] [--sync | --sync-to NODE]
#
# Defaults:
#   GLP_REPO=msuiche/NemoChonk-Nano-95B-A7B-Preview-msuiche-steered-GLP
#   GLP_FILE=nemochonk-read-rank3-v3.gguf
#   GLP_DIR=$HOME/models/NemoChonk-Nano-95B-A7B-Preview-msuiche-steered-GLP
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ -f "$ROOT/.env.local" ] && source "$ROOT/.env.local"

GLP_REPO="${GLP_REPO:-msuiche/NemoChonk-Nano-95B-A7B-Preview-msuiche-steered-GLP}"
GLP_FILE="${GLP_FILE:-nemochonk-read-rank3-v3.gguf}"
GLP_DIR="${GLP_DIR:-${HOME}/models/NemoChonk-Nano-95B-A7B-Preview-msuiche-steered-GLP}"
SYNC_TARGET=""

while [ $# -gt 0 ]; do
  case "$1" in
    --dest)
      GLP_DIR="$2"; shift 2 ;;
    --repo)
      GLP_REPO="$2"; shift 2 ;;
    --file)
      GLP_FILE="$2"; shift 2 ;;
    --sync)
      SYNC_TARGET="${WORKER:-}"; shift ;;
    --sync-to)
      SYNC_TARGET="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,14p' "$0"; exit 0 ;;
    *)
      echo "Unknown argument: $1" >&2
      sed -n '2,14p' "$0" >&2
      exit 2 ;;
  esac
done

TOKEN="${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}"
if [ -z "$TOKEN" ] && [ -f "${HOME}/.cache/huggingface/token" ]; then
  TOKEN="$(tr -d '[:space:]' < "${HOME}/.cache/huggingface/token")"
fi

mkdir -p "$GLP_DIR"
DEST_PATH="${GLP_DIR}/${GLP_FILE}"
TMP_PATH="${DEST_PATH}.part"

print_gated_help() {
  cat >&2 <<EOF

Failed to download ${GLP_FILE} from https://huggingface.co/${GLP_REPO} (HTTP $1).
This repository is gated on Hugging Face:
  1. Visit https://huggingface.co/${GLP_REPO} and accept the repository terms.
  2. Export a valid Hugging Face token with read access:
       export HF_TOKEN=hf_...
  3. Re-run:
       scripts/download_glp.sh
EOF
}

URL="https://huggingface.co/${GLP_REPO}/resolve/main/${GLP_FILE}"
echo "Downloading ${GLP_REPO}/${GLP_FILE} -> ${DEST_PATH} ..."

curl_args=(-fSL --retry 3 --retry-delay 2 -o "$TMP_PATH" -w '%{http_code}')
if [ -n "$TOKEN" ]; then
  curl_args+=(-H "Authorization: Bearer ${TOKEN}")
fi

set +e
HTTP_CODE="$(curl "${curl_args[@]}" "$URL")"
CURL_RC=$?
set -e

if [ "$CURL_RC" -ne 0 ] || [ "$HTTP_CODE" != "200" ]; then
  rm -f "$TMP_PATH"
  if [ "$HTTP_CODE" = "401" ] || [ "$HTTP_CODE" = "403" ]; then
    print_gated_help "$HTTP_CODE"
  else
    echo "Download failed (curl_rc=${CURL_RC}, http=${HTTP_CODE}) for ${URL}" >&2
  fi
  exit 1
fi

# Verify GGUF magic header ("GGUF").
MAGIC="$(head -c 4 "$TMP_PATH" 2>/dev/null || true)"
if [ "$MAGIC" != "GGUF" ]; then
  rm -f "$TMP_PATH"
  echo "Downloaded file is not a valid GGUF binary (bad magic header)." >&2
  exit 1
fi

mv -f "$TMP_PATH" "$DEST_PATH"
SHA256="$(sha256sum "$DEST_PATH" | awk '{print $1}')"
SIZE_BYTES="$(stat -c '%s' "$DEST_PATH")"
echo "Saved: ${DEST_PATH} (${SIZE_BYTES} bytes, sha256=${SHA256:0:12})"

if [ -n "$SYNC_TARGET" ]; then
  echo "Syncing to ${SYNC_TARGET}:${DEST_PATH} ..."
  ssh "$SYNC_TARGET" "mkdir -p $(printf '%q' "$GLP_DIR")"
  scp -q "$DEST_PATH" "${SYNC_TARGET}:${DEST_PATH}"
  echo "Synced to ${SYNC_TARGET}."
fi

cat <<EOF

To enable stock + steered co-serving:
  WEIGHTLESS_STEER_PATH="${DEST_PATH}" \\
  WEIGHTLESS_STEER_MODEL="mistralai/NemoChonk-Nano-95B-A7B-Preview-weightless" \\
  scripts/tp2.sh up
EOF
