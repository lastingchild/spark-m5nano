#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Prepare a headless NVIDIA DGX Spark (GB10 UMA) host for spark-ernie55 TP2 serving.
#
# Reclaims ~1.5+ GiB of host RAM headroom and prevents false-positive memguard kills:
#   1. Switches systemd default target to multi-user.target (stops gdm/gnome-shell, ~0.6 GiB)
#   2. Disables desktop background daemons (dgx-dashboard up to ~850 MiB spike, snapd, cups, fwupd-refresh.timer)
#   3. Sets vm.watermark_boost_factor=0 (prevents up to ~0.87 GiB MemAvailable under-reporting)
#   4. Checks UEFI Display Reserved Memory (0.5 GB -> MemTotal >= 122 GiB) and kernel kho=off
#
# Usage (directly on a Spark node, or piped over SSH):
#   ./scripts/host-prep.sh [check]                 # read-only audit (default)
#   sudo ./scripts/host-prep.sh apply              # apply headless UMA memory tuning
#   sudo ./scripts/host-prep.sh revert             # restore graphical desktop defaults
#   ssh spark-head 'sudo bash -s apply' < scripts/host-prep.sh
set -euo pipefail

ACTION="${1:-check}"
SYSCTL_CONF="/etc/sysctl.d/90-spark-ernie55-uma.conf"

DESKTOP_UNITS=(
  cups.service
  cups.socket
  cups.path
  cups-browsed.service
  snapd.service
  snapd.socket
  snapd.seeded.service
  snapd.snap-repair.timer
  dgx-dashboard.service
  dgx-dashboard-admin.service
  fwupd-refresh.timer
)

need_root() {
  if [ "$(id -u)" -ne 0 ]; then
    echo "error: '$ACTION' requires root (run with sudo)" >&2
    exit 1
  fi
}

unit_exists() {
  local unit="$1"
  systemctl list-unit-files --no-legend "$unit" 2>/dev/null | awk '{print $1}' | grep -qx "$unit"
}

run_check() {
  local mem_kb mem_gib target wbf cmdline kho_state active_desktop=()

  mem_kb="$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)"
  mem_gib="$(awk -v kb="$mem_kb" 'BEGIN {printf "%.2f", kb / 1048576}')"
  target="$(systemctl get-default 2>/dev/null || echo unknown)"
  wbf="$(sysctl -n vm.watermark_boost_factor 2>/dev/null || echo unknown)"
  cmdline="$(cat /proc/cmdline 2>/dev/null || true)"
  if echo "$cmdline" | grep -qw 'kho=off'; then
    kho_state="kho=off (ok)"
  else
    kho_state="missing kho=off (check nvidia-spark-grub-kho on kernel 7.0+)"
  fi

  for u in "${DESKTOP_UNITS[@]}"; do
    if systemctl is-active --quiet "$u" 2>/dev/null; then
      active_desktop+=("$u")
    fi
  done

  echo "Host: $(hostname) | Kernel: $(uname -r)"
  echo "  MemTotal                : ${mem_gib} GiB (${mem_kb} kB)"
  if [ "$mem_kb" -lt 128000000 ]; then
    echo "    WARN: MemTotal < 122 GiB; set UEFI Display Reserved Memory = 0.5 GB (Advanced -> Advanced Menu -> Platform Configuration) or lower GPU_MEM_UTIL to 0.82-0.83."
  fi
  echo "  Boot KHO param          : ${kho_state}"
  echo "  systemd default target  : ${target} (expected: multi-user.target)"
  echo "  display-manager active  : $(systemctl is-active display-manager 2>/dev/null || true)"
  echo "  vm.watermark_boost_factor: ${wbf} (expected: 0)"
  if [ "${#active_desktop[@]}" -eq 0 ]; then
    echo "  Desktop background units: none active (ok)"
  else
    echo "  Desktop background units: active (${active_desktop[*]})"
  fi
}

run_apply() {
  need_root
  echo "Applying headless UMA host tuning on $(hostname)..."

  # 1. Disable GUI (gdm / gnome-shell ~0.6 GiB)
  systemctl set-default multi-user.target
  systemctl stop display-manager >/dev/null 2>&1 || true

  # 2. Disable desktop background services (preserve NetworkManager, ssh, docker)
  for u in "${DESKTOP_UNITS[@]}"; do
    if unit_exists "$u"; then
      systemctl disable --now "$u" >/dev/null 2>&1 || true
    fi
  done
  # Stop currently running fwupd daemon (static unit; starts on demand for fwupdmgr)
  systemctl stop fwupd.service >/dev/null 2>&1 || true

  # 3. Disable watermark boost (prevents up to 0.87 GiB MemAvailable under-reporting)
  printf 'vm.watermark_boost_factor = 0\n' > "$SYSCTL_CONF"
  sysctl -q -w vm.watermark_boost_factor=0

  echo "Done. Current host state:"
  run_check
  echo "Tip: reboot this node (sudo systemctl reboot) so it starts cleanly in multi-user.target with unfragmented UMA memory."
}

run_revert() {
  need_root
  echo "Reverting headless UMA host tuning on $(hostname)..."

  # 1. Restore graphical target
  systemctl set-default graphical.target

  # 2. Re-enable installed desktop services
  for u in "${DESKTOP_UNITS[@]}"; do
    if unit_exists "$u"; then
      systemctl enable --now "$u" >/dev/null 2>&1 || true
    fi
  done

  # 3. Remove watermark boost override and restore Linux default (15000)
  rm -f "$SYSCTL_CONF"
  sysctl -q -w vm.watermark_boost_factor=15000 || true

  systemctl start display-manager >/dev/null 2>&1 || true
  echo "Reverted. Current host state:"
  run_check
}

case "$ACTION" in
  check|--check)   run_check ;;
  apply|--apply)   run_apply ;;
  revert|--revert) run_revert ;;
  -h|--help)
    sed -n '2,15p' "$0"
    ;;
  *)
    echo "usage: $0 [check|apply|revert]" >&2
    exit 2
    ;;
esac
