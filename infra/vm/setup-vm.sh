#!/usr/bin/env bash
# One-time setup of the GPU VM. Runs as root, e.g. through `az vm run-command invoke`.
#
#   setup-vm.sh <GPU_INFRA_URL> <HEARTBEAT_TOKEN> <TUNNEL_TOKEN> "<ACCESS_SSH_CA_PUBLIC_KEY>"
#
# Does:
#   - formats and mounts the managed data disk at /data (kept when the VM is deallocated)
#   - mounts the local NVMe drives as one RAID0 at /scratch on every boot (wiped on deallocate)
#   - installs cloudflared as a service, connected to the "gpu-infra" tunnel
#   - trusts Cloudflare Access short-lived SSH certificates (username = email before the @)
#   - installs the 5-minute GPU/login reporter
#   - creates the "team" group used by add-user.sh
#
# =====================================================================
# WARNING: THIS SCRIPT RUNS AS ROOT AND FORMATS DISKS.
# It formats the managed data disk at LUN 0 if that disk has no
# filesystem yet. It rebuilds /scratch from the local NVMe drives
# and formatting those drives erases their previous contents.
# It also edits /etc/fstab and the SSH server configuration and
# installs systemd services. Run it only on a dedicated GPU VM
# that you intend to set up. Back up anything you need first.
# =====================================================================
set -euo pipefail
GPU_INFRA_URL=$1 HEARTBEAT_TOKEN=$2 TUNNEL_TOKEN=$3 SSH_CA=${4:-}
HERE=$(cd "$(dirname "$0")" && pwd)

echo "== team group"
getent group team >/dev/null || groupadd team

echo "== /data (managed data disk at LUN 0)"
DISK=/dev/disk/azure/scsi1/lun0
if [ -e "$DISK" ]; then
  DEV=$(readlink -f "$DISK")
  blkid "$DEV" >/dev/null 2>&1 || mkfs.ext4 -q -L gpu-infra-data "$DEV"
  mkdir -p /data
  grep -q "LABEL=gpu-infra-data" /etc/fstab || echo "LABEL=gpu-infra-data /data ext4 defaults,nofail 0 2" >>/etc/fstab
  mountpoint -q /data || mount /data
  chgrp team /data && chmod 2775 /data
else
  echo "no data disk at $DISK; skipping"
fi

echo "== /scratch (local NVMe, rebuilt every boot)"
install -m 755 "$HERE/gpu-infra-scratch" /usr/local/sbin/gpu-infra-scratch
install -m 644 "$HERE/gpu-infra-scratch.service" /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now gpu-infra-scratch.service || echo "scratch setup failed; see journalctl -u gpu-infra-scratch"

echo "== cloudflared"
if ! command -v cloudflared >/dev/null; then
  mkdir -p --mode=0755 /usr/share/keyrings
  curl -fsSL https://pkg.cloudflare.com/cloudflare-main.gpg -o /usr/share/keyrings/cloudflare-main.gpg
  echo "deb [signed-by=/usr/share/keyrings/cloudflare-main.gpg] https://pkg.cloudflare.com/cloudflared any main" \
    >/etc/apt/sources.list.d/cloudflared.list
  apt-get update -q && apt-get install -yq cloudflared
fi
systemctl is-enabled cloudflared >/dev/null 2>&1 || cloudflared service install "$TUNNEL_TOKEN"

echo "== ssh: trust Cloudflare Access certificates"
if [ -n "$SSH_CA" ]; then
  echo "$SSH_CA" >/etc/ssh/gpu-infra-access-ca.pub
  cat >/etc/ssh/sshd_config.d/50-gpu-infra.conf <<'EOF'
PubkeyAuthentication yes
TrustedUserCAKeys /etc/ssh/gpu-infra-access-ca.pub
PasswordAuthentication no
EOF
  systemctl reload ssh || systemctl reload sshd
fi

echo "== reporter"
install -m 755 "$HERE/gpu-infra-report" /usr/local/bin/gpu-infra-report
install -m 755 "$HERE/add-user.sh" /usr/local/sbin/gpu-infra-add-user
install -m 644 "$HERE/gpu-infra-report.service" "$HERE/gpu-infra-report.timer" /etc/systemd/system/
umask 077
printf 'GPU_INFRA_URL=%s\nGPU_INFRA_TOKEN=%s\n' "$GPU_INFRA_URL" "$HEARTBEAT_TOKEN" >/etc/gpu-infra.env
systemctl daemon-reload
systemctl enable --now gpu-infra-report.timer
systemctl start gpu-infra-report.service && journalctl -u gpu-infra-report -n 3 --no-pager

echo "== done"
