#!/usr/bin/env bash
# Adds a teammate. Run as root on the VM:  gpu-infra-add-user <name> ["<ssh public key>"]
# WARNING: run as root only on the VM you intend to administer. This script creates accounts and edits authorized_keys files.
#
# <name> must be their email address before the @ (for example alice for alice@example.com):
# Cloudflare Access signs SSH certificates for that name, so no key is needed for the browser
# terminal or `cloudflared access ssh`. Pass a key only if they want plain key login as well.
set -euo pipefail
name=${1:?usage: gpu-infra-add-user <name> [ssh-public-key]}
key=${2:-}

id "$name" >/dev/null 2>&1 || useradd --create-home --shell /bin/bash "$name"
usermod -aG team "$name"
getent group docker >/dev/null && usermod -aG docker "$name"

if [ -n "$key" ]; then
  install -d -m 700 -o "$name" -g "$name" "/home/$name/.ssh"
  echo "$key" >>"/home/$name/.ssh/authorized_keys"
  chown "$name:$name" "/home/$name/.ssh/authorized_keys"
  chmod 600 "/home/$name/.ssh/authorized_keys"
fi

mkdir -p "/data/$name" && chown "$name:team" "/data/$name"
echo "added $name (home /home/$name, data /data/$name)"
