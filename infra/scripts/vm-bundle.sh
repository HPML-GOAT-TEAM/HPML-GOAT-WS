#!/usr/bin/env bash
# Packs vm/ into one script that `az vm run-command invoke` can run (the VM has no copy of this repo).
#   scripts/vm-bundle.sh > .scratch/vm-setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
echo '#!/usr/bin/env bash'
echo 'set -euo pipefail'
echo 'dir=$(mktemp -d)'
echo "base64 -d <<'B64' | tar -xz -C \"\$dir\""
COPYFILE_DISABLE=1 tar -cz -C vm . | base64
echo 'B64'
echo 'bash "$dir/setup-vm.sh" "$@"'
