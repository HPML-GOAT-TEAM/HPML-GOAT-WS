#!/usr/bin/env bash
# Run this package on a Colab VM through google-colab-cli (`uv tool install google-colab-cli`).
#
#   ./colab.sh up   NAME GPU [--high-mem]   GPU: CPU T4 L4 G4 A100 H100; allocate a VM, push the code, install requirements, copy the HF token
#   ./colab.sh sync NAME                    push local code again (after edits)
#   ./colab.sh py   NAME MODULE [ARGS...]   run `python -m lowres.MODULE ARGS` in the foreground
#   ./colab.sh bg   NAME JOB MODULE [ARGS]  same, detached; log at /content/logs/JOB.log (survives ssh drops)
#   ./colab.sh tail NAME JOB                show the end of that log and whether the job is still running
#   ./colab.sh sh   NAME 'CMD'              one shell command on the VM (e.g. 'nvidia-smi; free -g; df -h /content')
#   ./colab.sh get  NAME REMOTE LOCAL       download a file
#   ./colab.sh down NAME                    release the VM (do this when done: idle VMs burn compute units)
#
# Remote layout: code in /content/lowres, outputs in /content/out, logs in /content/logs.
set -euo pipefail
cd "$(dirname "$0")"
cmd=${1:?usage: see header}; name=${2:?session name}; shift 2

# The server can take a few seconds to release the previous connection (HTTP 429, exit 255): retry.
cssh() { local rc; for _ in 1 2 3 4 5; do colab ssh --force -s "$name" "$@"; rc=$?; [[ $rc != 255 ]] && return $rc; sleep 15; done; return $rc; }
remote() { cssh -- "$1" </dev/null; }

push() {
  local tgz; tgz=$(mktemp -t lowres).tgz
  COPYFILE_DISABLE=1 tar czf "$tgz" --no-xattrs --exclude .venv --exclude results --exclude __pycache__ --exclude .pytest_cache lowres requirements-colab.txt
  colab upload -s "$name" "$tgz" /content/lowres.tgz >/dev/null
  rm -f "$tgz"
  remote 'mkdir -p /content/lowres /content/out /content/logs && tar xzf /content/lowres.tgz -C /content/lowres && rm /content/lowres.tgz'
}

case $cmd in
  up)
    gpu=${1:?gpu: CPU T4 L4 G4 A100 H100}; shift
    if [[ $gpu == CPU ]]; then colab new -s "$name" "$@"; else colab new -s "$name" --gpu "$gpu" "$@"; fi
    push
    colab install -s "$name" -r requirements-colab.txt
    tok="$HOME/.cache/huggingface/token"   # gated Llama weights; never printed
    if [[ -f $tok ]]; then
      colab upload -s "$name" "$tok" /content/.hf_token >/dev/null
      remote 'mkdir -p ~/.cache/huggingface && mv /content/.hf_token ~/.cache/huggingface/token && chmod 600 ~/.cache/huggingface/token'
    fi
    remote 'nvidia-smi --query-gpu=name,memory.total --format=csv; free -g | head -2; df -h /content | tail -1; python3 --version' ;;
  sync) push ;;
  py)   mod=${1:?module}; shift
        cssh -- bash -c 'cd /content/lowres && exec python3 -m "lowres.$0" "$@"' "$mod" "$@" </dev/null ;;
  bg)   job=${1:?job}; mod=${2:?module}; shift 2
        # colab ssh stays connected while the job lives (and holds the VM's only ssh slot),
        # so drop the local client once the job reports started; the remote job keeps running.
        log=$(mktemp -t colabbg)
        cssh -- bash -c 'cd /content/lowres && setsid nohup python3 -m "lowres.$1" "${@:2}" < /dev/null > "/content/logs/$0.log" 2>&1 & echo "started $0 (pid $!)"' "$job" "$mod" "$@" </dev/null >"$log" 2>&1 &
        pid=$!
        for _ in $(seq 60); do grep -q started "$log" && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
        pkill -P $pid 2>/dev/null; kill $pid 2>/dev/null || true; wait $pid 2>/dev/null || true  # cssh runs in a subshell: stop its colab child too
        cat "$log"; rm -f "$log" ;;
  tail) job=${1:?job}
        cssh -- bash -c 'tail -n 20 "/content/logs/$0.log"; pgrep -f "lowres\." >/dev/null && echo "[running]" || echo "[not running]"' "$job" </dev/null ;;
  sh)   remote "${1:?command}" ;;
  get)  colab download -s "$name" "${1:?remote}" "${2:?local}" ;;
  down) colab stop -s "$name" ;;
  *)    echo "unknown command $cmd" >&2; exit 2 ;;
esac
