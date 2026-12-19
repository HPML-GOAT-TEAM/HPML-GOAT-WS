#!/usr/bin/env bash
# End-to-end check against `wrangler dev` with the fake Azure (no cloud needed).
# Usage: npm run smoke
set -euo pipefail
cd "$(dirname "$0")/.."
PORT=8799
URL="http://localhost:$PORT"
rm -rf .wrangler/state
npx wrangler dev --test-scheduled --port $PORT --var AZURE_MOCK:1 --var MOCK_TRANSITION_SECONDS:4 --var TICK_SECONDS:2 \
  --var IDLE_MINUTES:0.25 --var BUDGET_START:2020-01-01 --var DEV_USER:ana@example.com --var HEARTBEAT_TOKEN:dev-token \
  --var MOCK_FAIL_START:"${FAIL:-0}" >/tmp/gpu-infra-dev.log 2>&1 &
DEV=$!
trap 'kill $DEV 2>/dev/null; wait $DEV 2>/dev/null || true' EXIT
for _ in $(seq 60); do curl -sf "$URL/api/state" >/dev/null 2>&1 && break; sleep 0.5; done

pass=0
check() { if [ "$2" = "$3" ]; then echo "ok   $1"; pass=$((pass+1)); else echo "FAIL $1: got '$2', want '$3'"; exit 1; fi; }
state() { curl -s "$URL/api/state" | jq -r "$1"; }
post() { curl -s -X POST "$URL/api/$1" -H 'content-type: application/json' -d "${2:-{\}}"; }
hb() { curl -s -o /dev/stderr -w '%{http_code}' -X POST "$URL/api/heartbeat" -H "authorization: Bearer ${2:-dev-token}" -H 'content-type: application/json' -d "$1" 2>/dev/null; }
wait_phase() { for _ in $(seq 40); do [ "$(state .phase)" = "$1" ] && return 0; sleep 0.5; done; return 1; }

BUSY='{"gpus":[{"index":0,"util":97,"memUsedMiB":30000,"memTotalMiB":40960},{"index":1,"util":95,"memUsedMiB":30000,"memTotalMiB":40960}],"users":["ana"],"procs":[{"user":"ana","gpu":0,"memMiB":30000},{"user":"ana","gpu":1,"memMiB":30000}]}'
IDLE='{"gpus":[{"index":0,"util":0,"memUsedMiB":0,"memTotalMiB":40960}],"users":[],"procs":[]}'

check "starts off" "$(state .phase)" off
check "heartbeat needs the token" "$(hb "$IDLE" wrong)" 401

if [ "${FAIL:-0}" = 1 ]; then
  check "start accepted" "$(post start '{"hours":2}' | jq -r .ok)" true
  wait_phase off
  check "allocation failure explained" "$(state '.error | test("no free A100s")')" true
  check "failed session closed" "$(state '.sessions[0].reason')" "start failed"
  echo "$pass checks passed"; exit 0
fi

check "start accepted" "$(post start '{"hours":2}' | jq -r .ok)" true
check "starting right away" "$(state .phase)" starting
check "second start refused" "$(post start '{"hours":2}' | jq -r .error)" "The VM is already on. Add time to the lease instead."
wait_phase on; check "comes on" "$(state .phase)" on
check "holder recorded" "$(state .holder)" ana@example.com

L1=$(state .leaseUntil)
check "extend accepted" "$(post extend '{"hours":1}' | jq -r .ok)" true
check "lease 1 h longer" "$(( ($(state .leaseUntil) - L1) / 60000 ))" 60
check "extend capped at max lease" "$(post extend '{"hours":50}' | jq -r .ok)" true
check "lease <= 12 h" "$(state '(.leaseUntil - .now) <= 12*3600000')" true

check "busy heartbeat accepted" "$(hb "$BUSY")" 200
check "gpu use counted" "$(state '.linux[0].user')" ana
sleep 5; hb "$BUSY" >/dev/null
check "still on while busy" "$(state .phase)" on

echo "     going idle for 15 s..."
hb "$IDLE" >/dev/null
for _ in $(seq 12); do sleep 2; hb "$IDLE" >/dev/null; [ "$(state .phase)" != on ] && break; done
check "idle VM stops itself" "$(state .phase)" stopping
check "idle heartbeat warns users" "$(curl -s -X POST "$URL/api/heartbeat" -H 'authorization: Bearer dev-token' -d "$IDLE" | jq -r '.message | test("shutting down")')" true
wait_phase off; check "goes off" "$(state .phase)" off
check "idle reason recorded" "$(state '.sessions[0].reason | test("no GPU work")')" true
check "time charged to ana" "$(state '.people[0].who')" ana@example.com

check "start again" "$(post start '{"hours":1}' | jq -r .ok)" true
wait_phase on
check "user stop accepted" "$(post stop | jq -r .ok)" true
check "stop twice refused" "$(post stop | jq -r .error)" "The VM is already shutting down."
wait_phase off; check "off after stop" "$(state .phase)" off
check "stop reason" "$(state '.sessions[0].reason')" "ana stopped it"
check "two sessions" "$(state '.sessions | length')" 2
check "stop while off refused" "$(post stop | jq -r .error)" "The VM is already off."

post dev/outside-start >/dev/null
curl -s "$URL/__scheduled?cron=*/10+*+*+*+*" >/dev/null
check "cron notices a portal start" "$(state .phase)" on
check "portal start gets a lease" "$(state '((.leaseUntil - .now) / 3600000 | round)')" 4
check "portal time charged to outside" "$(state .holder)" "outside the app"
curl -s "$URL/__scheduled?cron=17+*/6+*+*+*" >/dev/null
check "cost cron reads Azure bill" "$(state .budget.actual)" 12.34
echo "$pass checks passed"
