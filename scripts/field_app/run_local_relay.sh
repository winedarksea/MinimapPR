#!/usr/bin/env bash
# Run the Field Mode relay Worker on this laptop for the phone bench (plan
# appendix "Local relay"): wrangler dev bound to every interface so phones on
# the same Wi-Fi can reach it, state persisted under
# field-relay-worker/.wrangler/relay-bench (already gitignored, unlike the
# plan's .relay-bench) so a restart resumes the same D1/Durable Object state
# (verification 4.3 "a relay restart resumes").
#
# Prints the URL the phones should use (launch extra relay_url, or the
# Settings relay address). Never deploys anything.
#
# Usage: scripts/field_app/run_local_relay.sh [--port 8787] [--interface en0]
#   RELAY_LAN_IP=192.168.1.20 overrides LAN address detection.
#   RELAY_MAXIMUM_INBOUND_MESSAGES overrides the per-session message cap
#   (default 1000000: clock probes cost ~3,600 messages per joiner-hour and
#   the deployed default of 100000 would cut a long bench session).
set -euo pipefail

port=8787
interface=en0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --port) port="$2"; shift 2 ;;
    --interface) interface="$2"; shift 2 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

here="$(cd "$(dirname "$0")" && pwd)"
worker_directory="$(cd "$here/../../field-relay-worker" && pwd)"
persist_directory=".wrangler/relay-bench"
maximum_inbound_messages="${RELAY_MAXIMUM_INBOUND_MESSAGES:-1000000}"

lan_ip="${RELAY_LAN_IP:-}"
if [[ -z "$lan_ip" ]] && command -v ipconfig >/dev/null 2>&1; then
  lan_ip="$(ipconfig getifaddr "$interface" 2>/dev/null || true)"
fi
if [[ -z "$lan_ip" ]]; then
  echo "could not detect the LAN address of $interface; pass --interface or set RELAY_LAN_IP" >&2
  exit 1
fi

command -v npx >/dev/null 2>&1 || { echo "npx not found: install Node.js" >&2; exit 1; }
cd "$worker_directory"
if [[ ! -d node_modules ]]; then
  echo "== npm install (first run)"
  npm install
fi

echo "== applying D1 migrations (local, $persist_directory)"
npx wrangler d1 migrations apply JOIN_CODES_DB --local --persist-to "$persist_directory"

relay_url="http://$lan_ip:$port"
echo
echo "=================================================================="
echo " Phones use relay_url: $relay_url"
echo " Health check:         curl $relay_url/v1/health"
echo " Relay e2e:            scripts/field_app/relay_session_e2e.py --relay-url $relay_url --all-joiners"
echo "=================================================================="
echo

WRANGLER_SEND_METRICS=false exec npx wrangler dev --local --ip 0.0.0.0 --port "$port" \
  --persist-to "$persist_directory" --var "SESSION_MAXIMUM_INBOUND_MESSAGES:$maximum_inbound_messages"
