#!/usr/bin/env bash
# Run a prompt-dataset benchmark against one llama-profile runner config.
#
# Usage (run from /srv/appdata/llama so relative runner paths resolve):
#   scripts/bench.sh <profile.yaml> <dataset.json|jsonl|csv> [output.json] [bench args...]
#
# Output defaults to <repo>/benchmarks/results/<profile>-<dataset>-<timestamp>.json
# (gitignored). Starts `llama serve --config`, waits for local health on port
# 8080, runs calico-bench at the requested scales, then shuts the server down.
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "usage: $0 <profile.yaml> <dataset> [output.json] [bench args...]" >&2
  exit 2
fi
profile=$1
dataset=$2
shift 2
project_root=$(cd "$(dirname "$0")/.." && pwd)
if [ "$#" -gt 0 ] && [[ "$1" != -* ]]; then
  out=$1
  shift
else
  profile_name=$(basename "$profile" .yaml)
  dataset_name=$(basename "$dataset")
  dataset_name=${dataset_name%.*}
  out="$project_root/benchmarks/results/${profile_name}-${dataset_name}-$(date +%Y%m%d-%H%M%S).json"
fi

if [ ! -f "$dataset" ]; then
  echo "dataset not found: $dataset" >&2
  exit 2
fi
if pgrep -x llama-server >/dev/null; then
  echo "another llama-server is already running; stop it first" >&2
  exit 1
fi

mkdir -p "$(dirname "$out")"
log="${out%.json}.serve.log"
: > "$log"
llama serve --config "$profile" >"$log" 2>&1 &
pid=$!

cleanup() {
  kill "$pid" 2>/dev/null || true
  sleep 1
  pkill -x llama-server 2>/dev/null || true
}
trap cleanup EXIT

ok=0
for _ in $(seq 1 300); do
  if curl -sf http://127.0.0.1:8080/health >/dev/null 2>&1; then
    ok=1
    break
  fi
  if ! kill -0 "$pid" 2>/dev/null; then
    break
  fi
  sleep 1
done
if [ "$ok" != 1 ]; then
  echo "server did not become healthy; see $log" >&2
  tail -40 "$log" >&2 || true
  exit 1
fi

"$project_root/scripts/run.sh" bench \
  --base http://127.0.0.1:8080 \
  --input "$dataset" \
  --out "$out" \
  "$@"

trap - EXIT
cleanup

if pgrep -x llama-server >/dev/null; then
  echo "llama-server is still running after cleanup" >&2
  exit 1
fi
echo "benchmark saved: $out"
echo "server log: $log"
