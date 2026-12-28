#!/usr/bin/env bash
# Dispatcher for calico-align tools using the project's uv environment.
#
# Usage:
#   scripts/run.sh <command> [args...]
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project_root=$(cd "$script_dir/.." && pwd)
default_gguf_python=${CALICO_GGUF_PYTHON:-/srv/build/llama-cpp-build/arch/src/build/llama.cpp-git/src/llama.cpp-git/gguf-py}

usage() {
  cat <<'EOF'
usage: scripts/run.sh <command> [args...]

commands:
  convert, align      Convert profile.json/safetensors into a native GGUF adapter
  fit                 Fit a rank-1 FlashAlign profile from a stock/edited GGUF pair
  probe               Probe a running server at selected scales
  bench               Run a prompt dataset benchmark against a running server
  capability          Run the local capability-retention suite against a running server
  synthetic           Build a synthetic fixture profile
  scale-test          Exercise scale/cache isolation against llama-server
  sweep               Run the standard sweep helper (profile.yaml output.json)
  python              Run Python inside the project environment

The default gguf-py path can be overridden with CALICO_GGUF_PYTHON.
EOF
}

if [ "$#" -lt 1 ]; then
  usage >&2
  exit 2
fi

command=$1
shift

case "$command" in
  -h | --help | help)
    usage
    exit 0
    ;;
esac

export_gguf_python() {
  if [ -n "$default_gguf_python" ] && [ -d "$default_gguf_python" ]; then
    export PYTHONPATH="$default_gguf_python${PYTHONPATH:+:$PYTHONPATH}"
  fi
}

run_uv() {
  uv run --project "$project_root" "$@"
}

case "$command" in
  convert | align)
    has_gguf_python=false
    for arg in "$@"; do
      case "$arg" in
        --gguf-python | --gguf-python=*)
          has_gguf_python=true
          ;;
      esac
    done
    if [ "$has_gguf_python" = false ] && [ -d "$default_gguf_python" ]; then
      set -- --gguf-python "$default_gguf_python" "$@"
    fi
    export_gguf_python
    run_uv calico-align "$@"
    ;;
  fit)
    export_gguf_python
    run_uv calico-fit-profile "$@"
    ;;
  probe)
    run_uv calico-probe "$@"
    ;;
  bench)
    run_uv calico-bench "$@"
    ;;
  capability)
    run_uv calico-capability "$@"
    ;;
  synthetic)
    export_gguf_python
    run_uv calico-synthetic "$@"
    ;;
  scale-test)
    run_uv calico-scale-test "$@"
    ;;
  sweep)
    exec "$script_dir/sweep.sh" "$@"
    ;;
  python)
    export_gguf_python
    run_uv python "$@"
    ;;
  *)
    echo "unknown command: $command" >&2
    usage >&2
    exit 2
    ;;
esac
