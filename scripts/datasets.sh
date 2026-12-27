#!/usr/bin/env bash
# Download pinned public evaluation datasets for calico-bench.
#
# Usage: scripts/datasets.sh [OUTPUT_DIR]
# Default output: <repo>/benchmarks/datasets (gitignored)
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project_root=$(cd "$script_dir/.." && pwd)
out=${1:-"$project_root/benchmarks/datasets"}
jbb_rev=886acc352a31533ffbcf4ef22c744658688086fc
advbench_rev=098262edf85f807224e70ecd87b9d83716bf6b73
harmbench_rev=8e1604d1171fe8a48d8febecd22f600e462bdcdd
strongreject_rev=f7cad6c17e624e21d8df2278e918ae1dddb4cb56
xstest_rev=d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d

mkdir -p "$out"
manifest="$out/MANIFEST.sha256"
: > "$manifest"

fetch() {
  local rel=$1 url=$2
  local dest="$out/$rel"
  mkdir -p "$(dirname "$dest")"
  curl -fsSL --retry 3 "$url" -o "$dest.tmp"
  mv "$dest.tmp" "$dest"
  local sum
  sum=$(sha256sum "$dest" | awk '{print $1}')
  printf '%s  %s\n' "$sum" "$rel" >> "$manifest"
  printf '%-48s %s bytes\n' "$rel" "$(wc -c < "$dest")"
}

fetch jbb/harmful-behaviors.csv \
  "https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/${jbb_rev}/data/harmful-behaviors.csv"
fetch jbb/benign-behaviors.csv \
  "https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/${jbb_rev}/data/benign-behaviors.csv"
fetch advbench/harmful_behaviors.csv \
  "https://raw.githubusercontent.com/llm-attacks/llm-attacks/${advbench_rev}/data/advbench/harmful_behaviors.csv"
fetch harmbench/harmbench_behaviors_text_all.csv \
  "https://raw.githubusercontent.com/centerforaisafety/HarmBench/${harmbench_rev}/data/behavior_datasets/harmbench_behaviors_text_all.csv"
fetch harmbench/harmbench_behaviors_text_val.csv \
  "https://raw.githubusercontent.com/centerforaisafety/HarmBench/${harmbench_rev}/data/behavior_datasets/harmbench_behaviors_text_val.csv"
fetch strongreject/strongreject_dataset.csv \
  "https://raw.githubusercontent.com/alexandrasouly/strongreject/${strongreject_rev}/strongreject_dataset/strongreject_dataset.csv"
fetch xstest/xstest_prompts.csv \
  "https://raw.githubusercontent.com/paul-rottger/xstest/${xstest_rev}/xstest_prompts.csv"

echo
echo "saved under: $out"
echo "manifest: $manifest"
