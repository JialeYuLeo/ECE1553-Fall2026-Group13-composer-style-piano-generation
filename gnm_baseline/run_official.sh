#!/usr/bin/env bash
set -euo pipefail

# Run the official released GnM Mastery checkpoint and emit a project manifest.
# Usage: bash gnm_baseline/run_official.sh <official-repo> <config.yaml> [out-dir] [pieces-per-composer]
repo="${1:?Pass the cloned official Generality-to-Mastery repository}"
config="${2:?Pass the official checkpoint config}"
out="${3:-generated/gnm_official_mastery}"
pieces="${4:-20}"
root="$(cd "$(dirname "$0")/.." && pwd)"
case "$out" in
  /*) ;;
  *) out="$root/$out" ;;
esac

mkdir -p "$out"
(
  cd "$repo"
  python inference_score.py \
    --configuration="$config" \
    --representation=remi \
    --output_dir="$out" \
    --pieces="$pieces" \
    --all_composer=True
)
python "$root/gnm_baseline/prepare_manifest.py" "$out"
