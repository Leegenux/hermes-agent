#!/usr/bin/env bash
# One registered patch set, rehearsed before any source changes. Does not restart Hermes.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
HOME_ROOT="$(cd -- "$HERE/.." && pwd)"
# Native Windows Python does not translate MSYS /c/... arguments.
if command -v cygpath >/dev/null 2>&1; then
  HERE="$(cygpath -m "$HERE")"
  HOME_ROOT="$(cygpath -m "$HOME_ROOT")"
fi
ROOT="${HERMES_AGENT_ROOT:-$HOME_ROOT/hermes-agent}"
KIT="$HOME_ROOT/patches/replay-kit"
SOURCE=(--manifest "$KIT/manifest.json")
# Preserve the old optional explicit-patch argument, with the new safety checks.
if [[ $# -gt 0 && "$1" != -* ]]; then
  SOURCE=(--patch "$1")
  shift
fi
exec "${HERMES_PATCH_PYTHON:-python}" "$HERE/reapply_local_patches.py" \
  --root "$ROOT" "${SOURCE[@]}" \
  --workspace "$HOME_ROOT/cache/scratch/local-patch-replay" \
  --report "$KIT/latest-report.json" "$@"
