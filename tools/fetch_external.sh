#!/usr/bin/env bash
# Clone the third-party models listed in tools/external_manifest.tsv into
# $HPC_PFC_EXTERNAL (default ~/Dev/external).
#
#   tools/fetch_external.sh          clone missing models at the pinned commit
#   tools/fetch_external.sh --check  report status, change nothing
#
# Existing clones are never modified: they may be shared with other projects,
# so a commit mismatch or local changes are reported, not "fixed".
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
manifest="$here/external_manifest.tsv"
dest="${HPC_PFC_EXTERNAL:-$HOME/Dev/external}"
check=0
[ "${1:-}" = "--check" ] && check=1

echo "external dir: $dest"
[ "$check" -eq 0 ] && mkdir -p "$dest"

while IFS=$'\t' read -r name url commit; do
  case "$name" in ''|'#'*) continue ;; esac
  dir="$dest/$name"
  if [ -d "$dir/.git" ]; then
    head=$(git -C "$dir" rev-parse HEAD)
    case "$head" in
      "$commit"*) state="ok at ${commit}" ;;
      *) state="DIFFERENT COMMIT: at ${head:0:7}, manifest pins ${commit}" ;;
    esac
    if [ -n "$(git -C "$dir" status --porcelain --untracked-files=no)" ]; then
      state="$state; LOCAL CHANGES"
    fi
    echo "  $name: $state"
  elif [ "$check" -eq 1 ]; then
    echo "  $name: missing"
  else
    echo "  $name: cloning $url"
    git clone -q "$url" "$dir"
    git -C "$dir" checkout -q "$commit"
    echo "  $name: cloned at ${commit} (detached HEAD)"
  fi
done < "$manifest"
