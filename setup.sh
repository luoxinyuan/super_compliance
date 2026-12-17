#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
install_source() {
  local repo=$1 rev=$2
  if [[ ! -e "$repo" ]]; then
    git clone --no-checkout "https://github.com/HybridRobotics/$repo.git" "$repo"
    git -C "$repo" checkout --detach "$rev"
  fi
  [[ -d "$repo/.git" && $(git -C "$repo" rev-parse HEAD) == "$rev" ]] || {
    echo "Expected $repo at $rev. Existing directory left untouched." >&2
    exit 1
  }
  while IFS= read -r src; do
    local dest=${src#overrides/} path=${src#overrides/$repo/}
    if [[ -e "$dest" ]]; then
      cmp -s "$src" "$dest" && continue
      if ! git -C "$repo" ls-files --error-unmatch -- "$path" >/dev/null 2>&1 || ! git -C "$repo" diff --quiet HEAD -- "$path"; then
        echo "Refusing to overwrite local edits in $dest" >&2
        exit 1
      fi
    fi
    cp "$src" "$dest"
  done < <(find "overrides/$repo/src" -type f -name '*.py')
}
install_source mjlab_research 379c55e88b1dec73f93943e524a879b2ebbf45c5
install_source supermimic 278681ec185fe031a30c63b17cd6ca0eb9102f1b
(cd supermimic && uv sync --frozen)
