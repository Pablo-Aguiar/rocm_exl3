#!/usr/bin/env bash
# Explicit build step; runtime never invokes npm or modifies the EXL3 environment.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
revision=6a1a922d269908a29cbd4b49c27e6a8e7fd10fae
# llama.cpp checkout to take tools/ui from: the first argument, else $LLAMA_CPP_DIR, else ~/llama.cpp
source_checkout="${1:-${LLAMA_CPP_DIR:-$HOME/llama.cpp}}"
# The path must be the top of a git checkout (not a folder inside another repository) that holds the
# pinned revision; anything else gets this hint instead of git's own error
if ! top="$(git -C "$source_checkout" rev-parse --show-toplevel 2>/dev/null)" ||
   [ "$(realpath -- "$top")" != "$(realpath -- "$source_checkout")" ] ||
   ! git -C "$source_checkout" cat-file -e "$revision^{commit}" 2>/dev/null; then
  echo "prepare.sh: $source_checkout is not a llama.cpp checkout with revision $revision;" \
       "pass its path or set LLAMA_CPP_DIR (git -C <checkout> fetch origin $revision if it is older)" >&2
  exit 1
fi
source_checkout="$(realpath -- "$source_checkout")"
git -C "$source_checkout" cat-file -e "$revision^{commit}"
mkdir -p .cache
# Keep a single backup: drop older stagings (previous backups or failed runs, ~700 MB each)
rm -rf .cache/prepare-*
staging="$(mktemp -d "$PWD/.cache/prepare-XXXXXXXX")"
git -C "$source_checkout" archive "$revision" tools/ui LICENSE | tar -x -C "$staging"
(
  cd "$staging/tools/ui"
  npm ci --no-audit --no-fund
)
node adapt.mjs "$staging/tools/ui"
(
  cd "$staging/tools/ui"
  npm run check
  npm run build
)
test -f "$staging/tools/ui/dist/index.html"
# Keep the previous successful build recoverable. Only switch after successful validation.
if [[ -e .cache/ui ]]; then mv .cache/ui "$staging/previous-ui"; fi
mv "$staging/tools/ui" .cache/ui
cp "$staging/LICENSE" LICENSE.llama.cpp
printf '%s\n' "$revision" > .cache/upstream-revision
printf '%s\n' 'Preparação concluída. Inicie com ./run.sh'
