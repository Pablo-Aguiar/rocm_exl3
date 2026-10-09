#!/usr/bin/env bash
# Explicit build step; runtime never invokes npm or modifies the EXL3 environment.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
revision=6a1a922d269908a29cbd4b49c27e6a8e7fd10fae
source_checkout="${1:-$HOME/Projetos/llama.cpp}"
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
