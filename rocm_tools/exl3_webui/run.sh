#!/usr/bin/env bash
set -euo pipefail
# --tools-root and other relative paths are given from the caller's directory
export EXL3_WEBUI_CALLER_CWD="$PWD"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec node server.mjs "$@"
