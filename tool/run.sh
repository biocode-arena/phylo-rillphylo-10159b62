#!/usr/bin/env bash
set -euo pipefail
tool_dir=$(cd -- "$(dirname -- "$0")" && pwd)
if [[ ! -x "$tool_dir/rillphylo" ]]; then
    bash "$tool_dir/build.sh"
fi
exec "$tool_dir/rillphylo" "$@"
