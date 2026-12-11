#!/usr/bin/env bash
set -euo pipefail
ct2_app="$(cd "$(dirname "$0")" && pwd)"
exec bash "$ct2_app/launch.sh" "$@"