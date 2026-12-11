#!/bin/bash
set -euo pipefail
pilot_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
exec python3 "$pilot_dir/launch.py" "$@"
