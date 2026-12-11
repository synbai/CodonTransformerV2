#!/usr/bin/env bash
set -euo pipefail

ct2_app="$(cd "$(dirname "$0")" && pwd)"
ct2_root="${CT2_STUDIO_ROOT:-$HOME/ct2-robot}"

if [ -x "$ct2_app/.venv/bin/python" ]; then
  ct2_python="$ct2_app/.venv/bin/python"
elif [ -x "$ct2_root/.venv-ct2-studio/bin/python" ]; then
  ct2_python="$ct2_root/.venv-ct2-studio/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  ct2_python="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
  ct2_python="$(command -v python)"
else
  printf 'Python 3.10 or newer is required. Install Python and run this launcher again.\n' >&2
  exit 1
fi

"$ct2_python" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else "Python 3.10 or newer is required.")'
exec "$ct2_python" -B -u "$ct2_app/app.py" --open-browser "$@"