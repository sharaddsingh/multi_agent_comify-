#!/usr/bin/env bash
# Create (or update) the Linux virtualenv for running the project inside WSL.
# Usage (from Windows):  wsl -d Ubuntu -- bash /mnt/d/Multi_agent/scripts/wsl_setup.sh
set -euo pipefail
PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${VENV:-$HOME/.venvs/multi_agent}"

[ -d "$VENV" ] || python3 -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q -r "$PROJECT/requirements.txt"
"$VENV/bin/python" -c 'import langgraph.graph, anthropic; print("langgraph + anthropic import OK, anthropic", anthropic.__version__)'
echo "venv: $VENV"
