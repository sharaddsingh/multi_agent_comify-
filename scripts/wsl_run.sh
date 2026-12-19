#!/usr/bin/env bash
# Run a command from the project root inside the WSL virtualenv.
# Examples (from Windows):
#   wsl -d Ubuntu -- bash /mnt/d/Multi_agent/scripts/wsl_run.sh pytest
#   wsl -d Ubuntu -- bash /mnt/d/Multi_agent/scripts/wsl_run.sh python -m app.cli examples/email_outreach.json
#   wsl -d Ubuntu -- bash /mnt/d/Multi_agent/scripts/wsl_run.sh uvicorn app.api:app --host 127.0.0.1 --port 8001
set -euo pipefail
PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${VENV:-$HOME/.venvs/multi_agent}"
cd "$PROJECT"
export PATH="$VENV/bin:$PATH"
# Keep the WSL database separate from the Windows one.
export DB_PATH="${DB_PATH:-$PROJECT/data/pipeline_wsl.db}"
# Keep the project folder free of __pycache__ folders.
export PYTHONDONTWRITEBYTECODE=1
exec "$@"
