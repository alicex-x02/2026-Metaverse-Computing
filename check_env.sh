#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source scripts/find_conda.sh
if ! conda_exe=$(find_conda); then
    printf 'Linux Conda not found. Run bash setup.sh in WSL first.\n' >&2
    exit 1
fi

require_key=false
case "${1:-}" in
    "") ;;
    --require-key) require_key=true ;;
    *) printf 'Usage: bash check_env.sh [--require-key]\n' >&2; exit 2 ;;
esac
if (( $# > 1 )); then
    printf 'Usage: bash check_env.sh [--require-key]\n' >&2
    exit 2
fi

run=("$conda_exe" run --no-capture-output --name reality2craft)
"${run[@]}" python --version
"${run[@]}" python -m pip check
"${run[@]}" ruff --version
"${run[@]}" python -m pytest -q
"${run[@]}" python -m src.minecraft.mock_world
key_status=$("${run[@]}" python -c '
import os
from pathlib import Path
from dotenv import dotenv_values

env_key = os.getenv("OPENAI_API_KEY", "").strip()
file_key = (dotenv_values(Path(".env"), interpolate=False).get("OPENAI_API_KEY") or "").strip()
print("configured" if env_key or file_key else "missing")
')
printf 'OPENAI_API_KEY: %s\n' "$key_status"
if [[ "$require_key" == true && "$key_status" == missing ]]; then
    exit 1
fi
