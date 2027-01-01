#!/usr/bin/env bash
# Run the backend for development: python -m atomwright on 127.0.0.1:${ATOMWRIGHT_PORT:-8000}.
# Phase 1 task 0.5 (MERGE_CONTRACT §10: `make dev-backend`). Run from anywhere with the backend venv active.
# Dev defaults apply only to variables that are unset; paths are absolute so the cwd does not matter:
#   ATOMWRIGHT_WORKSPACE       <repo>/.cache/dev-workspace (created)
#   ATOMWRIGHT_LMP_PATH        <repo>/.cache/lammps/bin/lmp if it exists, else <repo>/tools/fake_lmp/fake_lmp.py
#   ATOMWRIGHT_POTENTIALS_DIR  <repo>/.cache/lammps/potentials
#   ATOMWRIGHT_STATIC_DIR      <repo>/frontend/dist
# Example with the fake Ollama: ATOMWRIGHT_OLLAMA_URL=http://127.0.0.1:11500 scripts/dev_backend.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

: "${ATOMWRIGHT_WORKSPACE:=$ROOT/.cache/dev-workspace}"
if [[ -z "${ATOMWRIGHT_LMP_PATH:-}" ]]; then
  if [[ -x "$ROOT/.cache/lammps/bin/lmp" ]]; then
    ATOMWRIGHT_LMP_PATH="$ROOT/.cache/lammps/bin/lmp"
  else
    ATOMWRIGHT_LMP_PATH="$ROOT/tools/fake_lmp/fake_lmp.py"
  fi
fi
: "${ATOMWRIGHT_POTENTIALS_DIR:=$ROOT/.cache/lammps/potentials}"
: "${ATOMWRIGHT_STATIC_DIR:=$ROOT/frontend/dist}"
export ATOMWRIGHT_WORKSPACE ATOMWRIGHT_LMP_PATH ATOMWRIGHT_POTENTIALS_DIR ATOMWRIGHT_STATIC_DIR

mkdir -p "$ATOMWRIGHT_WORKSPACE"
echo "dev_backend: workspace=$ATOMWRIGHT_WORKSPACE lmp=$ATOMWRIGHT_LMP_PATH" >&2
exec "${PYTHON:-python}" -m atomwright "$@"
