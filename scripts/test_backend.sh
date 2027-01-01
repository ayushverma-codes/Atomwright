#!/usr/bin/env bash
# Run Jiban's backend test suites: backend/tests/{unit,integration,contract,summary}.
# Phase 1 task 0.5 (MERGE_CONTRACT §10: `make test-backend`). Extra arguments go to pytest, e.g.
#   scripts/test_backend.sh -q
#   scripts/test_backend.sh -k extraction_dataset --live-ollama
# A suite folder that does not exist yet is skipped with a note on stderr.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

suites=()
for name in unit integration contract summary; do
  if [[ -d "backend/tests/$name" ]]; then
    suites+=("backend/tests/$name")
  else
    echo "test_backend: backend/tests/$name does not exist yet, skipped" >&2
  fi
done

exec "${PYTHON:-python}" -m pytest "${suites[@]}" "$@"
