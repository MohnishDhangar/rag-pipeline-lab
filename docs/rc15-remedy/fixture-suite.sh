#!/bin/sh
# Use only for the listed local tests with generated synthetic documents.
set -eu
export PYTHONPATH="$(dirname "$0"):$PWD"
python -B -m pytest -p fixture_only -p no:cacheprovider -q --tb=short --junitxml="$1" \
  tests/test_personal_*.py tests/test_qualified_time.py tests/test_scientific_columns.py tests/test_copilot_scope.py tests/test_integrity.py
