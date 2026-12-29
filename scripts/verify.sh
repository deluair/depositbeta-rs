#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[verify] 1/4 Checking zero .github/workflows files exist..."
if [ -d ".github/workflows" ] && [ -n "$(find .github/workflows -type f 2>/dev/null)" ]; then
  echo "ERROR: .github/workflows files are forbidden (local CI only)." >&2
  exit 1
fi
if [ -d ".github" ] && [ -n "$(find .github -name '*.yml' -o -name '*.yaml' 2>/dev/null)" ]; then
  echo "ERROR: GitHub Actions YAML files are forbidden (local CI only)." >&2
  exit 1
fi

echo "[verify] 2/4 Checking cargo fmt..."
cargo fmt --all -- --check

echo "[verify] 3/4 Running cargo clippy (-D warnings)..."
cargo clippy --workspace --all-targets -- -D warnings

echo "[verify] 4/4 Running cargo test --workspace --release..."
cargo test --workspace --release

echo "[verify] ALL CHECKS PASSED."
