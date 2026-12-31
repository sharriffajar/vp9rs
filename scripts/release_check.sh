#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== 1/7 Clean git tree check ==="
if [[ -n "$(git status --porcelain)" ]]; then
  echo "ERROR: working tree is not clean. Commit or stash changes before release." >&2
  git status --short >&2
  exit 1
fi

echo "=== 2/7 Format check ==="
cargo fmt --all -- --check

echo "=== 3/7 Clippy (-D warnings) ==="
cargo clippy --locked --workspace --all-targets -- -D warnings

echo "=== 4/7 Docs ==="
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --workspace

echo "=== 5/7 Full workspace tests (debug) ==="
cargo test --locked --workspace

echo "=== 6/7 Full workspace tests (release) ==="
cargo test --locked --workspace --release

echo "=== 7/7 WASM build ==="
cargo build --locked -p vp9rs-web --target wasm32-unknown-unknown --release

echo "=== ALL RELEASE GATES PASSED (safe to bump/tag/publish) ==="
