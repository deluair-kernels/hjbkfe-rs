#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
shopt -s nullglob
workflows=(.github/workflows/*.yml .github/workflows/*.yaml)
(( ${#workflows[@]} == 0 )) || { echo "Hosted workflows forbidden" >&2; exit 1; }
cargo fmt --all -- --check
cargo clippy --all-targets --locked -- -D warnings
cargo build --release --locked
cargo test --release --locked
clang -std=c11 -D_POSIX_C_SOURCE=200809L -O3 -ffp-contract=off benchmarks/reference.c -o target/reference
uv run --cache-dir target/uv-cache --with scipy python benchmarks/check.py
