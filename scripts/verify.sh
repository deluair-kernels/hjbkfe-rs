#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
shopt -s nullglob
workflows=(.github/workflows/*.yml .github/workflows/*.yaml)
(( ${#workflows[@]} == 0 )) || { echo "Hosted workflows forbidden" >&2; exit 1; }
junk=$(git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.events\.jsonl|\.last\.md|[^/]*\.(log|DONE|dta)|target/.*|__pycache__/.*|\.github/workflows/.*\.ya?ml)$' || true)
[[ -z $junk ]] || { printf 'Unexpected tracked paths\n%s\n' "$junk" >&2; exit 1; }
export RUSTFLAGS="-C target-cpu=native"
export CFLAGS="-std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Werror -O3 -mcpu=native"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cargo fmt --all -- --check
cargo clippy --all-targets --locked -- -D warnings
cargo build --release --locked
cargo test --release --locked
clang $CFLAGS benchmarks/reference.c -o target/reference
python=/tmp/sota-venv/bin/python
[[ -x $python ]] || python=python3
"$python" benchmarks/check.py
