#!/usr/bin/env bash
# Build mi_wasm for the browser (pkg-web) and for Node tests (pkg-node).
set -euo pipefail
cd "$(dirname "$0")"
cargo build --release --target wasm32-unknown-unknown
WASM=target/wasm32-unknown-unknown/release/mi_wasm.wasm
rm -rf pkg-node pkg-web
wasm-bindgen --target nodejs --out-dir pkg-node "$WASM"
wasm-bindgen --target web --out-dir pkg-web "$WASM"
echo "built pkg-node and pkg-web"
