# The decoder in the browser (WebAssembly)

`rust/mi_wasm` compiles the unchanged Rust core (`rust/mi_core`) to WebAssembly, so a web page can decode EEG live in the visitor's browser. It is a thin wrapper: `mi_core` is not modified, and every decision comes from the same code that the native tests check.

## Build

    rustup target add wasm32-unknown-unknown
    cargo install wasm-bindgen-cli --version 0.2.130 --locked   # must match the crate's pinned wasm-bindgen
    bash rust/mi_wasm/build.sh                                   # writes pkg-web (browsers) and pkg-node (tests)

The JavaScript interface:
- `new WasmDecoder(modelJson)`, then `push(sample, stim)` for each sample (8 channel values and the stim code). It returns `null`, or a decision `{sample, trial, true_label, label, score, features, pinned}`.
- `decode_run(modelJson, samples, stim)` decodes a whole recording inside WebAssembly (`samples` as 8 interleaved `Int16` values per sample) and returns the number of decisions. A page uses it to time the decoder without per-sample JavaScript in the loop; the portfolio times a batch of back-to-back runs (at least 30 ms, best of three) so a coarse browser clock cannot inflate the figure, and shows it without a native comparison, since the native benchmarks time a different loop.

## The parity guarantee

`rust/mi_wasm/tests/parity.mjs` decodes a recording with the WebAssembly build (through Node) and with native `mi_core` (through its Python binding), then compares every decision:
- `sample`, `trial`, `true_label`, `label` and `pinned` must be exactly equal;
- features must be within 4 units in the last place, and scores within 1e-12.

    node rust/mi_wasm/tests/parity.mjs                          # the synthetic golden stream
    node rust/mi_wasm/tests/parity.mjs MODEL.json RECORDING.csv   # any model and recording
    node rust/mi_wasm/tests/parity.mjs --strict                  # demand every double bit for bit

**Why not bit for bit.** The features call the natural logarithm. A native build uses the platform's maths library; WebAssembly has none, so Rust brings its own, and the two can differ by one unit in the last place. On the golden stream 128 of 136 doubles are bit-identical and the rest differ by 1 unit; on a real public recording (EEGMMIDB person 56, run 12) it is 245 of 255. Every decision, label and trial matches. That is far inside the contract's own tolerances (docs/model-format.md: features 1e-9 relative, scores 1e-7). Rust and C++ stay bit-identical to each other natively, where both use the same maths library.

CI runs both checks on every push: the golden stream, and a model trained on public EEGMMIDB person 1 (runs 4 and 8) decoding run 12.

## The live demo

The portfolio site plays EEGMMIDB person 56's run 12 through this build. The model never saw run 12, but it was trained on runs 4 and 8 from the same sitting, so this is an unseen run, not an unseen day. `python -m mi_ref.demo_export` picks that person (see `docs/demo-selection.txt` for how) and writes the browser files: `model.json`, `run.bin` (int16 samples), `stim.bin` and `meta.json`. The data comes from PhysioNet EEGMMIDB (Open Data Commons Attribution v1.0) and is never committed to this repository.
