// Bit-for-bit parity: wasm decisions vs native mi_core decisions.
// Usage: node rust/mi_wasm/tests/parity.mjs [model.json stream.csv] [--ulps N] [--score-abs X] [--strict]
// Defaults to the golden pair, N = 4, X = 1e-12; --strict means ulps 0 and score-abs 0. Integer fields (sample, trial, true_label, label,
// pinned) must match exactly. Features must be within N units in the last
// place; score within X absolute (a score sums 16 features, so 1 ulp feature noise can
// show up as a few ulps of score). Strict mode demands identical bits. Why not always 0: feature extraction calls ln(),
// and the wasm build uses Rust's bundled libm while native uses the platform libm; the two
// differ by 1 ulp on some inputs. The tolerance is far below the documented contract
// (features rel 1e-9, score abs 1e-7 in docs/model-format.md). Needs pkg-node (run build.sh) and the repo .venv with mi_core.
import { readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { createRequire } from "node:module";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const repo = resolve(here, "../../..");
const args = process.argv.slice(2);
let maxUlps = 4;
let scoreAbs = 1e-12;
const take = (flag) => {
  const i = args.indexOf(flag);
  if (i < 0) return undefined;
  const v = Number(args[i + 1]);
  args.splice(i, 2);
  if (!(v >= 0)) throw new Error(`${flag} needs a non-negative number`);
  return v;
};
maxUlps = take("--ulps") ?? maxUlps;
scoreAbs = take("--score-abs") ?? scoreAbs;
const si = args.indexOf("--strict");
if (si >= 0) {
  args.splice(si, 1);
  maxUlps = 0;
  scoreAbs = 0;
}
const modelPath = resolve(args[0] ?? `${repo}/golden/model.json`);
const csvPath = resolve(args[1] ?? `${repo}/golden/stream.csv`);
const { WasmDecoder } = createRequire(import.meta.url)("../pkg-node/mi_wasm.js");

// Same format as Python float.hex for finite values; NaN and inf spelled like Python.
const f64 = new Float64Array(1);
const u64 = new BigUint64Array(f64.buffer);
function hex(x) {
  if (Number.isNaN(x)) return "nan";
  if (x === Infinity) return "inf";
  if (x === -Infinity) return "-inf";
  f64[0] = x;
  const bits = u64[0];
  const sign = bits >> 63n ? "-" : "";
  const exp = Number((bits >> 52n) & 0x7ffn);
  const mant = bits & 0xfffffffffffffn;
  const digits = mant.toString(16).padStart(13, "0");
  const frac = "." + digits;
  if (exp === 0) {
    if (mant === 0n) return `${sign}0x0.0p+0`;
    return `${sign}0x0${frac}p-1022`;
  }
  const e = exp - 1023;
  return `${sign}0x1${frac}p${e >= 0 ? "+" : "-"}${Math.abs(e)}`;
}

// The decision fields that are doubles: score and features. The rest are integers.
function normalize(d) {
  return {
    sample: d.sample,
    trial: d.trial,
    true_label: d.true_label,
    label: d.label,
    score: hex(d.score),
    features: Array.from(d.features, hex),
    pinned: Array.from(d.pinned),
  };
}

// Native side, at test time.
const py = resolve(repo, ".venv/bin/python");
const nativeRaw = execFileSync(py, [resolve(here, "native_decisions.py"), modelPath, csvPath], {
  maxBuffer: 1 << 28,
});
const native = JSON.parse(nativeRaw.toString()).map((d) => ({
  sample: d.sample,
  trial: d.trial,
  true_label: d.true_label,
  label: d.label,
  score: d.score,
  features: d.features,
  pinned: d.pinned,
}));

// Wasm side: parse the CSV (timestamps,8 channels,stim) and push sample by sample.
const lines = readFileSync(csvPath, "utf8").trim().split(/\r?\n/);
lines.shift();
const dec = new WasmDecoder(readFileSync(modelPath, "utf8"));
const wasm = [];
for (const line of lines) {
  const c = line.split(",");
  const out = dec.push(Float64Array.from(c.slice(1, 9), Number), Number(c[9]));
  if (out !== null) wasm.push(normalize(out));
}

// Parse Python float.hex output back to IEEE bits, as an order-preserving integer for ulp distance.
function hexBits(h) {
  if (h === "nan") return null;
  const m = /^(-?)0x([01])\.([0-9a-f]{13})p([+-]\d+)$/.exec(h);
  if (h === "inf" || h === "-inf") return h === "inf" ? 0x7ff0000000000000n : 0xfff0000000000000n;
  if (!m) throw new Error("bad hex float " + h);
  const e = m[2] === "1" ? BigInt(Number(m[4]) + 1023) : 0n;
  const bits = (m[1] ? 1n << 63n : 0n) | (e << 52n) | BigInt("0x" + m[3]);
  return bits;
}
const ordered = (bits) => (bits >> 63n ? -(bits & 0x7fffffffffffffffn) : bits);
// Returns ulp distance, or Infinity if exactly one side is NaN.
function ulps(a, b) {
  if (a === b) return 0n;
  const x = hexBits(a);
  const y = hexBits(b);
  if (x === null || y === null) return x === y ? 0n : Infinity;
  const d = ordered(x) - ordered(y);
  return d < 0n ? -d : d;
}

function hexToNumber(h) {
  const bits = hexBits(h);
  if (bits === null) return NaN;
  const dv = new DataView(new ArrayBuffer(8));
  dv.setBigUint64(0, bits);
  return dv.getFloat64(0);
}

let failures = 0;
let doubles = 0;
let exactDoubles = 0;
let worst = 0n;
let worstScore = 0;
const fail = (msg) => {
  failures++;
  if (failures <= 10) console.error("MISMATCH: " + msg);
};
if (wasm.length !== native.length) fail(`decision count wasm=${wasm.length} native=${native.length}`);
const intKeys = ["sample", "trial", "true_label", "label"];
for (let i = 0; i < Math.min(wasm.length, native.length); i++) {
  const w = wasm[i];
  const n = native[i];
  for (const k of intKeys) if (w[k] !== n[k]) fail(`decision ${i} ${k}: wasm ${w[k]} native ${n[k]}`);
  if (JSON.stringify(w.pinned) !== JSON.stringify(n.pinned)) fail(`decision ${i} pinned differs`);
  if (w.features.length !== n.features.length) fail(`decision ${i} feature count differs`);
  const sd = Math.abs(hexToNumber(w.score) - hexToNumber(n.score));
  doubles++;
  if (w.score === n.score) exactDoubles++;
  if (!(sd <= scoreAbs)) fail(`decision ${i} score: wasm ${w.score} native ${n.score} (abs diff ${sd})`);
  if (sd > worstScore) worstScore = sd;
  const pairs = [];
  w.features.forEach((v, j) => pairs.push([`features[${j}]`, v, n.features[j]]));
  for (const [name, a, b] of pairs) {
    const d = ulps(a, b);
    doubles++;
    if (d === 0n) exactDoubles++;
    else if (d !== Infinity && d > worst) worst = d;
    if (d === Infinity || d > BigInt(maxUlps)) fail(`decision ${i} ${name}: wasm ${a} native ${b} (${d} ulps)`);
  }
}
if (native.length === 0) fail("no native decisions, test is vacuous");
if (failures) {
  console.error(`PARITY FAILED (${failures} mismatches, tolerance ${maxUlps} ulps / score abs ${scoreAbs})`);
  process.exit(1);
}
console.log(
  `PARITY OK: ${native.length} decisions compared (${lines.length} samples); integer fields exact; ` +
    `${exactDoubles}/${doubles} doubles bit-identical; worst feature diff ${worst} ulp (limit ${maxUlps}), ` +
    `worst score diff ${worstScore} (limit ${scoreAbs})`,
);
