// Check that the static demo reproduces the Python pipeline: runs space/pipeline.js with
// onnxruntime-web (WebAssembly, as in the browser) on the examples and compares the model input,
// the masks and the 3D Dice with the PyTorch reference written by scripts/export_onnx.py.
//
// Usage (from the repository root; needs Node 22 and `npm install onnxruntime-web` in DEPS):
//   uv run python scripts/export_onnx.py --checkpoint <best.pt> --reference /tmp/reference
//   NODE_PATH=DEPS/node_modules node space/dev/check_pipeline.mjs /tmp/reference
// Exits with code 1 if any value differs.
import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";
import zlib from "node:zlib";

const space = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const reference = process.argv[2];
const require = createRequire(path.join(process.env.NODE_PATH || ".", "noop.js"));
const ort = await import(require.resolve("onnxruntime-web"));
const pipeline = await import(path.join(space, "pipeline.js"));
const read = (...parts) => fs.readFileSync(path.join(...parts));
const meta = JSON.parse(read(space, "model.json"));
const listing = JSON.parse(read(space, "examples", "index.json"));
const expected = JSON.parse(read(reference, "summary.json"));
ort.env.wasm.numThreads = 1;
const session = await ort.InferenceSession.create(read(space, "model.onnx"));

let failed = false;
for (const example of listing) {
  const raw = zlib.gunzipSync(read(space, "examples", example.file));
  const { slices: n, height: h, width: w } = example;
  const size = h * w * 3;
  const slices = Array.from({ length: n }, (_, s) => raw.subarray(s * size, (s + 1) * size));
  const truth = raw.subarray(n * size, n * size + n * h * w);

  const stats = pipeline.imageStats(slices, h, w, meta.head_threshold);
  const input = pipeline.normalise(slices, h, w, stats, meta.clip);
  const python = read(reference, `${example.name}.input.f32`);
  const pyInput = new Float32Array(python.buffer, python.byteOffset, python.length / 4);
  let inputDiff = 0;
  for (let i = 0; i < input.length; i++) inputDiff = Math.max(inputDiff, Math.abs(input[i] - pyInput[i]));

  const pred = await pipeline.predictScan(ort, session, slices, meta);
  const pyPred = read(reference, `${example.name}.pred.u8`);
  let differing = 0;
  for (let i = 0; i < pred.length; i++) differing += pred[i] !== pyPred[i];
  const score = pipeline.dice(pred, truth);
  failed ||= inputDiff > 0 || differing > 0;
  console.log(
    `${example.name}: input max diff ${inputDiff}, mask pixels differing ${differing}, ` +
      `3D Dice ${score.toFixed(4)} (Python ${expected[example.name].dice.toFixed(4)})`,
  );
}
process.exit(failed ? 1 : 0);
