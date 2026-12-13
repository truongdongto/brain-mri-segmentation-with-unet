// Static demo: loads model.onnx with ONNX Runtime Web and segments a scan in the browser.
// The computations are in pipeline.js; this file handles files, buttons and drawing.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.all.min.mjs";
import { dice, measure, overlayRGBA, predictScan, sliceNumber, splitScanFiles } from "./pipeline.js";

const $ = (id) => document.getElementById(id);
const setStatus = (text) => {
  $("status").textContent = text;
};

let meta = null;
let session = null;
let current = null; // {slices, truth (Uint8Array or null), pred, size, n}

// ---------- model ----------

async function download(url, label) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not download ${url} (${response.status})`);
  const total = Number(response.headers.get("content-length")) || 0;
  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    const amount = total ? `${Math.round((100 * received) / total)}%` : `${Math.round(received / 1e6)} MB`;
    setStatus(`${label} ${amount}`);
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.length;
  }
  return bytes;
}

/**
 * The model bytes, from the browser's Cache Storage when a previous visit saved them: the 98 MB
 * download then happens once. The cache key names the run, so a new model replaces the old one.
 */
async function loadModelBytes() {
  const key = `model.onnx?run=${encodeURIComponent(meta.source)}`;
  const cache = "caches" in self ? await caches.open("brainseg-model").catch(() => null) : null;
  const hit = cache && (await cache.match(key));
  if (hit) {
    setStatus("Loading model from the browser cache…");
    return new Uint8Array(await hit.arrayBuffer());
  }
  setStatus("Loading model (98 MB, once)…");
  const bytes = await download("model.onnx", "Loading model (98 MB, once)…");
  if (cache) {
    for (const old of await cache.keys()) await cache.delete(old); // drop earlier models
    await cache.put(key, new Response(bytes)).catch(() => {}); // e.g. storage quota: skip caching
  }
  return bytes;
}

async function loadModel() {
  setStatus("Loading model…");
  const response = await fetch("model.json");
  if (!response.ok) throw new Error(`model.json returned ${response.status}`);
  meta = await response.json();
  const model = await loadModelBytes();
  const forced = new URLSearchParams(location.search).get("backend");
  const providers = forced ? [forced] : navigator.gpu ? ["webgpu", "wasm"] : ["wasm"];
  setStatus("Preparing model…");
  session = await ort.InferenceSession.create(model, { executionProviders: providers });
  setStatus("Ready.");
  $("run-example").disabled = false;
  $("run-upload").disabled = false;
}

// ---------- inputs ----------

async function loadExamples() {
  const listing = await (await fetch("examples/index.json")).json();
  const select = $("example");
  for (const example of listing) {
    const option = document.createElement("option");
    option.value = JSON.stringify(example);
    option.textContent = `${example.name} · ${example.description}`;
    select.append(option);
  }
}

async function readExample(example) {
  setStatus("Loading example…");
  const response = await fetch(`examples/${example.file}`);
  if (!response.ok) throw new Error(`Could not download the example (${response.status})`);
  let bytes = new Uint8Array(await response.arrayBuffer());
  // Decompress unless the server already did (Content-Encoding: gzip): gzip starts with 1f 8b
  if (bytes[0] === 0x1f && bytes[1] === 0x8b) {
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    bytes = new Uint8Array(await new Response(stream).arrayBuffer());
  }
  const { slices: n, height, width } = example;
  const size = height * width * 3;
  const slices = Array.from({ length: n }, (_, s) => bytes.subarray(s * size, (s + 1) * size));
  const truth = bytes.subarray(n * size, n * size + n * height * width);
  return { slices, truth, size: height };
}

/** Decode an image file to {rgba, width, height}: TIFF with UTIF, PNG and JPEG natively. */
async function decode(file) {
  if (/\.tiff?$/i.test(file.name)) {
    const buffer = await file.arrayBuffer();
    const ifd = UTIF.decode(buffer)[0];
    UTIF.decodeImage(buffer, ifd);
    return { rgba: new Uint8ClampedArray(UTIF.toRGBA8(ifd)), width: ifd.width, height: ifd.height };
  }
  const bitmap = await createImageBitmap(file, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const context = canvas.getContext("2d");
  context.drawImage(bitmap, 0, 0);
  return { rgba: context.getImageData(0, 0, bitmap.width, bitmap.height).data, width: bitmap.width, height: bitmap.height };
}

/** RGBA of any size to an RGB Uint8Array of size x size (resampled by the browser if needed). */
function toRGB({ rgba, width, height }, size, smooth) {
  let data = rgba;
  if (width !== size || height !== size) {
    const source = new OffscreenCanvas(width, height);
    source.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0);
    const target = new OffscreenCanvas(size, size);
    const context = target.getContext("2d");
    context.imageSmoothingEnabled = smooth;
    context.drawImage(source, 0, 0, size, size);
    data = context.getImageData(0, 0, size, size).data;
  }
  const rgb = new Uint8Array(size * size * 3);
  for (let i = 0; i < size * size; i++) {
    rgb[3 * i] = data[4 * i];
    rgb[3 * i + 1] = data[4 * i + 1];
    rgb[3 * i + 2] = data[4 * i + 2];
  }
  return rgb;
}

async function readUpload(files) {
  const { images, masks } = splitScanFiles(files);
  if (!images.length) throw new Error("Upload at least one slice image.");
  const size = meta.image_size;
  const slices = [];
  let resized = false;
  for (const [k, file] of images.entries()) {
    setStatus(`Reading ${k + 1}/${images.length}…`);
    const image = await decode(file);
    resized ||= image.width !== size || image.height !== size;
    slices.push(toRGB(image, size, true));
  }
  let truth = null;
  const numbers = images.map((file) => sliceNumber(file.name));
  if (masks.size && numbers.every((number) => masks.has(number))) {
    truth = new Uint8Array(images.length * size * size);
    for (const [k, number] of numbers.entries()) {
      const rgb = toRGB(await decode(masks.get(number)), size, false);
      for (let i = 0; i < size * size; i++) {
        truth[k * size * size + i] = rgb[3 * i] || rgb[3 * i + 1] || rgb[3 * i + 2] ? 1 : 0;
      }
    }
  }
  return { slices, truth, size, resized };
}

// ---------- results ----------

function render(index) {
  const { slices, truth, pred, size } = current;
  const plane = size * size;
  const at = (stack) => (stack ? stack.subarray(index * plane, (index + 1) * plane) : null);
  const rgba = overlayRGBA(slices[index], at(pred), at(truth), size, size, 2);
  const canvas = $("picture");
  canvas.width = canvas.height = 2 * size;
  canvas.getContext("2d").putImageData(new ImageData(rgba, 2 * size, 2 * size), 0, 0);
  $("slice-label").textContent = `Slice ${index + 1}/${slices.length} ·`;
}

function summarise() {
  const { pred, truth, size, n } = current;
  const model = measure(pred, n, size * size);
  if (model.volume === 0) return "<p><strong>No tumour found.</strong></p>";
  const manual = truth ? measure(truth, n, size * size) : null;
  const rows = [
    ["Volume (voxels)", "volume"],
    ["Tumour slices", "nSlices"],
    ["Largest section (px)", "maxArea"],
  ];
  const head = `<tr><th></th><th>Model</th>${manual ? "<th>Manual</th>" : ""}</tr>`;
  const body = rows
    .map(([label, key]) => `<tr><td>${label}</td><td>${model[key]}</td>${manual ? `<td>${manual[key]}</td>` : ""}</tr>`)
    .join("");
  const score = truth ? `<p><strong>3D Dice: ${dice(pred, truth).toFixed(3)}</strong></p>` : "";
  return `${score}<table>${head}${body}</table>`;
}

async function segment(load) {
  for (const id of ["run-example", "run-upload"]) $(id).disabled = true;
  try {
    const scan = await load();
    const start = performance.now();
    const pred = await predictScan(ort, session, scan.slices, meta, {
      onProgress: (done, total) => setStatus(`Segmenting ${done}/${total}…`),
    });
    current = { ...scan, pred, n: scan.slices.length };
    const seconds = ((performance.now() - start) / 1000).toFixed(1);
    const resized = scan.resized ? " (resized to 256 × 256: approximate)" : "";
    setStatus(`Done in ${seconds} s${resized}.`);
    const slider = $("slice");
    slider.max = String(current.n - 1);
    const plane = scan.size * scan.size;
    let shown = 0;
    let largest = -1;
    for (let s = 0; s < current.n; s++) {
      let area = 0;
      for (let i = s * plane; i < (s + 1) * plane; i++) area += pred[i];
      if (area > largest) [largest, shown] = [area, s];
    }
    slider.value = String(shown);
    slider.disabled = current.n < 2;
    render(shown);
    $("summary").innerHTML = summarise();
  } catch (error) {
    setStatus(`Error: ${error.message}`);
  } finally {
    for (const id of ["run-example", "run-upload"]) $(id).disabled = !session;
  }
}

$("run-example").addEventListener("click", () => segment(() => readExample(JSON.parse($("example").value))));
$("run-upload").addEventListener("click", () => {
  const files = [...$("files").files];
  segment(() => (files.length ? readUpload(files) : Promise.reject(new Error("choose the slices of one scan"))));
});
$("slice").addEventListener("input", (event) => current && render(Number(event.target.value)));

loadExamples().catch((error) => setStatus(`Examples unavailable: ${error.message}`));
loadModel().catch((error) => setStatus(`Model unavailable: ${error.message}`));
