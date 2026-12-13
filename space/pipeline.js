// Preprocessing, prediction and measurements of the static demo, without the DOM (it also runs
// in Node for testing). Mirrors the Python package, step by step:
//   headRegion / imageStats / normalise  <->  brainseg.data.preprocessing
//   predictScan                          <->  brainseg.inference.Segmenter.predict
//   splitScanFiles                       <->  brainseg.inference.split_scan_files
// A slice is a Uint8Array of H * W * 3 values (pre-contrast, FLAIR, post-contrast), row-major.

export const FLAIR = 1;
const SLICE_NUMBER = /(\d+)(_mask)?\.\w+$/i;

/** Slice number of a dataset-style file name (`<scan>_<n>.tif`, `<scan>_<n>_mask.tif`), or null. */
export function sliceNumber(name) {
  const match = SLICE_NUMBER.exec(name);
  return match ? Number(match[1]) : null;
}

/**
 * Order the files of one scan by slice number and pair them with their masks.
 * Returns {images: [...files in slice order], masks: Map(slice number -> file)}; files without a
 * number come after the numbered ones, by name.
 */
export function splitScanFiles(files) {
  const images = [];
  const masks = new Map();
  for (const file of files) {
    const match = SLICE_NUMBER.exec(file.name);
    if (match && match[2]) masks.set(Number(match[1]), file);
    else images.push({ number: match ? Number(match[1]) : null, file });
  }
  images.sort((a, b) => {
    if ((a.number === null) !== (b.number === null)) return a.number === null ? 1 : -1;
    if (a.number !== b.number) return a.number - b.number;
    return a.file.name < b.file.name ? -1 : a.file.name > b.file.name ? 1 : 0;
  });
  return { images: images.map((item) => item.file), masks };
}

/**
 * Head region of one slice: pixels where any channel exceeds `threshold`, with holes filled.
 * Like scipy's binary_fill_holes: background pixels that cannot reach the image border through
 * 4-connected background are holes.
 */
export function headRegion(rgb, height, width, threshold) {
  const n = height * width;
  const head = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const j = 3 * i;
    head[i] = rgb[j] > threshold || rgb[j + 1] > threshold || rgb[j + 2] > threshold ? 1 : 0;
  }
  const outside = new Uint8Array(n);
  const stack = [];
  const visit = (i) => {
    if (!head[i] && !outside[i]) {
      outside[i] = 1;
      stack.push(i);
    }
  };
  for (let x = 0; x < width; x++) {
    visit(x);
    visit((height - 1) * width + x);
  }
  for (let y = 0; y < height; y++) {
    visit(y * width);
    visit(y * width + width - 1);
  }
  while (stack.length) {
    const i = stack.pop();
    const y = Math.floor(i / width);
    const x = i - y * width;
    if (y > 0) visit(i - width);
    if (y < height - 1) visit(i + width);
    if (x > 0) visit(i - 1);
    if (x < width - 1) visit(i + 1);
  }
  for (let i = 0; i < n; i++) head[i] = outside[i] ? 0 : 1;
  return head;
}

/** Per-channel mean and std inside the head region, pooled over all slices of the scan. */
export function imageStats(slices, height, width, threshold) {
  const total = [0, 0, 0];
  const totalSq = [0, 0, 0];
  let count = 0;
  for (const rgb of slices) {
    const head = headRegion(rgb, height, width, threshold);
    for (let i = 0; i < head.length; i++) {
      if (!head[i]) continue;
      for (let c = 0; c < 3; c++) {
        const v = rgb[3 * i + c];
        total[c] += v;
        totalSq[c] += v * v;
      }
      count += 1;
    }
  }
  if (count === 0) throw new Error("No head pixels in the scan: is this a brain MRI slice?");
  const mean = total.map((t) => t / count);
  const std = totalSq.map((t, c) => Math.sqrt(Math.max(t / count - mean[c] ** 2, 0)));
  return { mean, std };
}

/**
 * Model input of a scan: N x 3 x H x W float32, z-scored per channel and clipped to +-clip.
 * Every operation is rounded to float32 as NumPy does (float32 image minus float32 mean, divided
 * by the float32 std).
 */
export function normalise(slices, height, width, stats, clip) {
  const plane = height * width;
  const out = new Float32Array(slices.length * 3 * plane);
  const mean = stats.mean.map(Math.fround);
  const std = stats.std.map((s) => Math.max(Math.fround(s), Math.fround(1e-6)));
  slices.forEach((rgb, s) => {
    for (let c = 0; c < 3; c++) {
      const offset = (s * 3 + c) * plane;
      for (let i = 0; i < plane; i++) {
        const value = Math.fround(Math.fround(rgb[3 * i + c] - mean[c]) / std[c]);
        out[offset + i] = Math.min(clip, Math.max(-clip, value));
      }
    }
  });
  return out;
}

/**
 * Tumour mask (N x H x W, Uint8Array of 0/1) of a scan of 256 x 256 slices.
 * `ort` is onnxruntime-web, `session` an InferenceSession of model.onnx, `meta` model.json.
 * A pixel is tumour when its probability reaches meta.threshold, i.e. its logit reaches
 * log(t / (1 - t)) (0 for 0.5).
 */
export async function predictScan(ort, session, slices, meta, { batchSize = 4, onProgress } = {}) {
  const size = meta.image_size;
  const plane = size * size;
  const stats = imageStats(slices, size, size, meta.head_threshold);
  const input = normalise(slices, size, size, stats, meta.clip);
  const cut = Math.log(meta.threshold / (1 - meta.threshold));
  const masks = new Uint8Array(slices.length * plane);
  for (let start = 0; start < slices.length; start += batchSize) {
    const count = Math.min(batchSize, slices.length - start);
    const data = input.subarray(start * 3 * plane, (start + count) * 3 * plane);
    const tensor = new ort.Tensor("float32", data, [count, 3, size, size]);
    const result = await session.run({ [meta.input]: tensor });
    const logits = result[meta.output].data;
    for (let i = 0; i < count * plane; i++) masks[start * plane + i] = logits[i] >= cut ? 1 : 0;
    if (onProgress) onProgress(start + count, slices.length);
  }
  return masks;
}

/** Volume (voxels), slices with tumour and the largest section (pixels) of a mask stack. */
export function measure(masks, slices, plane) {
  let volume = 0;
  let nSlices = 0;
  let maxArea = 0;
  for (let s = 0; s < slices; s++) {
    let area = 0;
    for (let i = s * plane; i < (s + 1) * plane; i++) area += masks[i];
    volume += area;
    if (area > 0) nSlices += 1;
    maxArea = Math.max(maxArea, area);
  }
  return { volume, nSlices, maxArea };
}

/** 3D Dice of two mask stacks: 2|A and B| / (|A| + |B|), 1 when both are empty. */
export function dice(pred, truth) {
  let both = 0;
  let sum = 0;
  for (let i = 0; i < pred.length; i++) {
    both += pred[i] & truth[i];
    sum += pred[i] + truth[i];
  }
  return sum === 0 ? 1 : (2 * both) / sum;
}

function percentile(values, q) {
  const sorted = Float64Array.from(values).sort();
  const position = (q / 100) * (sorted.length - 1);
  const low = Math.floor(position);
  const high = Math.min(low + 1, sorted.length - 1);
  return sorted[low] + (sorted[high] - sorted[low]) * (position - low);
}

/**
 * RGBA picture of one slice, `scale` times larger: FLAIR in grey (contrast stretched to its
 * 99.5th percentile), the manual mask outline in green and the predicted outline in red.
 * Mirrors brainseg.viz.overlay_rgb.
 */
export function overlayRGBA(rgb, pred, truth, height, width, scale = 2) {
  const flair = new Float64Array(height * width);
  for (let i = 0; i < flair.length; i++) flair[i] = rgb[3 * i + FLAIR];
  const top = percentile(flair, 99.5);
  const factor = top > 0 ? 255 / top : 1;
  const H = height * scale;
  const W = width * scale;
  const out = new Uint8ClampedArray(H * W * 4);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const grey = Math.min(255, flair[Math.floor(y / scale) * width + Math.floor(x / scale)] * factor);
      const j = 4 * (y * W + x);
      out[j] = out[j + 1] = out[j + 2] = grey;
      out[j + 3] = 255;
    }
  }
  const outline = (mask, colour) => {
    if (!mask) return;
    const at = (y, x) => mask[Math.floor(y / scale) * width + Math.floor(x / scale)];
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        if (!at(y, x)) continue;
        // inner boundary: a neighbour (4-connected) outside the mask; the border reflects
        const edge =
          (y > 0 && !at(y - 1, x)) ||
          (y < H - 1 && !at(y + 1, x)) ||
          (x > 0 && !at(y, x - 1)) ||
          (x < W - 1 && !at(y, x + 1));
        if (edge) out.set(colour, 4 * (y * W + x));
      }
    }
  };
  outline(truth, [0, 255, 0, 255]);
  outline(pred, [255, 0, 0, 255]);
  return out;
}
