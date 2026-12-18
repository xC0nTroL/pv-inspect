/* In-browser analysis engine (module Web Worker):the whole pipeline runs on the device that uploads the image.
 *
 *   image bytes ─▶ Pyodide: cv2.imdecode + preprocess()            (detector_onnx.py, unchanged project code)
 *               ─▶ onnxruntime-web: yolo26s, yolo11s, yolov9s       (pwa/models/*.onnx, exported from best.pt)
 *               ─▶ Pyodide: NMS of val() + WBF + 12 rules + report  (detector_onnx.py, expert_system.py, report.py)
 *
 * The models (~105 MB) are downloaded once and kept in the Cache API; Pyodide and onnxruntime-web come from
 * jsDelivr and stay in the browser's HTTP cache.
 *
 * Messages in:  {id, type: "probe" | "init" | "analyze", bytes?}
 * Messages out: {type: "progress", text, ratio}  and  {id, ok, result | error}
 */
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const MODELS = ["yolo26s", "yolo11s", "yolov9s"];   // same order as detector_onnx.MODELS
const MODEL_CACHE = "pv-models-v1";
const BASE = new URL("./", self.location.href).href;

let ort = null;        // onnxruntime-web module, loaded in init()
let ready = null;      // promise of {py, bridge, sessions}
let busy = Promise.resolve();
// a failed start (no network, say) is retried on the next request
const engine = () => (ready ??= init().catch((e) => { ready = null; throw e; }));

const progress = (text, ratio = null) => self.postMessage({ type: "progress", text, ratio });
const url = (p) => new URL(p, BASE).href;

async function cachedModel(name, i) {
  const cache = await caches.open(MODEL_CACHE);
  const u = url(`models/${name}.onnx`);
  const hit = await cache.match(u);
  if (hit) return new Uint8Array(await hit.arrayBuffer());
  const res = await fetch(u);
  if (!res.ok) throw new Error(`cannot download ${name}.onnx (${res.status})`);
  const total = Number(res.headers.get("content-length")) || 0;
  const reader = res.body.getReader();
  const parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    progress(`Downloading model ${i + 1}/3 · ${(got / 1e6).toFixed(0)}${total ? ` / ${(total / 1e6).toFixed(0)}` : ""} MB`,
             total ? (i + got / total) / 3 : null);
  }
  const bytes = new Uint8Array(got);
  let off = 0;
  for (const p of parts) { bytes.set(p, off); off += p.length; }
  await cache.put(u, new Response(bytes, { headers: { "content-type": "application/octet-stream" } }));
  return bytes;
}

async function init() {
  progress("Loading Python (Pyodide)…");
  const { loadPyodide } = await import(`${PYODIDE}pyodide.mjs`);
  ort = await import(`${ORT}ort.min.mjs`);
  const py = await loadPyodide({ indexURL: PYODIDE });
  progress("Loading numpy, OpenCV, PyYAML…");
  await py.loadPackage(["numpy", "opencv-python", "pyyaml"]);

  progress("Loading the expert system…");
  const files = await (await fetch(url("py/files.json"), { cache: "no-cache" })).json();
  const root = "/home/pyodide/kbs";
  for (const f of files) {
    const text = await (await fetch(url(`py/${f}`), { cache: "no-cache" })).text();
    const path = `${root}/${f}`;
    py.FS.mkdirTree(path.slice(0, path.lastIndexOf("/")));
    py.FS.writeFile(path, text);
  }
  py.runPython(`import sys; sys.path.insert(0, "${root}")`);
  const bridge = py.pyimport("bridge");

  ort.env.wasm.wasmPaths = ORT;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  const sessions = [];
  for (const [i, name] of MODELS.entries()) {
    const bytes = await cachedModel(name, i);
    progress(`Preparing model ${i + 1}/3…`, (i + 1) / 3);
    sessions.push(await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" }));
  }
  progress("Engine ready", 1);
  return { py, bridge, sessions };
}

async function analyze(bytes) {
  const { bridge, sessions } = await engine();
  const t0 = performance.now();
  const x = bridge.prepare(new Uint8Array(bytes));
  const buf = x.getBuffer("f32");
  const input = new ort.Tensor("float32", buf.data.slice(), buf.shape);
  buf.release();
  x.destroy();
  const t1 = performance.now();
  const outputs = [];
  for (const s of sessions) {
    const out = await s.run({ images: input });
    const o = out[s.outputNames[0]];
    outputs.push({ data: o.data, dims: Array.from(o.dims) });
  }
  const t2 = performance.now();
  const json = bridge.finish(outputs, t2 - t1);
  const res = JSON.parse(json);
  res.inference_ms = Math.round((performance.now() - t0) * 10) / 10;
  res.timing.network_ms = Math.round((t2 - t1) * 10) / 10;
  res.timing.threads = ort.env.wasm.numThreads;
  return res;
}

async function probe() {
  const cache = await caches.open(MODEL_CACHE);
  const hits = await Promise.all(MODELS.map((m) => cache.match(url(`models/${m}.onnx`))));
  return { models_cached: hits.every(Boolean), loaded: !!ready };
}

self.onmessage = (e) => {
  const { id, type, bytes } = e.data;
  const job = async () => {
    if (type === "probe") return probe();
    if (type === "init") { await engine(); return { loaded: true }; }
    if (type === "analyze") return analyze(bytes);
    throw new Error(`unknown message ${type}`);
  };
  // one job at a time: the engine is single-threaded anyway
  busy = busy.then(job).then(
    (result) => self.postMessage({ id, ok: true, result }),
    (err) => self.postMessage({ id, ok: false, error: String(err?.message || err) }),
  );
};
