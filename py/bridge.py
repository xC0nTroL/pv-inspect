"""Glue between the PWA's Web Worker (engine.js) and the project's Python code, inside Pyodide.

engine.js decodes nothing itself: it hands the raw file bytes to prepare(), runs the three ONNX networks in
onnxruntime-web on the tensor prepare() returns, and hands their outputs to finish(), which does the NMS of val(),
WBF, the expert system and the report: the same code as detector_onnx.OnnxEnsemble + report.build_report.
"""
import json
import sys
import time
import types

import cv2
import numpy as np

# ensemble_boxes_wbf imports numba only for its @njit speed-up decorator; numba does not exist in the browser
sys.modules.setdefault("numba", types.SimpleNamespace(njit=lambda *a, **k: (a[0] if a and callable(a[0]) else (lambda f: f))))

from detector_onnx import MODELS, fuse_members, postprocess, preprocess  # noqa: E402
from expert_system import load_kb  # noqa: E402
from report import build_report  # noqa: E402

KB = load_kb()
_job = {}


def prepare(data):
    """Raw image bytes -> network input (1, 3, H, W) float32 (numpy array, read from JS with getBuffer)."""
    raw = data.to_bytes() if hasattr(data, "to_bytes") else bytes(data)
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("the file is not an image that OpenCV can read")
    x, meta = preprocess(bgr)
    _job.clear()
    _job.update(meta=meta, height=bgr.shape[0], width=bgr.shape[1], t=time.perf_counter())
    return x


def finish(outputs, network_ms):
    """outputs: one {data: Float32Array, dims: [...]} per model, in MODELS order -> report JSON string."""
    t = time.perf_counter()
    members = []
    for o in outputs:
        dims = list(o.dims.to_py()) if hasattr(o.dims, "to_py") else list(o.dims)
        buf = o.data.to_py() if hasattr(o.data, "to_py") else o.data
        pred = np.frombuffer(buf, dtype=np.float32).copy().reshape(dims)
        members.append(postprocess(pred, _job["meta"]))
    boxes, scores, labels = fuse_members(members)
    report = build_report(boxes, scores, labels, KB)
    python_ms = (time.perf_counter() - _job["t"]) * 1000 - network_ms
    return json.dumps(dict(width=_job["width"], height=_job["height"], models=MODELS, report=report,
                           timing=dict(python_ms=round(python_ms, 1), finish_ms=round((time.perf_counter() - t) * 1000, 1))),
                      default=lambda v: v.item() if hasattr(v, "item") else str(v))
