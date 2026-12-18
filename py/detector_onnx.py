"""World 6 – the ensemble without PyTorch: ONNX models + numpy, so it can also run in the browser.

Same steps as detector.py (which reproduces val()), written with numpy and OpenCV only:
  * preprocess():  resize the long side to 640, pad to the 'rect' shape (672×672 for 640×640 images),
                   pad value 114, BGR -> RGB, [0, 1], float32;
  * the network:   the exported ONNX file (export_onnx.py), output (1, 4 + 8, anchors): xywh + class scores;
  * postprocess(): the NMS of val(): multi-label, conf 0.001, IoU 0.7, class-aware (offset 7680 px), max 300,
                   then undo the padding and normalise to [0, 1];
  * fuse_members(): WBF with the final World 3 settings (weights 2:2:1, IoU 0.7, conf_type avg).

The network itself runs in onnxruntime here (OnnxEnsemble) and in onnxruntime-web in the PWA; everything else
in this file is the code the PWA runs through Pyodide. It imports no torch and no ultralytics.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

MODELS = ["yolo26s", "yolo11s", "yolov9s"]           # order of the WBF weights
FINAL = dict(weights=[2, 2, 1], iou_thr=0.7, conf_type="avg")
IMGSZ, STRIDE = 640, 32
CONF, IOU, MAX_DET, MAX_NMS, MAX_WH = 0.001, 0.7, 300, 30000, 7680
MODEL_DIR = Path(__file__).resolve().parent / "pwa" / "models"


def preprocess(bgr: np.ndarray) -> tuple[np.ndarray, dict]:
    """BGR image -> network input (1, 3, H, W) float32, and what postprocess() needs to undo it."""
    h, w = bgr.shape[:2]
    r = IMGSZ / max(h, w)
    if r != 1:  # as the dataloader: shrink with INTER_AREA, enlarge with INTER_LINEAR
        bgr = cv2.resize(bgr, (round(w * r), round(h * r)), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
    rh, rw = bgr.shape[:2]
    ar = rh / rw
    rel = [ar, 1.0] if ar < 1 else [1.0, 1.0 / ar] if ar > 1 else [1.0, 1.0]
    H, W = (np.ceil(np.array(rel) * IMGSZ / STRIDE + 0.5).astype(int) * STRIDE).tolist()
    # LetterBox(auto=False, scaleup=False, center=True): no further scaling here, only centred padding
    s = min(H / rh, W / rw, 1.0)
    nw, nh = max(round(rw * s), 1), max(round(rh * s), 1)
    if (nw, nh) != (rw, rh):
        bgr = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (W - nw) / 2, (H - nh) / 2
    top, bottom, left, right = round(dh - 0.1), round(dh + 0.1), round(dw - 0.1), round(dw + 0.1)
    img = cv2.copyMakeBorder(bgr, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    x = np.ascontiguousarray(img[..., ::-1].transpose(2, 0, 1), dtype=np.float32)[None] / 255.0
    return x.astype(np.float32), dict(rh=nh, rw=nw, top=top, left=left)


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> np.ndarray:
    """Greedy NMS, same result as torchvision.ops.nms: indices kept, by descending score."""
    order = np.argsort(-scores, kind="stable")
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if len(keep) >= MAX_DET:  # only the first MAX_DET are used
            break
        rest = order[1:]
        iw = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        ih = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        inter = iw * ih
        order = rest[inter / (areas[i] + areas[rest] - inter) <= iou]
    return np.array(keep, dtype=int)


def postprocess(pred: np.ndarray, meta: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Network output (1, 4 + nc, anchors) -> normalised xyxy boxes, scores, class indices (val()-equivalent)."""
    p = pred[0].T                                   # (anchors, 4 + nc)
    cls = p[:, 4:]
    p, cls = p[cls.max(1) > CONF], cls[cls.max(1) > CONF]
    i, j = np.nonzero(cls > CONF)                   # multi-label: one row per (box, class) above conf
    xy, wh = p[i, :2], p[i, 2:4]
    boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1)
    conf = cls[i, j]
    if len(conf) > MAX_NMS:
        top = np.argsort(-conf, kind="stable")[:MAX_NMS]
        boxes, conf, j = boxes[top], conf[top], j[top]
    keep = nms(boxes + j[:, None] * MAX_WH, conf, IOU) if len(conf) else np.zeros(0, dtype=int)
    boxes, conf, j = boxes[keep], conf[keep], j[keep]
    boxes = boxes - np.array([meta["left"], meta["top"]] * 2, dtype=np.float32)
    boxes = (boxes / np.array([meta["rw"], meta["rh"]] * 2, dtype=np.float32)).clip(0, 1)
    return boxes.astype(np.float32), conf.astype(np.float32), j.astype(int)


def fuse_members(members: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """WBF of the three models (in MODELS order), as ensemble.fuse with the final World 3 settings."""
    from ensemble_boxes.ensemble_boxes_wbf import weighted_boxes_fusion

    cleaned = []
    for b, s, l in members:  # boxes clipped flat against the border have zero area: WBF would skip them
        k = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
        cleaned.append((b[k], s[k], l[k]))
    if not any(len(s) for _, s, _ in cleaned):
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)
    b, s, l = weighted_boxes_fusion([c[0].tolist() for c in cleaned], [c[1].tolist() for c in cleaned],
                                    [c[2].tolist() for c in cleaned], weights=FINAL["weights"],
                                    iou_thr=FINAL["iou_thr"], skip_box_thr=CONF, conf_type=FINAL["conf_type"])
    return b, s, l.astype(int)


class OnnxEnsemble:
    """The three ONNX models in onnxruntime (CPU): the server-side / test counterpart of the PWA."""

    def __init__(self, model_dir: Path = MODEL_DIR, threads: int | None = None):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.sessions = {m: ort.InferenceSession(str(model_dir / f"{m}.onnx"), opts, providers=["CPUExecutionProvider"])
                         for m in MODELS}

    def predict(self, bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        t = time.perf_counter()
        x, meta = preprocess(bgr)
        members = [postprocess(self.sessions[m].run(None, {"images": x})[0], meta) for m in MODELS]
        return *fuse_members(members), time.perf_counter() - t

    def predict_file(self, path):
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise ValueError(f"not an image: {path}")
        return self.predict(bgr)


def onnx_check(split_name: str = "clean", threads: int | None = None) -> dict:
    """mAP of the ONNX path on a validation split, to compare with World 3 / detector.py (0.8082 on clean)."""
    from ensemble import SPLITS, evaluate, load_ground_truth
    from pipeline import DATA_ROOT

    det = OnnxEnsemble(threads=threads)
    gt = load_ground_truth(SPLITS[split_name])
    preds, times = {}, []
    for stem in gt:
        b, s, l, t = det.predict_file(DATA_ROOT / SPLITS[split_name] / "images" / f"{stem}.jpg")
        preds[stem] = (b, s, l)
        times.append(t)
    return evaluate(preds, gt) | {"sec_per_image": float(np.median(times))}
