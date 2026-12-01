"""Decode separate YOLOX heads and compare them to the pinned PyTorch reference."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "results/yolox-nano-reference"
STRIDES = (8, 16, 32)
CHANNELS = {"reg": 4, "obj": 1, "cls": 80}


def read_qnn(directory, size=416):
    result = {}
    for stride in STRIDES:
        side = size // stride
        for kind, channels in CHANNELS.items():
            name = f"{kind}{stride}"
            result[name] = np.fromfile(Path(directory) / f"{name}.raw", "<f4").reshape(1, side, side, channels)
    return result


def decode(outputs, size=416):
    levels = []
    for stride in STRIDES:
        side = size // stride
        y, x = np.indices((side, side), dtype=np.float32)
        grid = np.stack((x, y), axis=-1)
        reg = outputs[f"reg{stride}"]
        center = (reg[..., :2] + grid) * stride
        extent = np.exp(reg[..., 2:]) * stride
        levels.append(np.concatenate((center, extent, outputs[f"obj{stride}"], outputs[f"cls{stride}"]), axis=-1).reshape(1, -1, 85))
    return np.concatenate(levels, axis=1)


def box_iou(box, others):
    box = np.asarray(box)
    others = np.asarray(others)
    intersection = np.maximum(0, np.minimum(box[2:], others[..., 2:]) - np.maximum(box[:2], others[..., :2])).prod(axis=-1)
    union = np.prod(box[2:] - box[:2]) + np.prod(others[..., 2:] - others[..., :2], axis=-1) - intersection
    return intersection / np.maximum(union, 1e-10)


def detections(decoded, ratio):
    rows = decoded[0]
    classes = rows[:, 5:].argmax(axis=1)
    class_prob = rows[np.arange(len(rows)), 5 + classes]
    scores = class_prob * rows[:, 4]
    boxes = np.concatenate((rows[:, :2] - rows[:, 2:4] / 2, rows[:, :2] + rows[:, 2:4] / 2), axis=1) / ratio
    indices = np.flatnonzero(scores >= 0.30)
    indices = indices[np.argsort(-scores[indices], kind="stable")]
    selected = []
    while indices.size:
        i = indices[0]
        selected.append({"class_id": int(classes[i]), "score": float(scores[i]),
                         "objectness": float(rows[i, 4]), "class_confidence": float(class_prob[i]), "bbox_xyxy": boxes[i].tolist()})
        rest = indices[1:]
        indices = rest[box_iou(boxes[i], boxes[rest]) <= 0.30]
    return selected


def compare(candidate):
    reference = np.load(REFERENCE / "decoded.npy")
    gold = json.loads((REFERENCE / "detections.json").read_text())
    assert candidate.shape == reference.shape and np.isfinite(candidate).all()
    det = detections(candidate, gold["preprocessing"]["resize_ratio"])
    matches = []
    available = list(det)
    for target in gold["detections"]:
        options = [x for x in available if x["class_id"] == target["class_id"]]
        if not options:
            continue
        best = max(options, key=lambda x: box_iou(target["bbox_xyxy"], x["bbox_xyxy"]))
        available.remove(best)
        matches.append({"class_name": target["class_name"], "iou": float(box_iou(target["bbox_xyxy"], best["bbox_xyxy"])),
                        "score_difference": best["score"]-target["score"]})
    difference = np.abs(candidate - reference)
    return {"count": len(det), "detections": det, "matches": matches,
            "max_abs_xywh": float(difference[..., :4].max()), "mean_abs_xywh": float(difference[..., :4].mean()),
            "max_abs_probabilities": float(difference[..., 4:].max()), "mean_abs_probabilities": float(difference[..., 4:].mean())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["onnx", "qnn"])
    p.add_argument("path", type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    if args.kind == "onnx":
        import onnxruntime as ort
        config = ort.SessionOptions()
        config.intra_op_num_threads = 1
        session = ort.InferenceSession(str(args.path), config, providers=["CPUExecutionProvider"])
        names = [x.name for x in session.get_outputs()]
        values = session.run(names, {"images": np.load(REFERENCE / "input.npy")})
        outputs = {name: value.transpose(0,2,3,1) for name, value in zip(names, values)}
    else:
        outputs = read_qnn(args.path)
    report = compare(decode(outputs))
    print(json.dumps(report["matches"], indent=2))
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.kind == "onnx":
        matches = report["matches"]
        expected_count = len(json.loads((REFERENCE / "detections.json").read_text())["detections"])
        equivalent = all(m["iou"] >= 0.999 and abs(m["score_difference"]) <= 1e-4 for m in matches)
        if len(matches) != expected_count or report["count"] != expected_count or not equivalent:
            raise SystemExit("ONNX does not reproduce the pinned FP32 detections")


if __name__ == "__main__":
    main()
