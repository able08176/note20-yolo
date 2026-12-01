"""Run the pinned YOLOX-Nano CPU reference on the official dog.jpg demo image."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np
import torch
import torchvision

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / ".tools" / "YOLOX"
sys.path.insert(0, str(SOURCE))

from yolox.data.data_augment import ValTransform
from yolox.data.datasets import COCO_CLASSES
from yolox.exp import get_exp
from yolox.utils import postprocess, vis


CONFIDENCE = 0.3
NMS_IOU = 0.3
WEIGHTS = ROOT / "models" / "yolox_nano.pth"
IMAGE = ROOT / "models" / "dog.jpg"


def checked_hash(path, expected):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"Unexpected SHA-256 for {path.name}: {digest}")
    return digest


def run_reference(directory):
    weights_hash = checked_hash(WEIGHTS, "cd28f55fbbc1829f99d9ac9b38a16d259a22889739c8728ea877610201feff7b")
    image_hash = checked_hash(IMAGE, "5a9522051c3cec2bbd2f6323fccba32e8fbf3ddcc2b3e2fd46b04c720bc6f866")
    exp = get_exp(str(SOURCE / "exps/default/yolox_nano.py"), None)
    model = exp.get_model().cpu().float().eval()
    checkpoint = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"], strict=True)

    image = cv2.imread(str(IMAGE), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"OpenCV could not read {IMAGE}")
    height, width = image.shape[:2]
    ratio = min(exp.test_size[0] / height, exp.test_size[1] / width)
    pixels, _ = ValTransform(legacy=False)(image, None, exp.test_size)
    input_tensor = torch.from_numpy(pixels).unsqueeze(0)

    with torch.inference_mode():
        decoded = model(input_tensor)
        if not torch.isfinite(decoded).all():
            raise ValueError("Model produced non-finite predictions")
        # Upstream postprocess rewrites the first four columns from cxcywh to xyxy.
        selected = postprocess(decoded.clone(), exp.num_classes, CONFIDENCE, NMS_IOU,
                               class_agnostic=True)[0]
    np.save(directory / "input.npy", input_tensor.numpy())
    np.save(directory / "decoded.npy", decoded.numpy())

    if selected is None:
        raise ValueError("The reference image produced no detections")
    boxes = selected[:, :4] / ratio
    scores = selected[:, 4] * selected[:, 5]
    detections = []
    for row, box, score in zip(selected, boxes, scores):
        class_id = int(row[6])
        detections.append({
            "class_id": class_id,
            "class_name": COCO_CLASSES[class_id],
            "score": float(score),
            "objectness": float(row[4]),
            "class_confidence": float(row[5]),
            "bbox_xyxy": box.tolist(),
        })

    report = {
        "model": "YOLOX-Nano",
        "source_commit": "419778480ab6ec0590e5d3831b3afb3b46ab2aa3",
        "weights_sha256": weights_hash,
        "runtime": {"device": "cpu", "dtype": "float32", "threads": 1,
                    "torch": torch.__version__, "torchvision": torchvision.__version__,
                    "opencv": cv2.__version__, "numpy": np.__version__},
        "image": {"file": IMAGE.name, "sha256": image_hash, "width": width, "height": height},
        "preprocessing": {"layout": "NCHW", "channels": "BGR", "pixel_range": [0, 255],
                          "resize_interpolation": "cv2.INTER_LINEAR",
                          "resize_ratio": ratio, "resized_hw": [int(height * ratio), int(width * ratio)],
                          "padding": "bottom/right", "pad_value": 114,
                          "input_shape": list(input_tensor.shape)},
        "decoded": {"shape": list(decoded.shape),
                    "columns": "center_x, center_y, width, height in input pixels, objectness, 80 class probabilities"},
        "postprocessing": {"score_threshold": CONFIDENCE, "nms_iou_threshold": NMS_IOU,
                           "class_agnostic_nms": True, "score": "objectness * class_confidence",
                           "box_space": "original image pixels, unclipped xyxy",
                           "class_id_space": "zero-based index in YOLOX COCO_CLASSES"},
        "detections": detections,
    }
    (directory / "detections.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    annotated = vis(image, boxes, scores, selected[:, 6], CONFIDENCE, COCO_CLASSES)
    if not cv2.imwrite(str(directory / "annotated.jpg"), annotated):
        raise OSError("Failed to save annotated.jpg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/yolox-nano-reference",
                        help="New output directory. Existing results are preserved.")
    destination = parser.parse_args().output_dir.resolve()
    if destination.exists():
        parser.error(f"{destination} already exists; select a new --output-dir")
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staged = Path(temporary) / "result"
        staged.mkdir()
        run_reference(staged)
        staged.rename(destination)
    print(f"Saved reference to {destination}")


if __name__ == "__main__":
    main()
