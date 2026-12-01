"""Evaluate the fixed 416 model at the app operating point on a COCO val2017 sample."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torch

from compare import decode, detections, read_qnn
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference import ROOT, SOURCE, WEIGHTS, CONFIDENCE, NMS_IOU
from yolox.data.data_augment import ValTransform
from yolox.data.datasets import COCO_CLASSES
from yolox.exp import get_exp
from yolox.utils import postprocess

WORK = ROOT / "build/yolox-val"
REPORT = ROOT / "results/yolox-val"
BUCKET = "https://s3.amazonaws.com/images.cocodataset.org/"
SEED = "note20-val-v1:"
LABELS_SHA = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"
DSP_SHA = "4ce2923eeecba45983c09348ed8c50872daef854c262d76b669274a704e692c3"


def download(path, key):
    if not path.exists():
        part = path.with_suffix(path.suffix + ".part")
        subprocess.run(["curl", "-fLsS", "--retry", "2", "--max-time", "180", "-o", str(part), BUCKET + key], check=True)
        part.replace(path)


def dataset():
    WORK.mkdir(parents=True, exist_ok=True)
    labels = WORK / "instances_val2017.json"
    if not labels.exists():
        archive = WORK / "annotations.zip"
        download(archive, "annotations/annotations_trainval2017.zip")
        with ZipFile(archive) as z:
            labels.write_bytes(z.read("annotations/instances_val2017.json"))
    if hashlib.sha256(labels.read_bytes()).hexdigest() != LABELS_SHA:
        raise ValueError("Unexpected COCO 2017 instance annotation digest")
    coco = COCO(str(labels))
    ids = coco.getImgIds()
    if len(ids) != 5000:
        raise ValueError("Expected 5000 val2017 images")
    order = sorted(ids, key=lambda i: hashlib.sha256(f"{SEED}{i}".encode("ascii")).digest())
    return coco, sorted(order[:64])


def annotation_box(category_ids, image_id, label, score, xyxy):
    x1, y1, x2, y2 = map(float, xyxy)
    return {"image_id": image_id, "category_id": category_ids[label], "score": score, "bbox": [x1, y1, x2-x1, y2-y1]}


def evaluate(coco, ids, predictions, name):
    ev = COCOeval(coco, coco.loadRes([p.copy() for p in predictions]), iouType="bbox")
    ev.params.imgIds = ids
    ev.params.iouThrs = np.array([0.5])
    ev.params.areaRng = [[0, 1e10]]
    ev.params.areaRngLbl = ["all"]
    ev.params.maxDets = [100]
    ev.evaluate()
    tp = fp = ignored = gt = 0
    for row in ev.evalImgs:
        if row is None:
            continue
        usable = ~row["dtIgnore"][0]
        matched = row["dtMatches"][0] > 0
        tp += int((usable & matched).sum())
        fp += int((usable & ~matched).sum())
        ignored += int((~usable).sum())
        gt += int(np.count_nonzero(np.asarray(row["gtIgnore"]) == 0))
    summary = {"images": len(ids), "score_threshold": CONFIDENCE, "class_agnostic_nms_iou": NMS_IOU,
               "evaluation_iou": 0.5, "max_dets_per_image_category": 100, "all_sizes": True,
               "nonignored_gt": gt, "predictions": len(predictions), "true_positive": tp,
               "false_positive": fp, "false_negative": gt-tp, "ignored_detections": ignored,
               "precision_micro": tp / (tp+fp), "recall_micro": tp / gt}
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / f"{name}.json").write_text(json.dumps({"summary": summary, "detections": predictions}, indent=2)+"\n")
    print(name, json.dumps(summary))


def prepare(coco, ids, cats):
    jpgs = WORK / "images"
    jpgs.mkdir(exist_ok=True)
    def fetch(i):
        name = coco.imgs[i]["file_name"]
        download(jpgs / name, "val2017/"+name)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, ids))
    model = get_exp(str(SOURCE/"exps/default/yolox_nano.py"), None).get_model().eval()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True)["model"], strict=True)
    torch.set_num_threads(1)
    transform = ValTransform(legacy=False)
    pictures, preds = [], []
    with torch.inference_mode():
        for i in ids:
            entry = coco.imgs[i]
            jpeg = (jpgs / entry["file_name"]).read_bytes()
            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if img is None or img.shape[:2] != (entry["height"], entry["width"]):
                raise ValueError(f"Invalid image {i}")
            ratio = 416 / max(img.shape[:2])
            tensor, _ = transform(img, None, (416,416))
            raw = f"{i:012}.raw"
            tensor.transpose(1,2,0).astype("<f4").tofile(WORK/raw)
            pictures.append({"id":i, "raw":raw, "ratio":ratio, "sha256":hashlib.sha256(jpeg).hexdigest()})
            rows = postprocess(model(torch.from_numpy(tensor[None])),80,CONFIDENCE,NMS_IOU,class_agnostic=True)[0]
            if rows is not None:
                preds.extend(annotation_box(cats, i, int(row[6]), float(row[4]*row[5]), row[:4]/ratio) for row in rows)
    (WORK/"inputs.txt").write_text("".join(item["raw"]+"\n" for item in pictures))
    sample = {"selection": "sort 5000 ids by sha256(seed + decimal id); take first 64, then sort numerically",
              "seed":SEED, "release_dlc_sha256":DSP_SHA, "labels_sha256":LABELS_SHA,
              "images": pictures}
    manifest = REPORT / "sample.json"
    if manifest.exists() and json.loads(manifest.read_text()) != sample:
        raise ValueError("Sample or image bytes differ from the published manifest")
    evaluate(coco, ids, preds, "pytorch")
    manifest.write_text(json.dumps(sample, indent=2)+"\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["prepare", "score-dsp"])
    args = p.parse_args()
    coco, ids = dataset()
    cats = sorted(coco.getCatIds())
    if list(COCO_CLASSES) != [coco.cats[i]["name"] for i in cats]:
        raise ValueError("COCO class mapping changed")
    if args.command == "prepare":
        prepare(coco, ids, cats)
    else:
        if hashlib.sha256((ROOT/"build/yolox-port/dsp.dlc").read_bytes()).hexdigest() != DSP_SHA:
            raise ValueError("Release DLC changed")
        device = WORK/"device"
        if (device/"model.sha256").read_text().split()[0] != DSP_SHA:
            raise ValueError("Device run used other weights")
        list_hash = hashlib.sha256((WORK/"inputs.txt").read_bytes()).hexdigest()
        if (device/"inputs.sha256").read_text().split()[0] != list_hash:
            raise ValueError("Device input order changed")
        metadata = (device/"execution_metadata.yaml").read_text().splitlines()
        if f"inferences_completed: {len(ids)}" not in metadata or not any("--backend ./libQnnDsp.so" in line for line in metadata):
            raise ValueError("Incomplete or unexpected QNN backend run")
        pictures = json.loads((REPORT/"sample.json").read_text())["images"]
        if [item["id"] for item in pictures] != ids:
            raise ValueError("Sample IDs changed")
        preds = []
        for num, item in enumerate(pictures):
            rows = detections(decode(read_qnn(WORK/"device"/f"Result_{num}")),item["ratio"])
            preds.extend(annotation_box(cats,item["id"],row["class_id"],row["score"],row["bbox_xyxy"]) for row in rows)
        evaluate(coco, ids, preds, "dsp")


if __name__ == "__main__":
    main()
