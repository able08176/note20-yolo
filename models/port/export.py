"""Export the trained Nano weights as nine native-scale detection heads."""
import argparse
from pathlib import Path
import sys
import zipfile

import cv2
import numpy as np
import onnx
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".tools/YOLOX"))
from yolox.data.data_augment import ValTransform
from yolox.exp import get_exp

STRIDES = (8, 16, 32)
NAMES = [f"{kind}{stride}" for stride in STRIDES for kind in ("reg", "obj", "cls")]


class ExportHeads(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.backbone = model.backbone
        self.head = model.head

    def forward(self, images):
        outputs = []
        for index, feature in enumerate(self.backbone(images)):
            stem = self.head.stems[index](feature)
            reg = self.head.reg_convs[index](stem)
            cls = self.head.cls_convs[index](stem)
            outputs.extend((self.head.reg_preds[index](reg),
                            self.head.obj_preds[index](reg).sigmoid(),
                            self.head.cls_preds[index](cls).sigmoid()))
        return tuple(outputs)


def fold_focus(model):
    # Focus slices interleaved pixels into channels before convolution. Place the
    # same kernels on even/odd offsets of a stride-two kernel to eliminate slices.
    focus = model.backbone.backbone.stem
    conv = focus.conv.conv
    width = conv.kernel_size[0]
    replacement = nn.Conv2d(3, conv.out_channels, width * 2, stride=2,
                            padding=2 * conv.padding[0], bias=False)
    with torch.no_grad():
        for block, (dy, dx) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
            replacement.weight[:, :, dy::2, dx::2].copy_(conv.weight[:, 3*block:3*block+3])
    focus.conv.conv = replacement
    model.backbone.backbone.stem = focus.conv


class ScaledSiLU(nn.Module):
    """For input x = gain * z, return gain * SiLU(z)."""
    def __init__(self, gain):
        super().__init__()
        self.register_buffer("s", (1 / gain)[None, :, None, None])

    def forward(self, x):
        return x * torch.sigmoid(x * self.s)


@torch.no_grad()
def equalize_stem(model, directory, size):
    # One shared 8-bit activation range otherwise erases low-amplitude channels.
    # Collect per-channel peaks on the same 32 images used for DLC calibration.
    backbone = model.backbone.backbone
    first_block = backbone.dark2[0]
    stages = (backbone.stem, first_block.dconv, first_block.pconv)
    peaks = [torch.zeros(stage.bn.num_features) for stage in stages]
    inputs = (directory / "cal-list.txt").read_text().splitlines()
    for filename in inputs:
        hwc = np.fromfile(directory / filename, dtype=np.float32).reshape(size, size, 3)
        x = torch.from_numpy(hwc.transpose(2, 0, 1).copy()).unsqueeze(0)
        for index, stage in enumerate(stages):
            z = stage.bn(stage.conv(x))
            peaks[index] = torch.maximum(peaks[index], z.abs().amax(dim=(0, 2, 3)))
            x = stage.act(z)

    consumers = ((first_block.dconv.conv,), (first_block.pconv.conv,),
                 (backbone.dark2[1].conv1.conv, backbone.dark2[1].conv2.conv))
    for stage, peak, following in zip(stages, peaks, consumers):
        # Put each observed peak near 8. Limit gains for nearly silent channels.
        gain = (8 / peak.double().clamp_min(0.1)).clamp(1 / 128, 128).float()
        stage.bn.weight.mul_(gain)
        stage.bn.bias.mul_(gain)
        stage.act = ScaledSiLU(gain)
        # Compensate every next convolution so the FP32 network stays equivalent.
        for conv in following:
            out_ch, group_in, kh, kw = conv.weight.shape
            grouped = conv.weight.view(conv.groups, out_ch // conv.groups, group_in, kh, kw)
            grouped.div_(gain.view(conv.groups, 1, group_in, 1, 1))


def prepare_inputs(directory, size, archive_path):
    transform = ValTransform(legacy=False)
    def hwc(image):
        chw, _ = transform(image, None, (size, size))
        return np.ascontiguousarray(chw.transpose(1, 2, 0))

    image = cv2.imread(str(ROOT / "models/dog.jpg"))
    hwc(image).tofile(directory / "dog.raw")
    (directory / "dog-list.txt").write_text("dog.raw\n")
    calibration = directory / "calibration"
    calibration.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        images = sorted(n for n in archive.namelist() if "/images/train2017/" in n and n.endswith(".jpg"))
        assert len(images) == 128
        paths = []
        for name in images[::4]:
            image = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_COLOR)
            raw = calibration / (Path(name).stem + ".raw")
            hwc(image).tofile(raw)
            paths.append(raw.relative_to(directory).as_posix())
    (directory / "cal-list.txt").write_text("\n".join(paths) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", default=416, type=int)
    parser.add_argument("--directory", type=Path, default=ROOT / "build/yolox-port")
    args = parser.parse_args()
    if args.size <= 0 or args.size % 32:
        parser.error("size must be a positive multiple of 32")
    args.directory.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    exp = get_exp(str(ROOT / ".tools/YOLOX/exps/default/yolox_nano.py"), None)
    model = exp.get_model().eval()
    model.load_state_dict(torch.load(ROOT / "models/yolox_nano.pth", weights_only=True, map_location="cpu")["model"], strict=True)
    fold_focus(model)
    prepare_inputs(args.directory, args.size, ROOT / "build/yolox-port/coco128.zip")
    equalize_stem(model, args.directory, args.size)
    wrapped = ExportHeads(model).eval()
    filename = args.directory / "yolox.onnx"
    sample = torch.zeros(1, 3, args.size, args.size)
    torch.onnx.export(wrapped, sample, str(filename), opset_version=13, dynamo=False,
                      input_names=["images"], output_names=NAMES)
    onnx.checker.check_model(str(filename))


if __name__ == "__main__":
    main()
