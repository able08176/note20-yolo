"""Measure fresh detection overlays from a running Note20 YOLO camera session."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
ADB = str(ROOT / ".tools/platform-tools/adb")
PACKAGE = "org.note20.yolo"


def adb(*args):
    return subprocess.check_output([ADB, "-d", *args], text=True).strip()


def windows(text):
    rows = []
    for line in text.splitlines():
        if "STATS " not in line:
            continue
        fields = dict(re.findall(r"(\w+)=([-+]?\d+(?:\.\d+)?)", line.split("STATS ", 1)[1]))
        if not {"seconds", "displayed", "inferred", "offered"} <= fields.keys():
            raise ValueError(f"Unexpected STATS format: {line}")
        row = {key: float(value) for key, value in fields.items()}
        row["timestamp"] = float(line.split()[0])
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="New JSON output file")
    parser.add_argument("--seconds", type=int, default=125)
    args = parser.parse_args()
    if args.seconds < 15:
        parser.error("Measure at least 15 seconds for two complete reporting windows")
    if args.report.exists():
        parser.error(f"{args.report} already exists")
    pid = adb("shell", "pidof", PACKAGE)
    if not pid.isdigit():
        raise RuntimeError("Open the camera app before starting the measurement")
    model = adb("shell", "getprop", "ro.product.model")
    start = float(adb("shell", "date", "+%s.%3N"))
    # Collect incrementally so even a small Android log buffer can cover a long run.
    deadline = time.monotonic() + args.seconds
    collected = {}
    while time.monotonic() < deadline:
        time.sleep(min(15, max(0, deadline - time.monotonic())))
        if adb("shell", "pidof", PACKAGE) != pid:
            raise RuntimeError("App process changed during the measurement")
        log = adb("logcat", "-d", "--pid", pid, "-v", "epoch", "-s", "Note20YOLO:I")
        for row in windows(log):
            if row["timestamp"] - row["seconds"] >= start:
                collected[row["timestamp"]] = row
    rows = [collected[key] for key in sorted(collected)]
    for previous, current in zip(rows, rows[1:]):
        if abs(current["timestamp"] - current["seconds"] - previous["timestamp"]) > 0.5:
            raise RuntimeError("Gap between camera display windows")
    elapsed = sum(r["seconds"] for r in rows)
    if elapsed < args.seconds - 11:
        raise RuntimeError(f"Only {elapsed:.1f}s of complete camera windows in {args.seconds}s")
    total = {k: int(sum(r[k] for r in rows)) for k in ("offered", "inferred", "displayed")}
    fps = total["displayed"] / elapsed
    result = dict(device=model, backend="QNN DSP", seconds=elapsed, **total,
                  displayed_fps=fps, min_window_fps=min(r["displayed"]/r["seconds"] for r in rows),
                  windows=rows)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"{total['displayed']} fresh overlays / {elapsed:.3f}s = {fps:.2f} FPS")


if __name__ == "__main__":
    main()
