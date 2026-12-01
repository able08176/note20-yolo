#!/usr/bin/env bash
# Run within env/run.sh. Optional argument is the export directory.
set -euo pipefail
cd "${1:-build/yolox-port}"
layouts=(--source_model_input_layout images NCHW --desired_input_layout images NHWC)
for stride in 8 16 32; do
    for kind in reg obj cls; do
        name="$kind$stride"
        layouts+=(--source_model_output_layout "$name" NCHW --desired_output_layout "$name" NHWC)
    done
done
qairt-converter --input_network yolox.onnx --output_path fp32.dlc "${layouts[@]}"
qairt-quantizer --input_dlc fp32.dlc --output_dlc dsp.dlc --input_list cal-list.txt --use_per_channel_quantization
