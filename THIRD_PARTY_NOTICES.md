# Third-party notices

YOLOX-Nano weights, model implementation, COCO class names and the bundled dog demo image originate from [Megvii YOLOX](https://github.com/Megvii-BaseDetection/YOLOX/tree/419778480ab6ec0590e5d3831b3afb3b46ab2aa3).
Copyright (c) Megvii, Inc. and its affiliates. The Apache 2.0 license is included in `licenses/YOLOX-LICENSE.txt`.

The model is exported with Focus folding and activation equalization, then converted to an 8-bit QNN DLC. The demo JPEG is converted to BGR pixels for the app self-test.

The APK incorporates Qualcomm AI Runtime 2.40.0.251030 QNN DSP, V66 stub/skeleton and System libraries. Their terms and notices are included in `licenses/Qualcomm-LICENSE.pdf` and `licenses/QNN-NOTICE.txt`.

The native app library statically links the Android NDK libc++ runtime. Its licenses and notices are included in `licenses/LLVM-NOTICE.txt`.

These notices are also packaged in the APK under `assets/licenses/`.
