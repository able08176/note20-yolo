package org.note20.yolo;

final class NativeDetector {
    static { System.loadLibrary("note20_detector"); }
    static native long open(String modelPath, String nativeLibDir);
    static native float[] nv21(long handle, byte[] frame, int width, int height, int clockwiseRotation);
    static native float[] fixture(long handle, byte[] bgr, int width, int height);
    static native void setActive(long handle, boolean active);
    static native void close(long handle);
}
