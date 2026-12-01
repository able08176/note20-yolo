#include "engine.hpp"

#include <android/log.h>
#include <jni.h>

#include <chrono>
#include <exception>
#include <memory>
#include <stdexcept>

namespace {
struct JavaString {
    JNIEnv* env;
    jstring str;
    const char* chars;
    JavaString(JNIEnv* e, jstring value) : env(e), str(value), chars(e->GetStringUTFChars(value,nullptr)) {
        if (!chars) throw std::runtime_error("Could not read path");
    }
    ~JavaString() { env->ReleaseStringUTFChars(str,chars); }
};

void fail(JNIEnv* env, const std::exception& e) {
    __android_log_print(ANDROID_LOG_ERROR, "Note20Qnn", "%s", e.what());
    if (!env->ExceptionCheck()) env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), e.what());
}

jfloatArray infer(JNIEnv* env, jlong handle, jbyteArray bytes, jint w, jint h, jint rotation, bool nv21) {
    using Clock = std::chrono::steady_clock;
    try {
        auto* detector = reinterpret_cast<Detector*>(handle);
        if (!detector || !bytes || w<=0 || h<=0 || w>16384 || h>16384 || (nv21 && ((w|h)&1)))
            throw std::invalid_argument("Invalid detector or frame");
        int64_t pixels = int64_t(w)*h;
        if (env->GetArrayLength(bytes) < (nv21 ? pixels*3/2 : pixels*3))
            throw std::invalid_argument("Truncated camera frame");
        auto start = Clock::now();
        auto* data = static_cast<uint8_t*>(env->GetPrimitiveArrayCritical(bytes,nullptr));
        if (!data) throw std::runtime_error("Frame byte array unavailable");
        try {
            detector->prepare(data,w,h,rotation,nv21);
        } catch (...) {
            env->ReleasePrimitiveArrayCritical(bytes,data,JNI_ABORT);
            throw;
        }
        env->ReleasePrimitiveArrayCritical(bytes,data,JNI_ABORT);
        auto ready = Clock::now();
        const auto boxes = detector->run();
        auto done = Clock::now();
        static thread_local int count = 0;
        if (!nv21 || ++count % 120 == 0) {
            auto us = [](auto span) { return (long long)std::chrono::duration_cast<std::chrono::microseconds>(span).count(); };
            __android_log_print(ANDROID_LOG_INFO, "Note20Qnn", "frame prep_us=%lld execute_decode_us=%lld count=%zu",
                                us(ready-start), us(done-ready), boxes.size());
        }
        std::vector<float> rows;
        rows.reserve(6*boxes.size());
        for (const auto& b : boxes)
            rows.insert(rows.end(), {b.left,b.top,b.right,b.bottom,b.score,float(b.label)});
        jfloatArray result = env->NewFloatArray(jsize(rows.size()));
        if (result && !rows.empty()) env->SetFloatArrayRegion(result,0,jsize(rows.size()),rows.data());
        return result;
    } catch (const std::exception& e) { fail(env,e); return nullptr; }
}
}

extern "C" JNIEXPORT jlong JNICALL
Java_org_note20_yolo_NativeDetector_open(JNIEnv* env,jclass,jstring model,jstring libDir) {
    try {
        if (!model || !libDir) throw std::invalid_argument("Model path and nativeLibDir are required");
        JavaString path(env,model), libs(env,libDir);
        auto detector = std::make_unique<Detector>();
        detector->open(path.chars,libs.chars);
        return reinterpret_cast<jlong>(detector.release());
    } catch (const std::exception& e) { fail(env,e); return 0; }
}

extern "C" JNIEXPORT jfloatArray JNICALL
Java_org_note20_yolo_NativeDetector_nv21(JNIEnv* env,jclass,jlong handle,jbyteArray frame,jint w,jint h,jint rotation) {
    return infer(env,handle,frame,w,h,rotation,true);
}

extern "C" JNIEXPORT jfloatArray JNICALL
Java_org_note20_yolo_NativeDetector_fixture(JNIEnv* env,jclass,jlong handle,jbyteArray frame,jint w,jint h) {
    return infer(env,handle,frame,w,h,0,false);
}

extern "C" JNIEXPORT void JNICALL
Java_org_note20_yolo_NativeDetector_close(JNIEnv*,jclass,jlong handle) {
    delete reinterpret_cast<Detector*>(handle);
}

extern "C" JNIEXPORT void JNICALL
Java_org_note20_yolo_NativeDetector_setActive(JNIEnv* env,jclass,jlong handle,jboolean active) {
    try {
        if (!handle) throw std::invalid_argument("Invalid detector");
        reinterpret_cast<Detector*>(handle)->setActive(active);
    } catch (const std::exception& e) { fail(env,e); }
}
