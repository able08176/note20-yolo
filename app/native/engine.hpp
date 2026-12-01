#pragma once
#include "pixels.hpp"
#include "QnnInterface.h"
#include "System/QnnSystemInterface.h"
#include "DSP/QnnDspDevice.h"

#include <string>
#include <vector>

struct Detections {
    float left, top, right, bottom, score;
    int label;
};

class Detector {
public:
    void open(const char* modelPath, const char* libDir);
    ~Detector();
    void setActive(bool active);
    void prepare(const uint8_t* frame, int w, int h, int rotation, bool nv21);
    std::vector<Detections> run();
private:
    struct TensorData {
        std::vector<uint8_t> bytes;
        float scale = 0;
        int offset = 0;
        void bind(Qnn_Tensor_t& tensor, int height, int width, int channels);
        float value(int i) const { return (int(bytes[i]) + offset) * scale; }
    };
    struct Head {
        int grid = 0;
        TensorData reg, obj, cls;
    };
    void requestPerformance();
    QNN_INTERFACE_VER_TYPE api{};
    QNN_SYSTEM_INTERFACE_VER_TYPE sys{};
    Qnn_LogHandle_t logger = nullptr;
    Qnn_BackendHandle_t backend = nullptr;
    Qnn_ContextHandle_t context = nullptr;
    Qnn_GraphHandle_t graph = nullptr;
    QnnSystemDlc_Handle_t dlc = nullptr;
    QnnSystemContext_GraphInfo_t* graphInfo = nullptr;
    uint32_t graphCount = 0;
    QnnDspDevice_Infrastructure_t* perf = nullptr;
    uint32_t powerId = 0;
    bool hasPowerId = false;
    int side = 0;
    ResizePlan plan;
    TensorData input;
    std::array<uint8_t, 256> pixelLut{};
    std::array<Head, 3> heads;
};
