#include "engine.hpp"
#include "DSP/QnnDspCommon.h"
#include "QnnTypeMacros.hpp"
#include <android/log.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace {
constexpr float threshold = 0.30f;
constexpr int strides[] = {8, 16, 32};
void check(Qnn_ErrorHandle_t code, const char* operation) {
    if (code != QNN_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " QNN error " + std::to_string(code));
    }
}

void qnnLog(const char* fmt, QnnLog_Level_t, uint64_t, va_list args) {
    __android_log_vprint(ANDROID_LOG_WARN, "Note20Qnn", fmt, args);
}

void freeTensorInfo(Qnn_Tensor_t* tensors, uint32_t count) {
    for (uint32_t i=0; i<count; ++i) {
        auto& t = tensors[i];
        free(const_cast<char*>(QNN_TENSOR_GET_NAME(t)));
        free(QNN_TENSOR_GET_DIMENSIONS(t));
        free(QNN_TENSOR_GET_IS_DYNAMIC_DIMENSIONS(t));
        auto quant = QNN_TENSOR_GET_QUANT_PARAMS(t);
        if (quant.quantizationEncoding == QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET)
            free(quant.axisScaleOffsetEncoding.scaleOffset);
    }
    free(tensors);
}

float overlap(const Detections& a, const Detections& b) {
    const float w = std::max(0.f, std::min(a.right, b.right) - std::max(a.left,b.left));
    const float h = std::max(0.f, std::min(a.bottom,b.bottom) - std::max(a.top,b.top));
    const float intersection = w * h;
    return intersection / ((a.right-a.left)*(a.bottom-a.top) +
            (b.right-b.left)*(b.bottom-b.top) - intersection);
}
}

void Detector::TensorData::bind(Qnn_Tensor_t& t, int height, int width, int channels) {
    auto dims = QNN_TENSOR_GET_DIMENSIONS(t);
    auto q = QNN_TENSOR_GET_QUANT_PARAMS(t);
    if (!validateTensorVersion(t) || QNN_TENSOR_GET_RANK(t) != 4 || !dims ||
        dims[0] != 1 || int(dims[1]) != height || int(dims[2]) != width || int(dims[3]) != channels ||
        QNN_TENSOR_GET_DATA_TYPE(t) != QNN_DATATYPE_UFIXED_POINT_8 ||
        q.quantizationEncoding != QNN_QUANTIZATION_ENCODING_SCALE_OFFSET ||
        !(q.scaleOffsetEncoding.scale > 0)) {
        throw std::runtime_error(std::string("Unexpected quantization or NHWC dimensions: ") + QNN_TENSOR_GET_NAME(t));
    }
    scale = q.scaleOffsetEncoding.scale;
    offset = q.scaleOffsetEncoding.offset;
    bytes.resize(size_t(height) * width * channels);
    Qnn_ClientBuffer_t buf{bytes.data(), uint32_t(bytes.size())};
    QNN_TENSOR_SET_MEM_TYPE(t, QNN_TENSORMEMTYPE_RAW);
    QNN_TENSOR_SET_CLIENT_BUF(t, buf);
}

void Detector::requestPerformance() {
    QnnDevice_Infrastructure_t infra = nullptr;
    if (!api.deviceGetInfrastructure || api.deviceGetInfrastructure(&infra) != QNN_SUCCESS || !infra)
        return;
    perf = reinterpret_cast<QnnDspDevice_Infrastructure_t*>(infra);
    if (perf->createPowerConfigId(&powerId) != QNN_SUCCESS) return;
    hasPowerId = true;
    QnnDspPerfInfrastructure_PowerConfig_t dcvs{}, mode{}, corner{}, latency{};
    dcvs.config = QNN_DSP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_ENABLE;
    dcvs.dcvsEnableConfig = 0;
    mode.config = QNN_DSP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_POWER_MODE;
    mode.dcvsPowerModeConfig = QNN_DSP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
    corner.config = QNN_DSP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_VOLTAGE_CORNER;
    corner.dcvsVoltageCornerTargetConfig = DCVS_VOLTAGE_VCORNER_TURBO;
    latency.config = QNN_DSP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY;
    latency.rpcControlLatencyConfig = 100;
    const QnnDspPerfInfrastructure_PowerConfig_t* options[] = {&dcvs, &mode, &corner, &latency, nullptr};
    auto status = perf->setPowerConfig(powerId, options);
    __android_log_print(ANDROID_LOG_INFO, "Note20Qnn", "DSP power vote status=%llu", (unsigned long long)status);
}

void Detector::setActive(bool active) {
    if (active && !hasPowerId) requestPerformance();
    if (!active && hasPowerId) {
        check(perf->destroyPowerConfigId(powerId), "destroyPowerConfigId");
        hasPowerId = false;
    }
}

void Detector::open(const char* modelPath, const char* libDir) {
    const std::string search = std::string(libDir) + ";/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/dsp";
    if (setenv("ADSP_LIBRARY_PATH", search.c_str(), 1) != 0) throw std::runtime_error("ADSP_LIBRARY_PATH");
    const QnnInterface_t** backends = nullptr;
    const QnnSystemInterface_t** systems = nullptr;
    uint32_t count = 0;
    check(QnnInterface_getProviders(&backends, &count), "QnnInterface_getProviders");
    if (!count || backends[0]->backendId != QNN_BACKEND_ID_DSP) throw std::runtime_error("DSP backend unavailable");
    const QnnInterface_t* provider = backends[0];
    api = provider->QNN_INTERFACE_VER_NAME;
    check(QnnSystemInterface_getProviders(&systems, &count), "QnnSystemInterface_getProviders");
    if (!count) throw std::runtime_error("QNN system interface unavailable");
    sys = systems[0]->QNN_SYSTEM_INTERFACE_VER_NAME;
    check(api.logCreate(qnnLog, QNN_LOG_LEVEL_WARN, &logger), "logCreate");
    check(api.backendCreate(logger, nullptr, &backend), "DSP backendCreate");
    requestPerformance();
    check(api.contextCreate(backend, nullptr, nullptr, &context), "contextCreate");
    check(sys.systemDlcCreateFromFile(nullptr, modelPath, &dlc), "systemDlcCreateFromFile");
    check(sys.systemDlcComposeGraphs(dlc, nullptr, 0, backend, context, *provider,
          QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1, &graphInfo, &graphCount), "systemDlcComposeGraphs");
    if (graphCount != 1 || graphInfo[0].version != QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1)
        throw std::runtime_error("Expected one YOLOX graph");
    auto& meta = graphInfo[0].graphInfoV1;
    if (meta.numGraphInputs != 1 || meta.numGraphOutputs != 9)
        throw std::runtime_error("Expected one image input and nine detection heads");
    check(api.graphRetrieve(context, meta.graphName, &graph), "graphRetrieve");
    check(api.graphFinalize(graph, nullptr, nullptr), "graphFinalize");
    auto& in = meta.graphInputs[0];
    if (QNN_TENSOR_GET_RANK(in) != 4) throw std::runtime_error("Expected NHWC image");
    side = int(QNN_TENSOR_GET_DIMENSIONS(in)[1]);
    if (side < 32 || side > 1024 || side % 32 != 0) throw std::runtime_error("Invalid input resolution");
    input.bind(in,side,side,3);
    for (int value=0; value<256; ++value) {
        pixelLut[value] = uint8_t(std::clamp(int(std::lround(value / input.scale)) - input.offset, 0, 255));
    }
    for (size_t s=0; s<heads.size(); ++s) {
        Head& h = heads[s];
        h.grid = side/strides[s];
        for (uint32_t i=0; i<meta.numGraphOutputs; ++i) {
            Qnn_Tensor_t& tensor = meta.graphOutputs[i];
            std::string name = QNN_TENSOR_GET_NAME(tensor), suffix = std::to_string(strides[s]);
            if (name == "reg"+suffix) h.reg.bind(tensor,h.grid,h.grid,4);
            if (name == "obj"+suffix) h.obj.bind(tensor,h.grid,h.grid,1);
            if (name == "cls"+suffix) h.cls.bind(tensor,h.grid,h.grid,80);
        }
        if (h.reg.bytes.empty() || h.obj.bytes.empty() || h.cls.bytes.empty())
            throw std::runtime_error("Missing outputs for stride " + std::to_string(strides[s]));
    }
    __android_log_print(ANDROID_LOG_INFO, "Note20Qnn", "Backend=QnnDsp id=%u graph=%s side=%d outputs=%u",
                        provider->backendId, meta.graphName, side, meta.numGraphOutputs);
}

Detector::~Detector() {
    if (graphInfo) {
        for (uint32_t i=0; i<graphCount; ++i) {
            auto& g = graphInfo[i].graphInfoV1;
            freeTensorInfo(g.graphInputs, g.numGraphInputs);
            freeTensorInfo(g.graphOutputs, g.numGraphOutputs);
            free(const_cast<char*>(g.graphName));
        }
        free(graphInfo);
    }
    if (dlc) sys.systemDlcFree(dlc);
    if (context) api.contextFree(context, nullptr);
    if (hasPowerId) perf->destroyPowerConfigId(powerId);
    if (backend) api.backendFree(backend);
    if (logger) api.logFree(logger);
}

void Detector::prepare(const uint8_t* source, int w, int h, int rotation, bool nv21) {
    plan.configure(w,h,rotation,side);
    plan.write(source,nv21,pixelLut,input.bytes.data());
}

std::vector<Detections> Detector::run() {
    auto& g = graphInfo[0].graphInfoV1;
    check(api.graphExecute(graph,g.graphInputs,g.numGraphInputs,g.graphOutputs,g.numGraphOutputs,
                           nullptr,nullptr), "DSP graphExecute");
    std::vector<Detections> candidates, selected;
    for (size_t level=0; level<heads.size(); ++level) {
        const Head& h = heads[level];
        float factor = strides[level] / plan.scale;
        for (int i=0; i<h.grid*h.grid; ++i) {
            float objectness = h.obj.value(i);
            if (objectness < threshold) continue;
            const auto first = h.cls.bytes.data() + i*80;
            int label = int(std::max_element(first,first+80)-first);
            float score = objectness * h.cls.value(i*80 + label);
            if (score < threshold) continue;
            float cx = (h.reg.value(i*4) + i%h.grid)*factor;
            float cy = (h.reg.value(i*4+1) + i/h.grid)*factor;
            float w2 = std::exp(h.reg.value(i*4+2))*factor*0.5f;
            float h2 = std::exp(h.reg.value(i*4+3))*factor*0.5f;
            candidates.push_back({cx-w2,cy-h2,cx+w2,cy+h2,score,label});
        }
    }
    std::stable_sort(candidates.begin(), candidates.end(),
           [](const Detections& a, const Detections& b){ return a.score > b.score; });
    for (const auto& box : candidates) {
        if (std::none_of(selected.begin(),selected.end(),[&](const auto& other){ return overlap(box,other) > 0.30f; }))
            selected.push_back(box);
    }
    return selected;
}
