#pragma once

#include <array>
#include <cstdint>
#include <vector>

struct ResizePlan {
    int sourceW = 0, sourceH = 0, angle = -1, side = 0;
    int width = 0, height = 0;
    float scale = 0;
    struct Sample {
        int a, b, c, d, uv;
        int wx, wy;
    };
    std::vector<Sample> samples;
    void configure(int w, int h, int rotation, int modelSide);
    void write(const uint8_t* source, bool nv21, const std::array<uint8_t, 256>& quantize,
               uint8_t* destination) const;
};
