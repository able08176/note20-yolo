#include "pixels.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {
struct Axis {
    int lo, hi, weight;
};

Axis axis(int dst, int srcSize, int dstSize) {
    float location = float((dst + 0.5) * (double(srcSize) / dstSize) - 0.5);
    location = std::clamp(location, 0.f, float(srcSize - 1));
    int lo = int(location);
    return {lo, std::min(lo + 1, srcSize - 1), int(std::lrint((location - lo) * 2048.f))};
}

int interpolate(int a, int b, int c, int d, int wx, int wy) {
    // Two 11-bit interpolation weights, with OpenCV INTER_LINEAR's 8-bit rounding.
    int top = (a * (2048 - wx) + b * wx) >> 4;
    int bottom = (c * (2048 - wx) + d * wx) >> 4;
    return (((top * (2048 - wy)) >> 16) + ((bottom * wy) >> 16) + 2) >> 2;
}
}

void ResizePlan::configure(int w, int h, int rotation, int modelSide) {
    if (w == sourceW && h == sourceH && angle == rotation && side == modelSide) return;
    if (w <= 0 || h <= 0 || w > 16384 || h > 16384 || modelSide < 1 ||
        (rotation != 0 && rotation != 90 && rotation != 180 && rotation != 270)) {
        throw std::invalid_argument("Invalid camera frame dimensions or rotation");
    }
    sourceW = w; sourceH = h; angle = rotation; side = modelSide;
    const bool swap = rotation == 90 || rotation == 270;
    int uprightW = swap ? h : w, uprightH = swap ? w : h;
    double ratio = double(side) / std::max(uprightW, uprightH);
    scale = float(ratio);
    width = std::max(1, int(uprightW * ratio));
    height = std::max(1, int(uprightH * ratio));
    samples.resize(width * height);
    auto index = [=](int x, int y) {
        switch (rotation) {
            case 90: return (h - 1 - x) * w + y;
            case 180: return (h - 1 - y) * w + w - 1 - x;
            case 270: return x * w + w - 1 - y;
            default: return y * w + x;
        }
    };
    for (int y = 0; y < height; ++y) {
        Axis sy = axis(y, uprightH, height);
        for (int x = 0; x < width; ++x) {
            Axis sx = axis(x, uprightW, width);
            int nearest = index(sx.weight < 1024 ? sx.lo : sx.hi, sy.weight < 1024 ? sy.lo : sy.hi);
            int uv = w * h + ((nearest / w) / 2) * w + ((nearest % w) & ~1);
            samples[y * width + x] = {index(sx.lo, sy.lo), index(sx.hi, sy.lo),
                                       index(sx.lo, sy.hi), index(sx.hi, sy.hi), uv,
                                       sx.weight, sy.weight};
        }
    }
}

void ResizePlan::write(const uint8_t* source, bool nv21, const std::array<uint8_t, 256>& lut,
                       uint8_t* destination) const {
    std::fill_n(destination, side * side * 3, lut[114]);
    for (int y = 0; y < height; ++y) {
        uint8_t* out = destination + y * side * 3;
        const Sample* row = samples.data() + y * width;
        for (int x = 0; x < width; ++x, out += 3) {
            const Sample& s = row[x];
            if (nv21) {
                int luma = interpolate(source[s.a], source[s.b], source[s.c], source[s.d], s.wx, s.wy);
                int l = 298 * std::max(luma - 16, 0) + 128;
                int v = source[s.uv] - 128, u = source[s.uv + 1] - 128;
                out[0] = lut[std::clamp((l + 516 * u) >> 8, 0, 255)];
                out[1] = lut[std::clamp((l - 100 * u - 208 * v) >> 8, 0, 255)];
                out[2] = lut[std::clamp((l + 409 * v) >> 8, 0, 255)];
            } else {
                for (int ch = 0; ch < 3; ++ch) {
                    out[ch] = lut[interpolate(source[3*s.a+ch], source[3*s.b+ch],
                                              source[3*s.c+ch], source[3*s.d+ch], s.wx, s.wy)];
                }
            }
        }
    }
}
