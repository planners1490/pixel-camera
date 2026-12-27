// Self-check for gc::recoverHighlights: lamps at 100x and 1000x the clip, short frames shifted by hand shake.
// Build: clang++ -std=c++17 -O3 -Iapp/src/main/cpp tools/hdr_test.cpp app/src/main/cpp/grain_core.cpp
#include "grain_core.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
int main() {
    const int w = 1600, h = 1200;
    gc::RawInfo in; in.w = w; in.h = h; in.white = 1023;
    for (int p = 0; p < 4; p++) { in.black[p] = 64; in.noiseS[p] = 0.002f; in.noiseO[p] = 1e-5f; }
    auto scene = [&](float x, float y) {
        float v = 0.05f + 0.3f * (x / w);                                     // ramp, never clipped
        if (std::hypot(x - 400, y - 300) < 12) v = 100;                      // lamp A
        if (std::hypot(x - 1200, y - 800) < 8) v = 200;                      // lamp B (under the 256x bracket clip)
        if (x > 700 && x < 900 && y > 500 && y < 700) v = 1.6f;               // lit wall just over clip
        return v;
    };
    std::mt19937 rng(1); std::normal_distribution<float> nd;
    auto frame = [&](float ratio, int sx, int sy) {
        std::vector<uint16_t> f((size_t)w * h);
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            float v = scene(x + sx, y + sy) / ratio;
            v += nd(rng) * std::sqrt(0.002f * std::max(v, 0.f) + 1e-5f);
            f[(size_t)y * w + x] = (uint16_t)std::clamp(std::lround(v * 959 + 64), 0L, 1023L);
        }
        return f;
    };
    auto base = frame(1, 0, 0), s1 = frame(16, 6, -4), s2 = frame(256, 8, -6); // shakes are even (CFA phase)
    std::vector<float> m((size_t)w * h);
    const uint16_t* bp = base.data(); int bs = w;
    gc::mergeBurst(&bp, &bs, 1, in, m.data());
    const uint16_t* sp[2] = {s1.data(), s2.data()}; int ss[2] = {w, w}; float r[2] = {16, 256};
    gc::recoverHighlights(m.data(), sp, ss, r, 2, in);
    auto at = [&](int x, int y) { double s = 0; for (int j = -2; j < 2; j++) for (int i = -2; i < 2; i++) s += m[(size_t)(y + j) * w + x + i]; return s / 16; };
    double a = at(400, 300), b = at(1200, 800), c = at(800, 600), d = at(200, 900);
    printf("lamp A %.1f (100)  lamp B %.1f (200)  wall %.2f (1.6)  ramp %.3f (%.3f)  hdrMax %.0f\n", a, b, c, d, scene(200, 900), in.hdrMax);
    assert(std::fabs(a / 100 - 1) < 0.15 && std::fabs(b / 200 - 1) < 0.2 && std::fabs(c / 1.6 - 1) < 0.1 && std::fabs(d / scene(200, 900) - 1) < 0.1);
    puts("OK");
}
