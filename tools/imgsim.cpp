// imgsim in.bmp out.bmp stock : an ordinary (sRGB) photo through a film stock, for looks that need daylight scenes.
// The BMP is taken as display sRGB, linearised, moved to Rec.2020 and developed with scene EV 12 (daylight).
#include "grain_core.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
void writeBmpRGBA(const std::string& path, const uint8_t* rgba, int w, int h);
int main(int argc, char** argv) {
    std::ifstream f(argv[1], std::ios::binary);
    std::vector<uint8_t> d((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    int off, w, h; short bpp;
    memcpy(&off, &d[10], 4); memcpy(&w, &d[18], 4); memcpy(&h, &d[22], 4); memcpy(&bpp, &d[28], 2);
    bool flip = h > 0; h = std::abs(h);
    int bytes = bpp / 8, rs = (w * bytes + 3) & ~3;
    std::vector<float> rgb((size_t)w * h * 3);
    static const float to2020[9] = {0.6274f, 0.3293f, 0.0433f, 0.0691f, 0.9195f, 0.0114f, 0.0164f, 0.0880f, 0.8956f};
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        const uint8_t* p = &d[off + (size_t)(flip ? h - 1 - y : y) * rs + x * bytes];
        float c[3];
        for (int k = 0; k < 3; k++) { float v = p[2 - k] / 255.f; c[k] = v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f); }
        for (int k = 0; k < 3; k++) rgb[((size_t)y * w + x) * 3 + k] = to2020[k * 3] * c[0] + to2020[k * 3 + 1] * c[1] + to2020[k * 3 + 2] * c[2];
    }
    gc::Look L; L.stock = argc > 3 ? atoi(argv[3]) : 2; L.ev100 = 12; L.noiseSd = 0.0004f; // a clean daylight capture
    if (const char* e = getenv("LOOK_GRAIN")) L.grain = atof(e);
    if (const char* e = getenv("LOOK_HAL")) L.halation = atof(e);
    std::vector<float> nir;
    if (const char* nm = getenv("NIRMAP")) { // "file w h": float32 stops map from the neural estimator
        char path[512]; int mw, mh;
        if (sscanf(nm, "%511s %d %d", path, &mw, &mh) == 3) {
            nir.resize((size_t)mw * mh);
            std::ifstream nf(path, std::ios::binary); nf.read((char*)nir.data(), nir.size() * 4);
            L.nirMap = nir.data(); L.nirW = mw; L.nirH = mh;
        }
    }
    std::vector<uint8_t> out((size_t)w * h * 4); int ow, oh;
    gc::developRGB(rgb, w, h, L, out.data(), &ow, &oh);
    writeBmpRGBA(argv[2], out.data(), ow, oh);
}
