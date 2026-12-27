// neutral ramp through developRGB: prints output sRGB per stop (mid grey = 0)
#include "grain_core.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
int main(int argc, char** argv) {
    const int B = 24, n = 33, w = B * n, h = 64;
    std::vector<float> rgb((size_t)w * h * 3);
    float tint[3] = {1, 1, 1};
    if (argc > 3) { tint[0] = atof(argv[1]); tint[1] = atof(argv[2]); tint[2] = atof(argv[3]); }
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) for (int c = 0; c < 3; c++)
        rgb[((size_t)y * w + x) * 3 + c] = 0.18f * std::exp2(-8 + 0.5f * (x / B)) * tint[c];
    gc::Look L; L.stock = getenv("STOCK") ? atoi(getenv("STOCK")) : 1; L.grain = 0; L.halation = 0;
    std::vector<uint8_t> out((size_t)w * h * 4); int ow, oh;
    gc::developRGB(rgb, w, h, L, out.data(), &ow, &oh);
    for (int i = 0; i < n; i += 2) { const uint8_t* q = &out[((size_t)32 * w + i * B + B / 2) * 4]; printf("%5.1f  %3d %3d %3d\n", -8 + 0.5f * i, q[0], q[1], q[2]); }
}
