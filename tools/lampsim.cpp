// Synthetic light sources through the film model, to fit halation against measured reference halos.
// Rows: core radius 0.05 / 0.12 / 0.22 mm; columns: brightness 200 .. 20000 x mid grey (a street lamp is 1e4-1e5 x a night scene's mid grey). Writes lamps.bmp.
#include "grain_core.h"
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>
void writeBmpRGBA(const std::string& path, const uint8_t* rgba, int w, int h);
int main(int argc, char** argv) {
    const int w = 2048, h = 1536; const float pxmm = w / 36.f;
    std::vector<float> rgb((size_t)w * h * 3);
    const float bg = argc > 2 ? atof(argv[2]) : 0.004f;
    const float rad[3] = {0.05f, 0.12f, 0.22f}, br[5] = {200, 600, 2000, 6000, 20000};
    const float col[3] = {0.85f, 1.05f, 1.35f}; // white LED seen with tungsten balance
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        float* p = &rgb[((size_t)y * w + x) * 3];
        float v = bg;
        if (y > 1150) v = 0.01f * std::exp2(5.5f * x / w); // ramp strip: keeps the scanner levels sane
        p[0] = v; p[1] = v * 0.9f; p[2] = v * 0.8f;
        for (int r = 0; r < 3; r++) for (int c = 0; c < 5; c++) {
            float cx = 220 + 400 * c, cy = 200 + 370 * r, d = std::hypot(x - cx, y - cy) / pxmm;
            float a = std::clamp((rad[r] - d) * pxmm + 0.5f, 0.f, 1.f);
            if (a > 0) for (int k = 0; k < 3; k++) p[k] += a * (0.18f * br[c] * col[k] - p[k]);
        }
    }
    gc::Look L; L.stock = 1; L.grain = 0;
    std::vector<uint8_t> out((size_t)w * h * 4); int ow, oh;
    gc::developRGB(rgb, w, h, L, out.data(), &ow, &oh);
    writeBmpRGBA(argv[1], out.data(), ow, oh);
}
