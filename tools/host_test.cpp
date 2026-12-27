// Mac self-check for the C++ core: synthesizes a noisy, shifted RAW burst from a photo,
// asserts the merge beats a single frame, and writes developed BMPs for eyeballing.
// usage: host_test in.bmp outdir
#include "../app/src/main/cpp/grain_core.h"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

static std::vector<uint8_t> readBmp(const char* path, int& w, int& h) {
    FILE* f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    std::vector<uint8_t> file;
    uint8_t buf[65536];
    for (size_t n; (n = fread(buf, 1, sizeof buf, f)) > 0;) file.insert(file.end(), buf, buf + n);
    fclose(f);
    auto u32 = [&](int o) { return file[o] | file[o + 1] << 8 | file[o + 2] << 16 | (uint32_t)file[o + 3] << 24; };
    uint32_t off = u32(10);
    w = (int)u32(18);
    int hh = (int)u32(22), bpp = file[28] | file[29] << 8;
    h = std::abs(hh);
    int Bpp = bpp / 8, stride = (w * Bpp + 3) & ~3;
    std::vector<uint8_t> rgb((size_t)w * h * 3);
    for (int y = 0; y < h; y++) {
        const uint8_t* row = &file[off + (size_t)(hh > 0 ? h - 1 - y : y) * stride];
        for (int x = 0; x < w; x++)
            for (int c = 0; c < 3; c++) rgb[((size_t)y * w + x) * 3 + c] = row[x * Bpp + 2 - c];
    }
    return rgb;
}

void writeBmpRGBA(const std::string& path, const uint8_t* rgba, int w, int h) {
#define writeBmp writeBmpRGBA
    int stride = (w * 3 + 3) & ~3;
    std::vector<uint8_t> f(54 + (size_t)stride * h, 0);
    auto p32 = [&](int o, uint32_t v) { for (int i = 0; i < 4; i++) f[o + i] = v >> (8 * i); };
    f[0] = 'B'; f[1] = 'M'; p32(2, (uint32_t)f.size()); p32(10, 54); p32(14, 40); p32(18, w); p32(22, h);
    f[26] = 1; f[28] = 24;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            for (int c = 0; c < 3; c++) f[54 + (size_t)(h - 1 - y) * stride + x * 3 + 2 - c] = rgba[((size_t)y * w + x) * 4 + c];
    FILE* o = fopen(path.c_str(), "wb");
    fwrite(f.data(), 1, f.size(), o);
    fclose(o);
}

template <class F> static void parallel_rows(int n, F f) {
    std::vector<std::thread> ts;
    int T = 10;
    for (int t = 0; t < T; t++) ts.emplace_back([&, t] { for (int i = t; i < n; i += T) f(i); });
    for (auto& t : ts) t.join();
}

static double ms(std::chrono::steady_clock::time_point a) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
}

#ifndef NO_MAIN
int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: host_test in.bmp outdir\n"); return 2; }
    int w, h;
    auto src = readBmp(argv[1], w, h);
    w &= ~1; h &= ~1;
    std::string out = argv[2];
    printf("image %dx%d\n", w, h);

    gc::RawInfo info;
    info.w = w; info.h = h; info.cfa = 0; info.white = 1023;
    for (int p = 0; p < 4; p++) { info.black[p] = 64; info.noiseS[p] = 2e-3f; info.noiseO[p] = 2e-5f; }

    // clean linear Bayer, 1 stop under (scene max ~0.5 of white)
    std::vector<float> clean((size_t)w * h);
    auto lin = [](uint8_t v) { float s = v / 255.f; return s <= 0.04045f ? s / 12.92f : std::pow((s + 0.055f) / 1.055f, 2.4f); };
    const int col[4] = {0, 1, 1, 2};
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            clean[(size_t)y * w + x] = 0.5f * lin(src[((size_t)y * w + x) * 3 + col[(y & 1) * 2 + (x & 1)]]);

    // burst: global even shifts + Poisson-Gaussian noise
    const int n = 8;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd;
    std::vector<std::vector<uint16_t>> frames(n, std::vector<uint16_t>((size_t)w * h));
    for (int f = 0; f < n; f++) {
        int sx = f ? (int)(rng() % 13) - 6 : 0, sy = f ? (int)(rng() % 13) - 6 : 0;
        sx *= 2; sy *= 2;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                float v = clean[(size_t)std::clamp(y + sy, 0, h - 1) * w + std::clamp(x + sx, 0, w - 1)];
                v += nd(rng) * std::sqrt(2e-3f * v + 2e-5f);
                frames[f][(size_t)y * w + x] = (uint16_t)std::clamp(std::lround(64 + v * (1023 - 64)), 0L, 1023L);
            }
    }
    std::vector<const uint16_t*> ptrs;
    std::vector<int> strides(n, w);
    for (auto& f : frames) ptrs.push_back(f.data());

    auto psnr = [&](const std::vector<float>& a) {
        double se = 0; size_t k = 0;
        for (int y = 32; y < h - 32; y++)
            for (int x = 32; x < w - 32; x++) { double d = a[(size_t)y * w + x] - clean[(size_t)y * w + x]; se += d * d; k++; }
        return 10 * std::log10(0.25 / (se / k));
    };
    std::vector<float> single((size_t)w * h), merged((size_t)w * h);
    gc::normalize(ptrs[0], w, info, single.data());
    auto t = std::chrono::steady_clock::now();
    gc::mergeBurst(ptrs.data(), strides.data(), n, info, merged.data());
    printf("merge %d frames: %.0f ms\n", n, ms(t));
    double p1 = psnr(single), pm = psnr(merged);
    printf("PSNR single %.2f dB, merged %.2f dB (+%.2f)\n", p1, pm, pm - p1);
    if (pm - p1 < 4) { fprintf(stderr, "FAIL: merge gain below 4 dB\n"); return 1; }

    std::vector<uint16_t> raw16((size_t)w * h);
    gc::toRaw16(merged.data(), info, raw16.data());

    std::vector<uint8_t> rgba((size_t)w * h * 4);
    int ow, oh;
    gc::Look look;
    t = std::chrono::steady_clock::now();
    gc::develop(merged.data(), info, look, rgba.data(), &ow, &oh);
    printf("develop: %.0f ms\n", ms(t));
    writeBmp(out + "/merged.bmp", rgba.data(), ow, oh);
    gc::develop(single.data(), info, look, rgba.data(), &ow, &oh);
    writeBmp(out + "/single.bmp", rgba.data(), ow, oh);
    gc::develop(clean.data(), info, look, rgba.data(), &ow, &oh);
    writeBmp(out + "/clean.bmp", rgba.data(), ow, oh);
    look.rotation = 90;
    gc::develop(clean.data(), info, look, rgba.data(), &ow, &oh);
    assert(ow == h && oh == w);
    writeBmp(out + "/clean_rot90.bmp", rgba.data(), ow, oh);
    // --- 2x super-resolution. Ground truth = the photo itself (HR); frames = HR shifted by whole
    // HR pixels (= half sensor pixels), 2x box-downsampled, mosaicked, noisy.
    {
        int W = (w / 2) & ~1, H = (h / 2) & ~1;
        // resolution chart (Siemens stars + zone plate) with detail beyond the sensor's Nyquist,
        // 4x4 supersampled; a soft photo can't show what super-resolution recovers
        std::vector<float> hr((size_t)w * h * 3);
        auto chart = [&](float x, float y, float* c) {
            float cx = w / 2.f, cy = h / 2.f;
            float v;
            if (x < cx) { // two Siemens stars, 90 spokes
                float sx = x < cx - w / 8.f ? cx - w * 3 / 16.f : cx - w / 16.f;
                float a = std::atan2(y - cy, x - sx), r = std::hypot(x - sx, y - cy);
                v = r < h / 5.f ? (std::sin(a * 90) > 0 ? 0.45f : 0.03f) : 0.2f;
                c[0] = v; c[1] = v * (x < cx - w / 8.f ? 1.f : 0.6f); c[2] = v * 0.8f;
            } else { // zone plate
                float dx = x - cx * 1.25f, dy = y - cy;
                v = 0.24f + 0.2f * std::cos((dx * dx + dy * dy) * 0.0012f);
                c[0] = c[1] = c[2] = v;
            }
        };
        parallel_rows(h, [&](int y) {
            for (int x = 0; x < w; x++) {
                float acc[3] = {}, c[3];
                for (int j = 0; j < 4; j++)
                    for (int i = 0; i < 4; i++) { chart(x + (i + 0.5f) / 4, y + (j + 0.5f) / 4, c); for (int k = 0; k < 3; k++) acc[k] += c[k] / 16; }
                for (int k = 0; k < 3; k++) hr[((size_t)y * w + x) * 3 + k] = acc[k];
            }
        });
        gc::RawInfo li = info;
        li.w = W; li.h = H;
        std::vector<std::vector<uint16_t>> lf(n, std::vector<uint16_t>((size_t)W * H));
        for (int f = 0; f < n; f++) {
            int sx = f ? (int)(rng() % 11) - 5 : 0, sy = f ? (int)(rng() % 11) - 5 : 0;
            if (getenv("GRAIN_DEBUG")) fprintf(stderr, "frame %d true shift HR (%d,%d) -> plane d=(%.2f,%.2f)\n", f, sx, sy, -sx / 4.0, -sy / 4.0);
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++) {
                    int c = col[(y & 1) * 2 + (x & 1)];
                    float v = 0;
                    for (int j = 0; j < 2; j++)
                        for (int i = 0; i < 2; i++)
                            v += hr[((size_t)std::clamp(2 * y + j + sy, 0, h - 1) * w + std::clamp(2 * x + i + sx, 0, w - 1)) * 3 + c];
                    v = v / 4 + (getenv("GRAIN_NONOISE") ? 0.f : nd(rng) * std::sqrt(2e-3f * v / 4 + 2e-5f));
                    lf[f][(size_t)y * W + x] = (uint16_t)std::clamp(std::lround(64 + v * (1023 - 64)), 0L, 1023L);
                }
        }
        std::vector<const uint16_t*> lp;
        for (auto& f : lf) lp.push_back(f.data());
        std::vector<int> ls(n, W);
        const int cx0 = (W / 4) & ~1, cy0 = (H / 4) & ~1;
        static const float M[9] = {0.6274f, 0.3293f, 0.0433f, 0.0691f, 0.9195f, 0.0114f, 0.0164f, 0.0880f, 0.8956f};
        auto gt = [&](int ox, int oy, int c) {
            const float* p = &hr[((size_t)(2 * cy0 + oy) * w + 2 * cx0 + ox) * 3];
            return M[c * 3] * p[0] + M[c * 3 + 1] * p[1] + M[c * 3 + 2] * p[2];
        };
        auto psnr3 = [&](const std::vector<float>& a) {
            double se = 0; size_t k = 0;
            for (int y = 24; y < H - 24; y++)
                for (int x = 24; x < W - 24; x++)
                    for (int c = 0; c < 3; c++) { double d = a[((size_t)y * W + x) * 3 + c] - gt(x, y, c); se += d * d; k++; }
            return 10 * std::log10(0.25 / (se / k));
        };
        std::vector<float> sr((size_t)W * H * 3), base((size_t)W * H * 3), lin3((size_t)W * H * 3), m((size_t)W * H);
        // baseline: merged burst, demosaic, bilinear 2x upscale of the same crop
        gc::mergeBurst(lp.data(), ls.data(), n, li, m.data());
        int srn = getenv("SRN") ? atoi(getenv("SRN")) : n;
        t = std::chrono::steady_clock::now();
        gc::superRes2x(lp.data(), ls.data(), srn, li, m.data(), sr.data());
        printf("superRes2x %dx%d: %.0f ms\n", W, H, ms(t));
        gc::sceneLinear(m.data(), li, lin3.data());
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                float X = cx0 + (x + 0.5f) * 0.5f - 0.5f, Y = cy0 + (y + 0.5f) * 0.5f - 0.5f;
                int x0 = (int)X, y0 = (int)Y;
                float fx = X - x0, fy = Y - y0;
                for (int c = 0; c < 3; c++) {
                    auto L = [&](int xx, int yy) { return lin3[((size_t)yy * W + xx) * 3 + c]; };
                    base[((size_t)y * W + x) * 3 + c] = (L(x0, y0) * (1 - fx) + L(x0 + 1, y0) * fx) * (1 - fy) + (L(x0, y0 + 1) * (1 - fx) + L(x0 + 1, y0 + 1) * fx) * fy;
                }
            }
        if (getenv("GRAIN_DEBUG")) // sanity: ground truth must register best at zero offset
            for (int oy2 = -1; oy2 <= 1; oy2++)
                for (int ox2 = -1; ox2 <= 1; ox2++) {
                    double se = 0; size_t k = 0;
                    for (int y = 24; y < H - 24; y++)
                        for (int x = 24; x < W - 24; x++)
                            for (int c = 0; c < 3; c++) { double d = base[((size_t)y * W + x) * 3 + c] - gt(x + ox2, y + oy2, c); se += d * d; k++; }
                    fprintf(stderr, "gt offset (%d,%d): baseline PSNR %.2f\n", ox2, oy2, 10 * std::log10(0.25 / (se / k)));
                }
        double ps = psnr3(sr), pb = psnr3(base);
        printf("2x PSNR: merged+upscale %.2f dB, super-res %.2f dB (+%.2f)\n", pb, ps, ps - pb);
        std::vector<uint8_t> o((size_t)W * H * 4);
        gc::Look lk;
        gc::developRGB(sr, W, H, lk, o.data(), &ow, &oh);
        writeBmp(out + "/zoom_sr.bmp", o.data(), ow, oh);
        gc::developRGB(base, W, H, lk, o.data(), &ow, &oh);
        writeBmp(out + "/zoom_upscale.bmp", o.data(), ow, oh);
        if (srn == n && ps - pb < 1.0) { fprintf(stderr, "FAIL: super-res gain below 1 dB\n"); return 1; }
        if (srn == 1 && ps - pb < -0.3) { fprintf(stderr, "FAIL: single-frame fallback worse than upscale\n"); return 1; }
    }
    printf("OK\n");
    return 0;
}
#endif
