// Re-develop a burst dumped by the app (see RawCamera.develop): replay <burst dir> <out dir>
// Writes merged (1x) and super-res (2x) BMPs; GRAIN_DEBUG=1 prints alignment details.
#include "../app/src/main/cpp/grain_core.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

void writeBmpRGBA(const std::string& path, const uint8_t* rgba, int w, int h); // from host_test.cpp

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: replay burst_dir out_dir\n"); return 2; }
    std::string dir = argv[1], out = argv[2];
    std::ifstream f(dir + "/info.txt");
    gc::RawInfo in;
    int n = 0;
    std::vector<float> shading, ratios;
    for (std::string line; std::getline(f, line);) {
        std::istringstream s(line);
        std::string k; s >> k;
        if (k == "w") s >> in.w; else if (k == "h") s >> in.h; else if (k == "n") s >> n;
        else if (k == "cfa") s >> in.cfa; else if (k == "white") s >> in.white;
        else if (k == "black") for (float& v : in.black) s >> v;
        else if (k == "noise") { for (float& v : in.noiseS) s >> v; for (float& v : in.noiseO) s >> v; }
        else if (k == "wb") for (float& v : in.wb) s >> v;
        else if (k == "ccm") for (float& v : in.ccm) s >> v;
        else if (k == "shorts") { int m; s >> m; ratios.resize(m); for (float& v : ratios) s >> v; }
        else if (k == "shading") { s >> in.shW >> in.shH; shading.resize(in.shW * in.shH * 4); for (float& v : shading) s >> v; }
    }
    if (!shading.empty()) in.shading = shading.data();
    printf("%dx%d n=%d cfa=%d white=%.0f noise S=%g O=%g\n", in.w, in.h, n, in.cfa, in.white, in.noiseS[0], in.noiseO[0]);
    std::vector<std::vector<uint16_t>> frames(n, std::vector<uint16_t>((size_t)in.w * in.h));
    std::vector<const uint16_t*> ptrs;
    for (int i = 0; i < n; i++) {
        std::ifstream r(dir + "/f" + std::to_string(i) + ".raw16", std::ios::binary);
        r.read((char*)frames[i].data(), frames[i].size() * 2);
        ptrs.push_back(frames[i].data());
    }
    std::vector<int> strides(n, in.w);
    gc::sanitizeNoise(ptrs[0], in.w, in);
    printf("noise after sanitize: S=%g O=%g\n", in.noiseS[0], in.noiseO[0]);
    std::vector<float> merged((size_t)in.w * in.h), rgb((size_t)in.w * in.h * 3);
    std::vector<uint8_t> rgba((size_t)in.w * in.h * 4);
    int ow, oh;
    gc::Look look;
    if (const char* g = getenv("LOOK_GRAIN")) look.grain = atof(g);
    if (const char* e = getenv("LOOK_EV")) look.ev = atof(e);
    if (const char* k = getenv("LOOK_STOCK")) look.stock = atoi(k);
    if (const char* v = getenv("LOOK_EV100")) look.ev100 = atof(v);
    if (const char* v = getenv("LOOK_NOISESD")) look.noiseSd = atof(v);
    if (const char* v = getenv("LOOK_HAL")) look.halation = atof(v);
    gc::mergeBurst(ptrs.data(), strides.data(), n, in, merged.data());
    std::vector<std::vector<uint16_t>> sfr(ratios.size(), std::vector<uint16_t>((size_t)in.w * in.h));
    std::vector<const uint16_t*> sptr;
    for (size_t i = 0; i < ratios.size(); i++) {
        std::ifstream r(dir + "/s" + std::to_string(i) + ".raw16", std::ios::binary);
        r.read((char*)sfr[i].data(), sfr[i].size() * 2);
        sptr.push_back(sfr[i].data());
    }
    std::vector<int> sst(ratios.size(), in.w);
    gc::recoverHighlights(merged.data(), sptr.data(), sst.data(), ratios.data(), (int)ratios.size(), in);
    // test only (no short frames in old dumps): HDRSIM=k scales dense compact clipped blobs (lamps) by k,
    // other clipped samples by 1.3, standing in for recoverHighlights
    if (const char* hs = getenv("HDRSIM")) {
        float k = atof(hs);
        const int w = in.w, h = in.h;
        std::vector<float> clip((size_t)w * h);
        for (size_t i = 0; i < clip.size(); i++) clip[i] = merged[i] > 0.97f;
        auto box = [&](std::vector<float> s, int r) { // separable box sum of radius r
            std::vector<float> t(s.size());
            for (int y = 0; y < h; y++) {
                double a = 0;
                for (int x = 0; x <= r && x < w; x++) a += s[(size_t)y * w + x];
                for (int x = 0; x < w; x++) {
                    t[(size_t)y * w + x] = (float)a;
                    if (x + r + 1 < w) a += s[(size_t)y * w + x + r + 1];
                    if (x - r >= 0) a -= s[(size_t)y * w + x - r];
                }
            }
            for (int x = 0; x < w; x++) {
                double a = 0;
                for (int y = 0; y <= r && y < h; y++) a += t[(size_t)y * w + x];
                for (int y = 0; y < h; y++) {
                    s[(size_t)y * w + x] = (float)a;
                    if (y + r + 1 < h) a += t[(size_t)(y + r + 1) * w + x];
                    if (y - r >= 0) a -= t[(size_t)(y - r) * w + x];
                }
            }
            return s;
        };
        std::vector<float> d9 = box(clip, 4), d61 = box(clip, 30);
        for (size_t i = 0; i < clip.size(); i++)
            if (clip[i] > 0) merged[i] *= (d9[i] > 0.85f * 81 && d61[i] < 2500) ? k : 1.3f;
        in.hdrMax = k;
    }
    gc::develop(merged.data(), in, look, rgba.data(), &ow, &oh);
    writeBmpRGBA(out + "/replay_1x.bmp", rgba.data(), ow, oh);
    if (getenv("NO2X")) { puts("OK"); return 0; }
    gc::superRes2x(ptrs.data(), strides.data(), n, in, merged.data(), rgb.data());
    gc::developRGB(rgb, in.w, in.h, look, rgba.data(), &ow, &oh);
    writeBmpRGBA(out + "/replay_2x.bmp", rgba.data(), ow, oh);
    puts("OK");
}
