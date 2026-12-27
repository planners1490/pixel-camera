#include "grain_core.h"

#include <algorithm>
#include <array>
#include <memory>
#include <iterator>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <complex>
#include <thread>
#include <vector>

namespace gc {
#include "camera_color.inc"
namespace {

using cf = std::complex<float>;

template <class F> void parallelFor(int n, F&& f) {
    // Avoid launching a thread per core for tiny tiles and diagnostic strips.
    if(n<16){for(int i=0;i<n;i++) f(i);return;}
    int t = std::min(n,(int)std::max(1u, std::thread::hardware_concurrency()));
    std::atomic<int> next{0};
    auto work = [&] { for (int i; (i = next++) < n;) f(i); };
    std::vector<std::thread> ts;
    for (int k = 1; k < t; k++) ts.emplace_back(work);
    work();
    for (auto& th : ts) th.join();
}

// 0 R, 1 G, 2 B at 2x2 position p = (y&1)*2 + (x&1)
int colorAt(int cfa, int p) {
    static const int tab[4][4] = {{0, 1, 1, 2}, {1, 0, 2, 1}, {1, 2, 0, 1}, {2, 1, 1, 0}};
    return tab[cfa & 3][p];
}
// Camera2 channel order [R, Geven, Godd, B]
int chanAt(int cfa, int p) {
    int c = colorAt(cfa, p);
    return c == 0 ? 0 : c == 2 ? 3 : (p < 2 ? 1 : 2);
}
// parity-preserving reflection so CFA colours stay valid at borders
inline int refl(int v, int n) { return v < 0 ? -v : v >= n ? 2 * (n - 1) - v : v; }

uint32_t hash(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352d; x ^= x >> 15; x *= 0x846ca68b; x ^= x >> 16;
    return x;
}
inline float urand(uint32_t a, uint32_t b, uint32_t c) {
    return (hash(a * 0x9E3779B1u ^ hash(b * 0x85EBCA77u ^ hash(c))) >> 8) * (1.0f / 16777216.0f);
}

struct Img {
    int w = 0, h = 0;
    std::vector<float> d;
    float at(int x, int y) const { return d[std::clamp(y, 0, h - 1) * w + std::clamp(x, 0, w - 1)]; }
};

Img down(const Img& s, int f) {
    Img o; o.w = s.w / f; o.h = s.h / f; o.d.resize((size_t)o.w * o.h);
    parallelFor(o.h, [&](int y) {
        for (int x = 0; x < o.w; x++) {
            float a = 0;
            for (int j = 0; j < f; j++) for (int i = 0; i < f; i++) a += s.d[(y * f + j) * s.w + x * f + i];
            o.d[y * o.w + x] = a / (f * f);
        }
    });
    return o;
}

Img grayOf(const uint16_t* fr, int stride, const RawInfo& in) {
    Img g; g.w = in.w / 2; g.h = in.h / 2; g.d.resize((size_t)g.w * g.h);
    float sc[4];
    for (int p = 0; p < 4; p++) sc[p] = 1.f / std::max(1.f, in.white - in.black[p]);
    parallelFor(g.h, [&](int y) {
        for (int x = 0; x < g.w; x++) {
            float a = 0;
            for (int p = 0; p < 4; p++) a += (fr[(2 * y + (p >> 1)) * stride + 2 * x + (p & 1)] - in.black[p]) * sc[p];
            g.d[y * g.w + x] = a * 0.25f;
        }
    });
    return g;
}

float tileCost(const Img& a, const Img& b, int x0, int y0, int n, int dx, int dy, float cap) {
    float s = 0;
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < n; i++) s += std::fabs(a.at(x0 + i, y0 + j) - b.at(x0 + i + dx, y0 + j + dy));
        if (s >= cap) return s;
    }
    return s;
}

// 16-point radix-2 FFT, in place over a strided array.
void fft16(cf* a, int stride, bool inv) {
    static const int rev[16] = {0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};
    static cf tw[8];
    static bool init = [] {
        for (int k = 0; k < 8; k++) tw[k] = std::polar(1.f, (float)(-2 * M_PI * k / 16));
        return true;
    }();
    (void)init;
    cf t[16];
    for (int i = 0; i < 16; i++) t[i] = a[rev[i] * stride];
    for (int len = 2; len <= 16; len <<= 1) {
        int step = 16 / len;
        for (int i = 0; i < 16; i += len)
            for (int j = 0; j < len / 2; j++) {
                cf w = inv ? std::conj(tw[j * step]) : tw[j * step];
                cf u = t[i + j], v = t[i + j + len / 2] * w;
                t[i + j] = u + v;
                t[i + j + len / 2] = u - v;
            }
    }
    for (int i = 0; i < 16; i++) a[i * stride] = t[i];
}
void fft2d(cf* a, bool inv) {
    for (int r = 0; r < 16; r++) fft16(a + r * 16, 1, inv);
    for (int c = 0; c < 16; c++) fft16(a + c, 16, inv);
}

// All three PSFs are symmetric. Traverse contiguous row segments for
// both passes, retaining exact edge extension even on very small gates.
void separable(float* d,int w,int h,const std::vector<float>& k,std::vector<float>& tmp) {
    const int r=int(k.size()/2);
    tmp.resize((size_t)w*h);
    parallelFor(h,[&](int y) {
        const float* __restrict src=d+(size_t)y*w;
        float* __restrict dst=tmp.data()+(size_t)y*w;
        for(int x=0;x<w;x++) dst[x]=k[r]*src[x];
        for(int j=1;j<=r;j++) {
            const float v=k[r+j];
            int x=0;
            for(;x<std::min(j,w);x++) dst[x]+=v*(src[0]+src[std::min(x+j,w-1)]);
            for(;x<w-j;x++) dst[x]+=v*(src[x-j]+src[x+j]);
            for(;x<w;x++) dst[x]+=v*(src[x-j]+src[w-1]);
        }
    });
    parallelFor(h,[&](int y) {
        const float* src=tmp.data()+(size_t)y*w;
        float* __restrict dst=d+(size_t)y*w;
        for(int x=0;x<w;x++) dst[x]=k[r]*src[x];
        for(int j=1;j<=r;j++) {
            const float* top=tmp.data()+(size_t)std::max(0,y-j)*w;
            const float* bottom=tmp.data()+(size_t)std::min(y+j,h-1)*w;
            const float v=k[r+j];
            for(int x=0;x<w;x++) dst[x]+=v*(top[x]+bottom[x]);
        }
    });
}

int gaussianRadius(float sigma){return std::max(1,int(std::ceil(3*sigma)));}
int boxRadius(float sigma){return std::max(1,int(std::lround((std::sqrt(4*sigma*sigma+1)-1)/2)));}
// separable gaussian (small sigma) in place
void gaussBlur(float* d, int w, int h, float sigma, std::vector<float>& tmp) {
    int r=gaussianRadius(sigma);
    std::vector<float> k(2 * r + 1);
    float s = 0;
    for (int i = -r; i <= r; i++) s += k[i + r] = std::exp(-i * i / (2 * sigma * sigma));
    for (auto& v : k) v /= s;
    separable(d,w,h,k,tmp);
}

// large gaussian via 3 box passes (running sums), in place
void boxBlur3(float* d, int w, int h, float sigma, std::vector<float>& tmp) {
    int r=boxRadius(sigma);
    tmp.resize((size_t)w * h);
    float inv = 1.f / (2 * r + 1);
    for (int pass = 0; pass < 3; pass++) {
        parallelFor(h, [&](int y) {
            const float* s = d + (size_t)y * w;
            double acc = 0;
            for (int i = -r; i <= r; i++) acc += s[std::clamp(i, 0, w - 1)];
            for (int x = 0; x < w; x++) {
                tmp[(size_t)y * w + x] = (float)(acc * inv);
                acc += s[std::min(x + r + 1, w - 1)] - s[std::max(x - r, 0)];
            }
        });
        // Keep neighbouring columns together. Each lane retains the same
        // double-precision sum (and float input difference) as one column.
        constexpr int block=96;
        parallelFor((w+block-1)/block, [&](int stripe) {
            int x=stripe*block,count=std::min(block,w-x);
            alignas(64) double acc[block]={};
            const float* __restrict src=tmp.data()+x;
            for(int j=-r;j<=r;j++){
                const float* row=src+(size_t)std::clamp(j,0,h-1)*w;
                for(int i=0;i<count;i++)acc[i]+=row[i];
            }
            for(int y=0;y<h;y++){
                float* __restrict dst=d+(size_t)y*w+x;
                const float* a=src+(size_t)std::min(y+r+1,h-1)*w;
                const float* b=src+(size_t)std::max(y-r,0)*w;
                for(int i=0;i<count;i++){
                    dst[i]=float(acc[i]*inv);
                    acc[i]+=a[i]-b[i];
                }
            }
        });
    }
}

} // namespace

void normalize(const uint16_t* fr, int stride, const RawInfo& in, float* out) {
    parallelFor(in.h, [&](int y) {
        for (int x = 0; x < in.w; x++) {
            int p = (y & 1) * 2 + (x & 1);
            out[(size_t)y * in.w + x] = (fr[(size_t)y * stride + x] - in.black[p]) / std::max(1.f, in.white - in.black[p]);
        }
    });
}

void sanitizeNoise(const uint16_t* fr, int stride, RawInfo& in) {
    bool ok = true;
    for (int p = 0; p < 4; p++) ok &= in.noiseS[p] > 0 && in.noiseS[p] < 0.05f && in.noiseO[p] >= 0 && in.noiseO[p] < 0.01f;
    if (ok) return;
    // differences of horizontally adjacent same-colour pixels; MAD is robust to edges
    std::vector<float> d, v;
    for (int y = 8; y < in.h - 8; y += 7)
        for (int x = 8; x < in.w - 10; x += 5) {
            int p = (y & 1) * 2 + (x & 1);
            float sc = 1.f / std::max(1.f, in.white - in.black[p]);
            float a = (fr[(size_t)y * stride + x] - in.black[p]) * sc, b = (fr[(size_t)y * stride + x + 2] - in.black[p]) * sc;
            d.push_back(std::fabs(a - b)); v.push_back(0.5f * (a + b));
        }
    if (d.empty()) return;
    std::nth_element(d.begin(), d.begin() + d.size() / 2, d.end());
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    float sigma = d[d.size() / 2] / 0.6745f / std::sqrt(2.f), m = std::max(v[v.size() / 2], 1e-3f);
    float var = std::max(sigma * sigma, 1e-8f);
    for (int p = 0; p < 4; p++) { in.noiseO[p] = 0.5f * var; in.noiseS[p] = 0.5f * var / m; } // split shot/read noise evenly
}

void recoverHighlights(float* merged, const uint16_t* const* shorts, const int* strides, const float* ratios, int ns, RawInfo& in, std::vector<uint8_t>* clipped, bool retainPeaks) {
    if (clipped) clipped->clear();
    if (ns <= 0) return;
    const int w = in.w, h = in.h, pw = w / 2, ph = h / 2;
    float sc[4];
    for (int p = 0; p < 4; p++) sc[p] = 1.f / std::max(1.f, in.white - in.black[p]);
    // grey planes (mean of the 2x2) at half res, clipped at 0.9 so ref and scaled short frames look alike where both
    // hold structure; only bright pixels vote (short frames are noisy below that)
    auto grey = [&](auto&& sample, std::vector<float>& g) {
        g.assign((size_t)pw * ph, 0.f);
        parallelFor(ph, [&](int y) {
            for (int x = 0; x < pw; x++) {
                float s = 0;
                for (int p = 0; p < 4; p++) s += std::min(sample(2 * x + (p & 1), 2 * y + (p >> 1)), 0.9f);
                g[(size_t)y * pw + x] = s * 0.25f;
            }
        });
    };
    std::vector<float> gr, gs;
    grey([&](int x, int y) { return merged[(size_t)y * w + x]; }, gr);
    const bool detail=retainPeaks && ns>=2 && ratios[ns-1]>=8.f;
    float done = 1;
    for (int k = 0; k < ns; k++) {
        const uint16_t* f = shorts[k];
        const int st = strides[k];
        const float r = ratios[k];
        auto S = [&](int x, int y) { int p = (y & 1) * 2 + (x & 1); return (f[(size_t)y * st + x] - in.black[p]) * sc[p] * r; };
        grey([&](int x, int y) { return S(std::clamp(x, 0, w - 1), std::clamp(y, 0, h - 1)); }, gs);
        // global shift (plane px, keeps the CFA phase): coarse on a 4x grid, then refine
        auto cost = [&](int dx, int dy, int step) {
            double c = 0; int n = 0;
            for (int y = 32; y < ph - 32; y += step)
                for (int x = 32; x < pw - 32; x += step) {
                    float a = gr[(size_t)y * pw + x];
                    int xx = std::clamp(x + dx, 0, pw - 1), yy = std::clamp(y + dy, 0, ph - 1);
                    float b = gs[(size_t)yy * pw + xx];
                    if (a < 0.25f && b < 0.25f) continue;
                    c += std::fabs(a - b); n++;
                }
            return n > 50 ? c / n : 1e9;
        };
        int bx = 0, by = 0; double best = cost(0, 0, 4);
        for (int dy = -24; dy <= 24; dy += 2)
            for (int dx = -24; dx <= 24; dx += 2) { double c = cost(dx, dy, 4); if (c < best) { best = c; bx = dx; by = dy; } }
        int cx = bx, cy = by; best = cost(bx, by, 1);
        for (int dy = -2; dy <= 2; dy++)
            for (int dx = -2; dx <= 2; dx++) { double c = cost(cx + dx, cy + dy, 1); if (c < best) { best = c; bx = cx + dx; by = cy + dy; } }
        if (getenv("GRAIN_DEBUG")) fprintf(stderr, "short %d ratio %.1f shift (%d,%d) cost %.4f\n", k, r, bx, by, best);
        // The same-colour 3x3 noise filter below can lower every site of
        // a clipped point source. Keep the last short's independent evidence
        // of saturation. The mask itself never changes the merged mosaic.
        if (clipped && k==ns-1 && r>1.f) {
            clipped->resize(size_t(pw)*ph);
            parallelFor(ph,[&](int y){
                for(int x=0;x<pw;x++){
                    int i=2*(x+bx),j=2*(y+by);
                    if(i<0||j<0||i+1>=w||j+1>=h)continue;
                    float a=std::min(std::min(S(i,j),S(i+1,j)),std::min(S(i,j+1),S(i+1,j+1)))/r;
                    float t=std::clamp((a-.95f)/.04f,0.f,1.f);
                    (*clipped)[size_t(y)*pw+x]=uint8_t(std::lround(255*t*t*(3-2*t)));
                }
            });
        }
        // replace near-clip samples (the previous level's clip: 1 for the merge, then the last short's ratio);
        // 3x3 same-colour mean tames the short frame's noise, max() keeps it monotonic
        const float lo = 0.80f * done, hi = 0.95f * done;
        parallelFor(h, [&](int y) {
            for (int x = 0; x < w; x++) {
                float& v = merged[(size_t)y * w + x];
                if (v < lo) continue;
                int sx = x + 2 * bx, sy = y + 2 * by;
                float s = 0; int n = 0;
                for (int j = -2; j <= 2; j += 2)
                    for (int i = -2; i <= 2; i += 2) {
                        int xx = sx + i, yy = sy + j;
                        if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
                        s += S(xx, yy); n++;
                    }
                if (!n) continue;
                float t = std::clamp((v - lo) / (hi - lo), 0.f, 1.f);
                float measured=s/n;
                if(detail && sx>=0 && sy>=0 && sx<(w&~1) && sy<(h&~1)){
                    // A narrow high-SNR source fills only a fraction of
                    // the 3x3 same-colour neighbourhood. Preserve measured
                    // radiance at peak exposure when a different photosite
                    // of the aligned CFA cell corroborates the signal.
                    const float z=S(sx,sy);
                    const float peer=std::max(S(sx^1,sy),std::max(S(sx,sy^1),S(sx^1,sy^1)));
                    auto confidence=[](float level){
                        float a=std::clamp((level-.035f)/.085f,0.f,1.f);
                        return a*a*(3-2*a);
                    };
                    float trust=confidence(z/r)*confidence(peer/r);
                    measured+=trust*(z-measured);
                }
                v = std::max(v, v + t * (measured - v));
            }
        });
        done = r;
        grey([&](int x, int y) { return merged[(size_t)y * w + x]; }, gr); // next short aligns against the updated ref
    }
    in.hdrMax = done;
}

void toRaw16(const float* in, const RawInfo& info, uint16_t* out) {
    parallelFor(info.h, [&](int y) {
        for (int x = 0; x < info.w; x++) {
            int p = (y & 1) * 2 + (x & 1);
            float v = in[(size_t)y * info.w + x] * (info.white - info.black[p]) + info.black[p] + urand(x, y, 77) - 0.5f;
            out[(size_t)y * info.w + x] = (uint16_t)std::clamp(std::lround(v), 0L, (long)info.white);
        }
    });
}

// Spatial denoise strength in the merge (multiples of the residual noise variance); -D overridable for tuning.
#ifndef GRAIN_LUMA_NR
#define GRAIN_LUMA_NR 1.5f
#endif
#ifndef GRAIN_CHROMA_NR
#define GRAIN_CHROMA_NR 20.0f
#endif
const float kLumaNR = GRAIN_LUMA_NR, kChromaNR = GRAIN_CHROMA_NR;

// Coarse-to-fine tile alignment of every frame to frame 0 on a 4-level pyramid (HDR+).
// Tiles are 16x16 on the half-res grey image, stride 8, origin at tx*8-8 (so tile centre = tx*8).
// Displacements are in grey/plane pixels, refined to sub-pixel with a parabola fit on L2 cost.
struct Alignment {
    int ntx = 0, nty = 0;
    std::vector<std::vector<float>> d; // [frame][tile*2] (dx, dy)
    std::vector<std::vector<uint8_t>> ok; // [frame][tile] sub-pixel LK converged on a textured tile
    std::vector<Img> gray;             // level-0 grey per frame (kept only on request)
    // bilinear displacement at plane position (gx, gy)
    void at(int f, float gx, float gy, float& dx, float& dy) const {
        float tx = std::clamp(gx / 8, 0.f, ntx - 1.001f), ty = std::clamp(gy / 8, 0.f, nty - 1.001f);
        int x0 = (int)tx, y0 = (int)ty;
        float fx = tx - x0, fy = ty - y0;
        const float* D = d[f].data();
        auto v = [&](int x, int y, int c) { return D[(y * ntx + x) * 2 + c]; };
        dx = (v(x0, y0, 0) * (1 - fx) + v(x0 + 1, y0, 0) * fx) * (1 - fy) + (v(x0, y0 + 1, 0) * (1 - fx) + v(x0 + 1, y0 + 1, 0) * fx) * fy;
        dy = (v(x0, y0, 1) * (1 - fx) + v(x0 + 1, y0, 1) * fx) * (1 - fy) + (v(x0, y0 + 1, 1) * (1 - fx) + v(x0 + 1, y0 + 1, 1) * fx) * fy;
    }
};

Alignment alignBurst(const uint16_t* const* frames, const int* strides, int n, const RawInfo& in, bool keepGray) {
    const int pw = in.w / 2, ph = in.h / 2, T = 16, S = 8;
    Alignment A;
    A.ntx = pw / S + 2; A.nty = ph / S + 2;
    const int ntx = A.ntx, nt = A.ntx * A.nty;
    A.d.assign(n, std::vector<float>(nt * 2, 0.f));
    A.ok.assign(n, std::vector<uint8_t>(nt, 0));
    std::vector<Img> ref(4);
    ref[0] = grayOf(frames[0], strides[0], in);
    ref[1] = down(ref[0], 2); ref[2] = down(ref[1], 4); ref[3] = down(ref[2], 4);
    if (keepGray) A.gray.resize(n);
    // LK runs on Gaussian-smoothed grey: bilinear interpolation of sharp, aliased data biases
    // sub-pixel estimates toward whole pixels ("pixel locking")
    const float lkSigma = 1.5f; // swept 0.7..1.5 on the chart test: 1.5 removes the bias
    std::vector<float> lkTmp;
    Img refS = ref[0];
    gaussBlur(refS.d.data(), refS.w, refS.h, lkSigma, lkTmp);
    float nS = 0, nO = 0; // mean noise model over the 4 CFA positions
    for (int p = 0; p < 4; p++) { nS += 0.25f * (in.noiseS[p] > 0 ? in.noiseS[p] : 3e-4f); nO += 0.25f * (in.noiseO[p] > 0 ? in.noiseO[p] : 1e-6f); }
    const int scale[4] = {1, 2, 8, 32};
    for (int f = 1; f < n; f++) {
        std::vector<Img> alt(4);
        alt[0] = grayOf(frames[f], strides[f], in);
        alt[1] = down(alt[0], 2); alt[2] = down(alt[1], 4); alt[3] = down(alt[2], 4);
        Img altS = alt[0];
        gaussBlur(altS.d.data(), altS.w, altS.h, lkSigma, lkTmp);
        // global shift first (hand shake is mostly translation): exhaustive at the coarsest level, refined down
        int gdx = 0, gdy = 0;
        for (int L = 3; L >= 0; L--) {
            if (L < 3) { gdx *= scale[L + 1] / scale[L]; gdy *= scale[L + 1] / scale[L]; }
            int r = L == 3 ? 6 : L == 0 ? 1 : 2, m = std::min(8, std::min(ref[L].w, ref[L].h) / 8), side = 2 * r + 1;
            std::vector<double> cost(side * side);
            parallelFor(side * side, [&](int k) {
                int dx = gdx + k % side - r, dy = gdy + k / side - r;
                double c = 0;
                for (int y = m; y < ref[L].h - m; y++)
                    for (int x = m; x < ref[L].w - m; x++) c += std::fabs(ref[L].d[y * ref[L].w + x] - alt[L].at(x + dx, y + dy));
                cost[k] = c;
            });
            int k = (int)(std::min_element(cost.begin(), cost.end()) - cost.begin());
            gdx += k % side - r; gdy += k / side - r;
        }
        parallelFor(nt, [&](int t) {
            int ox = (t % ntx) * S - S, oy = (t / ntx) * S - S;
            int dx = gdx / scale[3], dy = gdy / scale[3];
            for (int L = 3; L >= 0; L--) {
                if (L < 3) { dx *= scale[L + 1] / scale[L]; dy *= scale[L + 1] / scale[L]; }
                if (L == 0) { dx = std::abs(dx - gdx) <= 2 ? gdx : dx; dy = std::abs(dy - gdy) <= 2 ? gdy : dy; }
                int size = L == 0 ? T : 8, r = L == 0 ? 1 : 2;
                int x0 = L == 0 ? ox : (ox + T / 2) / scale[L] - 4;
                int y0 = L == 0 ? oy : (oy + T / 2) / scale[L] - 4;
                float best = tileCost(ref[L], alt[L], x0, y0, size, dx, dy, 1e30f);
                int bx = dx, by = dy;
                // a candidate must beat the inherited one by more than noise can explain (else flat tiles wander)
                float mean = 0;
                for (int j = 0; j < size; j++) for (int i = 0; i < size; i++) mean += ref[L].at(x0 + i, y0 + j);
                mean = std::max(mean / (size * size), 0.f);
                float sigma = std::sqrt((nS * mean + nO) / 4) / scale[L];
                float bar = best - 2.5f * size * sigma;
                for (int j = -r; j <= r; j++)
                    for (int i = -r; i <= r; i++) {
                        if (!i && !j) continue;
                        float c = tileCost(ref[L], alt[L], x0, y0, size, dx + i, dy + j, bar);
                        if (c < bar) { bar = c; bx = dx + i; by = dy + j; }
                    }
                dx = bx; dy = by;
            }
            // sub-pixel: Lucas-Kanade on the level-0 grey, starting from the integer match
            float fx = dx, fy = dy;
            const Img& R0 = refS; const Img& A0 = altS;
            float gxx = 0, gxy = 0, gyy = 0;
            static thread_local float gxs[256], gys[256];
            for (int j = 0; j < T; j++)
                for (int i = 0; i < T; i++) {
                    int x = ox + i, y = oy + j;
                    float gx = 0.5f * (R0.at(x + 1, y) - R0.at(x - 1, y)), gy = 0.5f * (R0.at(x, y + 1) - R0.at(x, y - 1));
                    gxs[j * T + i] = gx; gys[j * T + i] = gy;
                    gxx += gx * gx; gxy += gx * gy; gyy += gy * gy;
                }
            float det = gxx * gyy - gxy * gxy, tr = gxx + gyy;
            if (det > 1e-3f * tr * tr && tr > 1e-7f) { // well-conditioned (textured, not a lone edge)
                for (int it = 0; it < 5; it++) {
                    int ix = (int)std::floor(fx), iy = (int)std::floor(fy);
                    float ax = fx - ix, ay = fy - iy, bx = 0, by = 0;
                    for (int j = 0; j < T; j++)
                        for (int i = 0; i < T; i++) {
                            int x = ox + i + ix, y = oy + j + iy;
                            float a = (A0.at(x, y) * (1 - ax) + A0.at(x + 1, y) * ax) * (1 - ay) + (A0.at(x, y + 1) * (1 - ax) + A0.at(x + 1, y + 1) * ax) * ay;
                            float e = a - R0.at(ox + i, oy + j);
                            bx += gxs[j * T + i] * e; by += gys[j * T + i] * e;
                        }
                    float ux = -(gyy * bx - gxy * by) / det, uy = -(gxx * by - gxy * bx) / det;
                    fx += std::clamp(ux, -0.5f, 0.5f); fy += std::clamp(uy, -0.5f, 0.5f);
                    if (std::fabs(ux) + std::fabs(uy) < 1e-3f) break;
                }
                if (std::fabs(fx - dx) > 1.f || std::fabs(fy - dy) > 1.f) { fx = dx; fy = dy; } // diverged
                else A.ok[f][t] = 1;
            }
            A.d[f][t * 2] = fx; A.d[f][t * 2 + 1] = fy;
        });
        if (keepGray) A.gray[f] = std::move(alt[0]);
    }
    if (keepGray) A.gray[0] = std::move(ref[0]);
    return A;
}

// HDR+-style burst merge (Hasinoff et al. 2016): tile alignment, then per tile a per-frequency temporal
// Wiener merge on each Bayer plane (integer shifts keep the CFA phase), followed by spatial Wiener
// shrinkage (HDR+ spatial denoise) in a decorrelated luma / 2 chroma / green-split basis of the
// white-balanced planes, using the per-frequency number of frames actually merged. n == 1 gets the
// spatial step only. Tiles are 16x16 on the half-res planes, stride 8, origin tx*8-8.
void mergeBurst(const uint16_t* const* frames, const int* strides, int n, const RawInfo& in, float* out) {
    const int pw = in.w / 2, ph = in.h / 2, T = 16, S = 8;
    const int ntx = pw / S + 2, nty = ph / S + 2; // same grid as alignBurst
    Alignment A;
    if (n > 1) A = alignBurst(frames, strides, n, in, false);

    float win[T];
    for (int i = 0; i < T; i++) win[i] = 0.5f - 0.5f * std::cos(2 * (float)M_PI * (i + 0.5f) / T);
    std::vector<float> wsum((size_t)in.w * in.h, 0.f);
    std::fill(out, out + (size_t)in.w * in.h, 0.f);
    const float kWiener = 4.f; // temporal: higher = more aggressive merging (more denoise, more ghost risk)
    // spatial strength per basis row; chroma cut harder (soft colour is invisible, blotches are not)
    const float kSpatial[4] = {kLumaNR, kChromaNR, kChromaNR, kLumaNR};
    static const float B[4][4] = {{0.5f, 0.5f, 0.5f, 0.5f}, {-0.5f, 0.5f, 0.5f, -0.5f},
                                  {0.70710678f, 0, 0, -0.70710678f}, {0, 0.70710678f, -0.70710678f, 0}}; // rows over [R, Ge, Go, B]
    int ch[4];
    float sc[4], wbp[4], S_[4], O_[4];
    for (int p = 0; p < 4; p++) {
        ch[p] = chanAt(in.cfa, p);
        sc[p] = 1.f / std::max(1.f, in.white - in.black[p]);
        wbp[p] = in.wb[ch[p]];
        S_[p] = in.noiseS[p] > 0 ? in.noiseS[p] : 3e-4f; O_[p] = in.noiseO[p] > 0 ? in.noiseO[p] : 1e-6f;
    }
    float boost[256]; // shrink harder with frequency: noise is white, image spectra fall off
    for (int v = 0; v < T; v++)
        for (int u = 0; u < T; u++) {
            int fu = std::min(u, T - u), fv = std::min(v, T - v);
            boost[v * T + u] = 1 + std::sqrt(float(fu * fu + fv * fv)) / 8.f;
        }

    auto planeAt = [&](int f, int p, int x, int y) {
        x = std::clamp(x, 0, pw - 1); y = std::clamp(y, 0, ph - 1);
        return (frames[f][(size_t)(2 * y + (p >> 1)) * strides[f] + 2 * x + (p & 1)] - in.black[p]) * sc[p];
    };
    for (int phase = 0; phase < 2; phase++) { // tile rows of equal parity never overlap
        int rows = (nty - phase + 1) / 2;
        parallelFor(rows, [&](int job) {
            int ty = job * 2 + phase;
            std::vector<cf> t0(256), tz(256), acc(4 * 256);
            std::vector<float> neff(4 * 256);
            float var[4];
            for (int tx = 0; tx < ntx; tx++) {
                int t = ty * ntx + tx, ox = tx * S - S, oy = ty * S - S;
                bool clipped = false;
                for (int p = 0; p < 4; p++) {
                    float mean = 0;
                    for (int j = 0; j < T; j++)
                        for (int i = 0; i < T; i++) {
                            float v = planeAt(0, p, ox + i, oy + j);
                            t0[j * T + i] = v; mean += v; clipped |= v > 0.95f;
                        }
                    mean = std::max(mean / 256.f, 0.f);
                    var[p] = 256 * (S_[p] * mean + O_[p]); // per-coefficient noise of one frame (unnormalized FFT)
                    float noiseF = 2 * var[p] * kWiener;
                    fft2d(t0.data(), false);
                    cf* a = &acc[p * 256];
                    float* ne = &neff[p * 256];
                    std::copy(t0.begin(), t0.end(), a);
                    std::fill(ne, ne + 256, 1.f);
                    for (int f = 1; f < n; f++) {
                        int dx = (int)std::lround(A.d[f][t * 2]), dy = (int)std::lround(A.d[f][t * 2 + 1]);
                        for (int j = 0; j < T; j++)
                            for (int i = 0; i < T; i++) tz[j * T + i] = planeAt(f, p, ox + i + dx, oy + j + dy);
                        fft2d(tz.data(), false);
                        for (int k = 0; k < 256; k++) {
                            cf d = t0[k] - tz[k];
                            float d2 = std::norm(d), r = d2 / (d2 + noiseF);
                            a[k] += tz[k] + d * r;
                            ne[k] += 1 - r;
                        }
                    }
                    for (int k = 0; k < 256; k++) a[k] *= wbp[p] / n; // average, white balanced
                }
                // spatial Wiener; the DC is shrunk only in chroma: a tile whose average colour is below the noise
                // goes grey instead of becoming a colour blotch, real colours are far above it
                // clipped highlights: the step to the clip level rings colour once channels are shrunk unequally
                for (int k = 0; k < (clipped ? 0 : 256); k++) {
                    cf X[4], Y[4] = {};
                    float v[4];
                    for (int p = 0; p < 4; p++) {
                        X[ch[p]] = acc[p * 256 + k];
                        // averaged-frame noise; neff overstates when frames are partly rejected (merge then
                        // leans on the reference), which only errs towards less denoising
                        v[ch[p]] = var[p] * wbp[p] * wbp[p] / neff[p * 256 + k];
                    }
                    for (int j = 0; j < 4; j++) {
                        float vy = 0;
                        for (int c = 0; c < 4; c++) { Y[j] += B[j][c] * X[c]; vy += B[j][c] * B[j][c] * v[c]; }
                        if (k == 0 && (j == 0 || j == 3)) continue;
                        float y2 = std::norm(Y[j]);
                        Y[j] *= y2 / (y2 + kSpatial[j] * boost[k] * vy + 1e-30f);
                    }
                    for (int c = 0; c < 4; c++) X[c] = B[0][c] * Y[0] + B[1][c] * Y[1] + B[2][c] * Y[2] + B[3][c] * Y[3];
                    for (int p = 0; p < 4; p++) acc[p * 256 + k] = X[ch[p]];
                }
                for (int p = 0; p < 4; p++) {
                    cf* a = &acc[p * 256];
                    fft2d(a, true);
                    float iw = 1.f / (256.f * wbp[p]);
                    for (int j = 0; j < T; j++) {
                        int y = oy + j;
                        if (y < 0 || y >= ph) continue;
                        for (int i = 0; i < T; i++) {
                            int x = ox + i;
                            if (x < 0 || x >= pw) continue;
                            float w = win[i] * win[j];
                            size_t o = (size_t)(2 * y + (p >> 1)) * in.w + 2 * x + (p & 1);
                            out[o] += w * a[j * T + i].real() * iw;
                            wsum[o] += w;
                        }
                    }
                }
            }
        });
    }
    parallelFor(in.h, [&](int y) {
        for (int x = 0; x < in.w; x++) {
            size_t o = (size_t)y * in.w + x;
            if (wsum[o] > 0) out[o] /= wsum[o];
        }
    });
}

namespace {
// lens shading gain for Camera2 channel c ([R, Geven, Godd, B]) at raw position (x, y)
float shadingGain(const RawInfo& in, int c, float x, float y) {
    if (!in.shading || in.shW < 2 || in.shH < 2) return 1;
    float gx = std::clamp(x * (in.shW - 1.f) / (in.w - 1), 0.f, in.shW - 1.f), gy = std::clamp(y * (in.shH - 1.f) / (in.h - 1), 0.f, in.shH - 1.f);
    int x0 = std::min((int)gx, in.shW - 2), y0 = std::min((int)gy, in.shH - 2);
    float fx = gx - x0, fy = gy - y0;
    auto S = [&](int xx, int yy) { return in.shading[(yy * in.shW + xx) * 4 + c]; };
    return (S(x0, y0) * (1 - fx) + S(x0 + 1, y0) * fx) * (1 - fy) + (S(x0, y0 + 1) * (1 - fx) + S(x0 + 1, y0 + 1) * fx) * fy;
}

// white-balanced camera RGB -> linear sRGB (Camera2 CCM) -> Rec.2020 primaries, row-major
void ccm2020(const RawInfo& in, float* k) {
    static const float to2020[9] = {0.627403896f, 0.329283038f, 0.043313066f, 0.069097289f, 0.919540395f, 0.011362316f, 0.016391439f, 0.088013308f, 0.895595253f};
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++)
            k[r * 3 + c] = to2020[r * 3] * in.ccm[c] + to2020[r * 3 + 1] * in.ccm[3 + c] + to2020[r * 3 + 2] * in.ccm[6 + c];
}
} // namespace

bool configureSensor(Look& look,const RawInfo& in,const float* neutral){
    look.sensorProfile=false;
    std::fill_n(look.neutralSensor,3,0.f);
    float m[9];
    ccm2020(in,m);
    Matrix3 forward{},back{};
    for(int i=0;i<3;i++) {
        float sum=0;
        for(int j=0;j<3;j++) {
            float v=m[3*i+j];
            if(!(std::abs(v)<8.f))return false;
            sum+=v;
            forward[3*i+j]=v;
        }
        if(!(std::abs(sum-1)<.003f))return false;
    }
    for(float v:in.wb)if(!(v>.15f && v<8))return false;
    if(!invert3(forward,back))return false;
    std::copy_n(back.begin(),9,look.toSensor);
    if(neutral){
        float q[]={neutral[0]*in.wb[0],neutral[1]*.5f*(in.wb[1]+in.wb[2]),neutral[2]*in.wb[3]};
        float total=q[0]+q[1]+q[2];
        if(total>1.e-8f && total<1.e5f && std::min({q[0],q[1],q[2]})>.01f*total) {
            for(int i=0;i<3;i++)look.neutralSensor[i]=q[i]/total;
        }
    }
    look.sensorProfile=true;
    return true;
}

void sceneWhite(Look& look,const RawInfo& in,const float* neutral){
    if(!neutral || !(neutral[0]>0&&neutral[1]>0&&neutral[2]>0))return;
    const float raw[]={neutral[0]*in.wb[0],neutral[1]*.5f*(in.wb[1]+in.wb[2]),neutral[2]*in.wb[3]};
    // Denormalize the fixed reference white used in spectra.inputs().
    const float day[]={1.00002009f,1.00001345f,.99975722f};
    const float lamp[]={1.35314359f,.91604153f,.39551138f};
    const float* ref=look.stock==1?lamp:day;
    float m[9],v[3];
    ccm2020(in,m);
    for(int r=0;r<3;r++)v[r]=ref[r]*(m[3*r]*raw[0]+m[3*r+1]*raw[1]+m[3*r+2]*raw[2]);
    float X=.636958048f*v[0]+.144616904f*v[1]+.168880975f*v[2];
    float Y=.262700212f*v[0]+.677998072f*v[1]+.059301716f*v[2];
    float Z=.028072693f*v[1]+1.060985058f*v[2];
    const float den=X+15*Y+3*Z;
    if(!(X>0&&Y>0&&Z>0&&den>1e-6f))return;
    float u=4*X/den,vv=9*Y/den;
    if(u>.08f&&u<.45f&&vv>.30f&&vv<.66f){look.whiteU=u;look.whiteV=vv;}
}

void sceneLinear(const float* bay, const RawInfo& in, float* rgb) {
    const int w = in.w, h = in.h;
    std::vector<float> m((size_t)w * h), g((size_t)w * h), sat((size_t)w * h);
    int ch[4], col[4];
    for (int p = 0; p < 4; p++) { ch[p] = chanAt(in.cfa, p); col[p] = colorAt(in.cfa, p); }

    const float hdr = std::max(in.hdrMax, 1e-4f);
    // A valid red or blue photosite can exceed the green channel's ceiling
    // after WB. Keep that radiance until we can test all three channels.
    parallelFor(h, [&](int y) {
        for (int x = 0; x < w; x++) {
            int p = (y & 1) * 2 + (x & 1), c = ch[p];
            float sh = shadingGain(in, c, x, y);
            float raw = bay[(size_t)y * w + x];
            sat[(size_t)y * w + x] = std::clamp((raw / hdr - 0.88f) / 0.10f, 0.f, 1.f);
            // no clip at 0: rectified shadow noise times the red gain turns blacks magenta
            m[(size_t)y * w + x] = raw * in.wb[c] * sh;
        }
    });

    auto M = [&](int x, int y) { return m[(size_t)refl(y, h) * w + refl(x, w)]; };
    auto Sat = [&](int x, int y) { return sat[(size_t)refl(y, h) * w + refl(x, w)]; };
    auto C = [&](int x, int y) { return col[(refl(y, h) & 1) * 2 + (refl(x, w) & 1)]; };

    // Hamilton-Adams green; near saturated highlights, blend out the Laplacian term to avoid corner ringing
    parallelFor(h, [&](int y) {
        for (int x = 0; x < w; x++) {
            float v;
            if (C(x, y) == 1) v = M(x, y);
            else {
                float sMax = std::max(std::max(Sat(x, y), Sat(x - 1, y)), std::max(Sat(x + 1, y), std::max(Sat(x, y - 1), Sat(x, y + 1))));
                float lapW = 0.25f * (1.f - sMax);
                float c2 = 2 * M(x, y);
                float lh = c2 - M(x - 2, y) - M(x + 2, y), lv = c2 - M(x, y - 2) - M(x, y + 2);
                float gh = std::max((M(x - 1, y) + M(x + 1, y)) * 0.5f + lh * lapW, 0.f);
                float gv = std::max((M(x, y - 1) + M(x, y + 1)) * 0.5f + lv * lapW, 0.f);
                float dh = std::fabs(M(x - 1, y) - M(x + 1, y)) + std::fabs(lh);
                float dv = std::fabs(M(x, y - 1) - M(x, y + 1)) + std::fabs(lv);
                v = dh < dv ? gh : dv < dh ? gv : 0.5f * (gh + gv);
            }
            g[(size_t)y * w + x] = v;
        }
    });
    auto G = [&](int x, int y) { return g[(size_t)refl(y, h) * w + refl(x, w)]; };
    auto Dif = [&](int x, int y) { return M(x, y) - G(x, y); };

    // red/blue by colour-difference interpolation (damped to bilinear near clipped highlights),
    // then CCM -> Rec.2020 and raw-clip highlight reconstruction so partially clipped lights never turn red/magenta.
    float k[9];
    ccm2020(in, k);
    parallelFor(h, [&](int y) {
        for (int x = 0; x < w; x++) {
            float gg = G(x, y), rgbv[3];
            rgbv[1] = gg;
            int c = C(x, y);
            // local raw saturation across the 3x3 neighborhood (catches single-channel R/G/B clipping)
            float cw = 0.f;
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++)
                    cw = std::max(cw, Sat(x + dx, y + dy));
            float diffW = 1.f - cw;
            if (c != 1) {
                float diagD = 0.25f * (Dif(x - 1, y - 1) + Dif(x + 1, y - 1) + Dif(x - 1, y + 1) + Dif(x + 1, y + 1));
                float diagM = 0.25f * (M(x - 1, y - 1) + M(x + 1, y - 1) + M(x - 1, y + 1) + M(x + 1, y + 1));
                rgbv[c] = M(x, y);
                rgbv[2 - c] = diffW * (gg + diagD) + cw * diagM;
            } else {
                int chH = C(x + 1, y), chV = C(x, y + 1);
                float dh = 0.5f * (Dif(x - 1, y) + Dif(x + 1, y)), mh = 0.5f * (M(x - 1, y) + M(x + 1, y));
                float dv = 0.5f * (Dif(x, y - 1) + Dif(x, y + 1)), mv = 0.5f * (M(x, y - 1) + M(x, y + 1));
                rgbv[chH] = diffW * (gg + dh) + cw * mh;
                rgbv[chV] = diffW * (gg + dv) + cw * mv;
            }
            // Test a neutral source against its *individual* clipping limits.
            // A saturated red LED with unsaturated green and blue fails the
            // hypothesis, so demosaicing retains the measured lower bound.
            // A white source can show unequal camera RGB when only one or two
            // channels are clipped. Estimate its minimum consistent radiance.
            if (cw > 0.f) {
                const float ceiling[] = {
                    hdr*in.wb[0]*shadingGain(in,0,x,y),
                    hdr*.5f*(in.wb[1]*shadingGain(in,1,x,y)+in.wb[2]*shadingGain(in,2,x,y)),
                    hdr*in.wb[3]*shadingGain(in,3,x,y)
                };
                float peak=std::max({rgbv[0],rgbv[1],rgbv[2],0.f}), residual=0,local=0;
                for (int i=0;i<3;i++) {
                    float expected=std::min(peak,ceiling[i]);
                    residual=std::max(residual,std::abs(expected-rgbv[i])/std::max(expected,1e-6f));
                    local=std::max(local,rgbv[i]/std::max(ceiling[i],1e-6f));
                }
                float agree=std::clamp((.32f-residual)/.24f,0.f,1.f);
                float clip=std::clamp((local-.91f)/.08f,0.f,1.f);
                float blend=agree*agree*(3-2*agree)*clip*clip*(3-2*clip);
                for(float& v:rgbv)v+=blend*(peak-v);
            }
            float* o = rgb + ((size_t)y * w + x) * 3;
            for (int r = 0; r < 3; r++) o[r] = k[r * 3] * rgbv[0] + k[r * 3 + 1] * rgbv[1] + k[r * 3 + 2] * rgbv[2];
        }
    });
}

// Handheld multi-frame super-resolution of the centred 2x crop (after Wronski et al. 2019,
// simplified: isotropic Gaussian kernels, per-pixel robustness). Hand tremor leaves sub-pixel
// offsets between frames, so their Bayer samples land on a grid twice as fine as the sensor;
// gathering them per colour also replaces demosaicing. rgb: w*h*3 scene-linear Rec.2020.
// Per-frame affine motion (plane px) fitted to the reliable tiles with outlier rejection. Hand shake
// is translation + a little rotation; tile vectors alone get fooled by aliased fine patterns.
struct Affine {
    float a[6] = {}; // dx = a0 + a1*u + a2*v, dy = a3 + a4*u + a5*v, u/v = plane coords about the centre / 1000
    float cx = 0, cy = 0;
    void at(float gx, float gy, float& dx, float& dy) const {
        float u = (gx - cx) * 1e-3f, v = (gy - cy) * 1e-3f;
        dx = a[0] + a[1] * u + a[2] * v; dy = a[3] + a[4] * u + a[5] * v;
    }
};

Affine fitAffine(const Alignment& A, int f, int pw, int ph) {
    Affine M; M.cx = pw / 2.f; M.cy = ph / 2.f;
    std::vector<int> ts;
    for (int t = 0; t < A.ntx * A.nty; t++) if (A.ok[f][t]) ts.push_back(t);
    if (ts.empty()) return M;
    std::vector<float> xs, ys;
    for (int t : ts) { xs.push_back(A.d[f][t * 2]); ys.push_back(A.d[f][t * 2 + 1]); }
    std::nth_element(xs.begin(), xs.begin() + xs.size() / 2, xs.end());
    std::nth_element(ys.begin(), ys.begin() + ys.size() / 2, ys.end());
    M.a[0] = xs[xs.size() / 2]; M.a[3] = ys[ys.size() / 2];
    const float thr[4] = {1.f, 0.5f, 0.3f, 0.2f};
    for (float th : thr) {
        double N[3][3] = {}, bx[3] = {}, by[3] = {};
        int cnt = 0;
        for (int t : ts) {
            float gx = (t % A.ntx) * 8.f, gy = (t / A.ntx) * 8.f, mx, my;
            M.at(gx, gy, mx, my);
            float ex = A.d[f][t * 2], ey = A.d[f][t * 2 + 1];
            if (std::fabs(ex - mx) > th || std::fabs(ey - my) > th) continue;
            double q[3] = {1, (gx - M.cx) * 1e-3, (gy - M.cy) * 1e-3};
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) N[i][j] += q[i] * q[j];
                bx[i] += q[i] * ex; by[i] += q[i] * ey;
            }
            cnt++;
        }
        if (cnt < 30) break;
        // 3x3 solve by Cramer's rule
        auto det3 = [](double m[3][3]) {
            return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
                   m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        };
        double D = det3(N);
        if (std::fabs(D) < 1e-12) break;
        for (int k = 0; k < 2; k++) {
            double* b = k ? by : bx;
            for (int c = 0; c < 3; c++) {
                double m[3][3];
                for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) m[i][j] = j == c ? b[i] : N[i][j];
                M.a[k * 3 + c] = (float)(det3(m) / D);
            }
        }
    }
    return M;
}

void superRes2x(const uint16_t* const* frames, const int* strides, int n, const RawInfo& in, const float* merged, float* rgb) {
    const int w = in.w, h = in.h, cx0 = (w / 4) & ~1, cy0 = (h / 4) & ~1;
    Alignment A = alignBurst(frames, strides, n, in, true);
    std::vector<Affine> mot(n);
    for (int f = 1; f < n; f++) mot[f] = fitAffine(A, f, w / 2, h / 2);
    float sc[4], S = 0, O = 0;
    int ch[4], col[4];
    for (int p = 0; p < 4; p++) {
        sc[p] = 1.f / std::max(1.f, in.white - in.black[p]);
        ch[p] = chanAt(in.cfa, p); col[p] = colorAt(in.cfa, p);
        S += 0.25f * (in.noiseS[p] > 0 ? in.noiseS[p] : 3e-4f); O += 0.25f * (in.noiseO[p] > 0 ? in.noiseO[p] : 1e-6f);
    }

    // robustness per frame on the crop's plane grid: 3x3-box grey of ref vs aligned alt, against the noise model
    const int cpw = w / 4 + 2, cph = h / 4 + 2, gx0 = cx0 / 2 - 1, gy0 = cy0 / 2 - 1;
    std::vector<Img> box(n);
    std::vector<float> tmp;
    for (int f = 0; f < n; f++) { box[f] = A.gray[f]; boxBlur3(box[f].d.data(), box[f].w, box[f].h, 0.6f, tmp); }
    auto bil = [](const Img& im, float x, float y) {
        int x0 = (int)std::floor(x), y0 = (int)std::floor(y);
        float fx = x - x0, fy = y - y0;
        return (im.at(x0, y0) * (1 - fx) + im.at(x0 + 1, y0) * fx) * (1 - fy) + (im.at(x0, y0 + 1) * (1 - fx) + im.at(x0 + 1, y0 + 1) * fx) * fy;
    };
    std::vector<std::vector<float>> R(n, std::vector<float>((size_t)cpw * cph, 1.f));
    for (int f = 1; f < n; f++)
        parallelFor(cph, [&](int j) {
            for (int i = 0; i < cpw; i++) {
                float gx = gx0 + i, gy = gy0 + j, dx, dy;
                mot[f].at(gx, gy, dx, dy);
                float ref = box[0].at((int)gx, (int)gy), d = ref - bil(box[f], gx + dx, gy + dy);
                float var = 2 * (S * std::max(ref, 0.f) + O) / (4 * 27); // grey: mean of 4; 3x box3: var/27; difference of two
                R[f][(size_t)j * cpw + i] = std::exp(-d * d / (2 * 9 * var)); // ~3 sigma tolerance
            }
        });

    if (getenv("GRAIN_DEBUG"))
        for (int f = 1; f < n; f++) {
            std::vector<float> xs, ys; double sr = 0;
            for (size_t t = 0; t < A.d[f].size() / 2; t++) { xs.push_back(A.d[f][t * 2]); ys.push_back(A.d[f][t * 2 + 1]); }
            std::sort(xs.begin(), xs.end()); std::sort(ys.begin(), ys.end());
            for (float v : R[f]) sr += v;
            fprintf(stderr, "frame %d: affine t=(%.3f, %.3f) lin=(%.4f %.4f %.4f %.4f)\n", f, mot[f].a[0], mot[f].a[3], mot[f].a[1], mot[f].a[2], mot[f].a[4], mot[f].a[5]);
            fprintf(stderr, "frame %d: median d=(%.3f, %.3f) p10/p90 x %.2f/%.2f, robustness %.3f\n", f, xs[xs.size() / 2], ys[ys.size() / 2],
                    xs[xs.size() / 10], xs[xs.size() * 9 / 10], sr / R[f].size());
        }
    // Gaussian kernel LUTs over squared distance (raw px), [G, R/B]. Narrow kernels keep the detail the
    // burst's sub-pixel offsets provide (swept on the chart test in tools/host_test.cpp: 0.25/0.4 best).
    const int LB = 1024; const float LMAX = 13.f;
    const float sig[2] = {0.25f, 0.4f};
    std::vector<float> lut[2];
    for (int c = 0; c < 2; c++) {
        lut[c].resize(LB);
        for (int i = 0; i < LB; i++) lut[c][i] = std::exp(-(i * LMAX / (LB - 1)) / (2 * sig[c] * sig[c]));
    }
    // Where few frames survive (motion), narrow kernels starve: fall back to the merged burst, demosaiced
    // and upscaled. Blend by the number of contributing frames.
    std::vector<float> base;
    if (merged) { base.resize((size_t)w * h * 3); sceneLinear(merged, in, base.data()); }
    float k[9];
    ccm2020(in, k);
    parallelFor(h, [&](int oy) {
        for (int ox = 0; ox < w; ox++) {
            float X = cx0 + (ox + 0.5f) * 0.5f - 0.5f, Y = cy0 + (oy + 0.5f) * 0.5f - 0.5f;
            float gx = (X - 0.5f) * 0.5f, gy = (Y - 0.5f) * 0.5f;
            int ri = std::clamp((int)std::lround(gx) - gx0, 0, cpw - 1), rj = std::clamp((int)std::lround(gy) - gy0, 0, cph - 1);
            float num[3] = {}, den[3] = {}, used = 1;
            for (int f = 0; f < n; f++) {
                float dx = 0, dy = 0, r = 1;
                if (f) {
                    r = R[f][(size_t)rj * cpw + ri];
                    used += r;
                    if (r < 0.02f) continue;
                    mot[f].at(gx, gy, dx, dy);
                }
                float px = X + 2 * dx, py = Y + 2 * dy;
                int ix0 = (int)std::floor(px) - 1, iy0 = (int)std::floor(py) - 1;
                for (int j = 0; j < 4; j++) {
                    int iy = iy0 + j;
                    if (iy < 0 || iy >= h) continue;
                    const uint16_t* row = frames[f] + (size_t)iy * strides[f];
                    for (int i = 0; i < 4; i++) {
                        int ix = ix0 + i;
                        if (ix < 0 || ix >= w) continue;
                        int p = (iy & 1) * 2 + (ix & 1), c = col[p];
                        float d2 = (ix - px) * (ix - px) + (iy - py) * (iy - py);
                        if (d2 >= LMAX) continue;
                        float wt = r * lut[c != 1][(int)(d2 * ((LB - 1) / LMAX))];
                        num[c] += wt * (row[ix] - in.black[p]) * sc[p] * in.wb[ch[p]];
                        den[c] += wt;
                    }
                }
            }
            float v[3];
            for (int c = 0; c < 3; c++) {
                float sh = c == 1 ? 0.5f * (shadingGain(in, 1, X, Y) + shadingGain(in, 2, X, Y)) : shadingGain(in, c == 0 ? 0 : 3, X, Y);
                v[c] = den[c] > 1e-8f ? std::max(num[c] / den[c] * sh, 0.f) : 0.f;
            }
            float* o = rgb + ((size_t)oy * w + ox) * 3;
            for (int c = 0; c < 3; c++) o[c] = k[c * 3] * v[0] + k[c * 3 + 1] * v[1] + k[c * 3 + 2] * v[2];
            if (merged) {
                // SR adds only luma detail above its own noise (cored), on top of the denoised merge; colour comes
                // from the merge. Few surviving frames (motion) fade SR out entirely.
                float a = std::clamp((used - 2.5f) / 3.f, 0.f, 1.f); // full SR from ~5.5 frames
                int x0 = std::min((int)X, w - 2), y0 = std::min((int)Y, h - 2);
                float fx = X - x0, fy = Y - y0, b[3];
                for (int c = 0; c < 3; c++) {
                    auto Bv = [&](int xx, int yy) { return base[((size_t)yy * w + xx) * 3 + c]; };
                    b[c] = (Bv(x0, y0) * (1 - fx) + Bv(x0 + 1, y0) * fx) * (1 - fy) + (Bv(x0, y0 + 1) * (1 - fx) + Bv(x0 + 1, y0 + 1) * fx) * fy;
                }
                float yb = 0.2627f * b[0] + 0.678f * b[1] + 0.0593f * b[2];
                float d = 0.2627f * o[0] + 0.678f * o[1] + 0.0593f * o[2] - yb;
                float var = (S * std::max(yb, 0.f) + O) / std::max(used, 1.f) * 2; // SR luma: ~2 samples per frame
                d *= a * d * d / (d * d + 9 * var);
                if (std::max({b[0],b[1],b[2]}) > 0.7f) d = 0; // only the HDR merge has reliable highlights
                for (int c = 0; c < 3; c++) o[c] = b[c] + d;
            }
        }
    });
}

// ---------------------------------------------------------------------------------------------
// Film model: colour negative -> print, in scene-linear Rec.2020.
namespace {
// host-side tuning hook: compile-time default unless overridden by an environment variable
// Offline fitting hooks are intentionally absent from the camera build.
#ifdef __ANDROID__
constexpr float tun(const char*, float def) { return def; }
#else
float tun(const char* name, float def) { const char* e = getenv(name); return e ? (float)atof(e) : def; }
#endif

// Film stocks and metering constants.
constexpr float kHighlight=1.5f;
struct Stock {
    bool tungsten,infrared,kodachrome;
    float nightRef,nightSlope,nightMax;
};
constexpr Stock kStocks[]={
    {false,false,false,5,.2f,.7f},
    {true,false,false,7,.35f,1.3f},
    {false,true,false,5,.2f,.7f},
    {false,false,true,5,0,0}
};
inline float srgbOetf(float v) { return v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1 / 2.4f) - 0.055f; }
} // namespace

namespace {
float meterGain(const std::vector<float>& rgb, int w, int h, const Look& look, const Stock& st, float* sceneEVOut = nullptr) {
    if (sceneEVOut) *sceneEVOut = look.ev100;
#ifndef __ANDROID__
    if (const char* e = getenv("FIXGAIN")) return (float)atof(e);
#endif
    // centre-weighted log-average metering -> mid grey at 0.18, with a floor so noise-level blacks don't drag
    // it down, and capped so the brightest 2% stays on the print's shoulder instead of burning out
    double sl = 0, sw = 0;
    std::vector<float> ys;
    for (int y = std::min(4,h-1); y < h; y += 8)
        for (int x = std::min(4,w-1); x < w; x += 8) {
            const float* p = &rgb[((size_t)y * w + x) * 3];
            float Y = 0.2627f * p[0] + 0.678f * p[1] + 0.0593f * p[2];
            ys.push_back(std::min(Y, 1.f)); // HDR-recovered light sources must not steer the exposure
        }
    std::vector<float> srt = ys;
    std::nth_element(srt.begin(), srt.begin() + srt.size() * 98 / 100, srt.end());
    float hi = std::max(srt[srt.size() * 98 / 100], 1e-4f), floorY = hi / 256; // 8 stops below the highlights
    for (int y = std::min(4,h-1), i = 0; y < h; y += 8)
        for (int x = std::min(4,w-1); x < w; x += 8, i++) {
            float dx = (x - w / 2.f) / w, dy = (y - h / 2.f) / h;
            float wt = std::exp(-(dx * dx + dy * dy) / (2 * 0.3f * 0.3f));
            sl += wt * std::log(std::max(ys[i], floorY)); sw += wt;
        }
    float auto_ = std::clamp(std::min(0.18f / (float)std::exp(sl / sw), (st.kodachrome ? 0.90f : kHighlight) / hi), 0.25f, 64.f);
    // ev100 is the capture's exposure; the metering gain says how much darker the scene really was
    float sceneEV = look.ev100 - std::log2(auto_ / 1.5f);
    if (sceneEVOut) *sceneEVOut = sceneEV;
    float night = std::clamp((tun("NIGHT_REF", st.nightRef) - sceneEV) * tun("NIGHT_SLOPE", st.nightSlope), 0.f, tun("NIGHT_MAX", st.nightMax));
    float gain = auto_ * std::exp2(look.ev - night);
    if (getenv("GRAIN_DEBUG")) fprintf(stderr, "metering: log-avg %.5f p98 %.4f sceneEV %.1f night %.2f gain %.2f\n", std::exp(sl / sw), hi, sceneEV, night, gain);
    return gain;
}
// Linear P3 to rotated Display P3 RGBA8. Keep exposure and colour timing fixed.
void scanAndWrite(std::vector<float>& rgb,int w,int h,const Look& look,const Stock&,
                  uint8_t* out,int* outW,int* outH) {
    int ow=look.rotation%180?h:w;
    *outW=ow; *outH=look.rotation%180?w:h;
    parallelFor(h,[&](int y){
        for(int x=0;x<w;x++){
            auto* o=&rgb[((size_t)y*w+x)*3];
            int X, Y;
            switch (look.rotation) {
                case 90: X = h - 1 - y; Y = x; break;
                case 180: X = w - 1 - x; Y = h - 1 - y; break;
                case 270: X = y; Y = w - 1 - x; break;
                default: X = x; Y = y;
            }
            uint8_t* q = out + ((size_t)Y * ow + X) * 4;
            for (int c = 0; c < 3; c++) {
                float v = srgbOetf(std::clamp(o[c], 0.f, 1.f)) * 255.f + urand(x, y, 900 + c) - 0.5f;
                q[c] = (uint8_t)std::clamp(std::lround(v), 0L, 255L);
            }
            q[3] = 255;
        }
    });
}
} // namespace

#include "emulsion.inc"
#include "film_physical.inc"

void developRGB(std::vector<float>& rgb, int w, int h, const Look& look, uint8_t* out, int* outW, int* outH) {
    const Stock& st = kStocks[std::clamp(look.stock, 0, (int)(sizeof kStocks / sizeof *kStocks) - 1)];

    float sceneEV;
    const float gain = meterGain(rgb, w, h, look, st, &sceneEV);
    if (st.infrared) { developInfrared(rgb, w, h, look, st, gain, sceneEV, out, outW, outH); return; }
    if (st.kodachrome) { developKodachrome(rgb, w, h, look, st, gain, sceneEV, out, outW, outH); return; }
    negative(rgb,w,h,look,st,gain,sceneEV,out,outW,outH);
}

float previewRGB(const uint16_t* fr,int stride,const RawInfo& in,int ow,int oh,uint8_t* out,int zoom){
    // Same Bayer-aligned field of view as superRes2x. Use sensor coordinates
    // for lens shading, including when the preview is cropped.
    const int left=zoom==2?(in.w/4)&~1:0,top=zoom==2?(in.h/4)&~1:0;
    const int cropW=zoom==2?in.w/2:in.w,cropH=zoom==2?in.h/2:in.h;
    std::vector<float> lin((size_t)ow * oh * 3);
    int ch[4];
    for (int p = 0; p < 4; p++) ch[p] = chanAt(in.cfa, p);
    parallelFor(oh, [&](int oy) {
        int y0=top+((oy*cropH/oh)&~1);
        int y1=std::max(y0+2,top+(((oy+1)*cropH/oh)&~1));
        for (int ox = 0; ox < ow; ox++) {
            int x0=left+((ox*cropW/ow)&~1);
            int x1=std::max(x0+2,left+(((ox+1)*cropW/ow)&~1));
            double acc[4] = {}; int n = 0;
            for (int y = y0; y < y1 && y < in.h - 1; y += 2)
                for (int x = x0; x < x1 && x < in.w - 1; x += 2, n++)
                    for (int p = 0; p < 4; p++) acc[p] += fr[(size_t)(y + (p >> 1)) * stride + x + (p & 1)] - in.black[p];
            float c4[4] = {};
            for (int p = 0; p < 4; p++) c4[ch[p]] = (float)(acc[p] / std::max(n, 1)) / std::max(1.f, in.white - in.black[p]) * in.wb[ch[p]]
                * shadingGain(in,ch[p],.5f*(x0+x1-1),.5f*(y0+y1-1));
            float cam[3] = {c4[0], 0.5f * (c4[1] + c4[2]), c4[3]};
            float* o = &lin[((size_t)oy * ow + ox) * 3];
            for (int r = 0; r < 3; r++) o[r] = std::max(in.ccm[r * 3] * cam[0] + in.ccm[r * 3 + 1] * cam[1] + in.ccm[r * 3 + 2] * cam[2], 0.f);
        }
    });
    // exposure like a camera JPEG: log-average to mid grey, the brightest 2% kept below white
    double sl = 0; std::vector<float> ys((size_t)ow * oh);
    for (size_t i = 0; i < ys.size(); i++) { ys[i] = 0.2126f * lin[i * 3] + 0.7152f * lin[i * 3 + 1] + 0.0722f * lin[i * 3 + 2]; sl += std::log(std::max(ys[i], 1e-5f)); }
    std::nth_element(ys.begin(), ys.begin() + ys.size() * 98 / 100, ys.end());
    float g = std::min(0.18f / (float)std::exp(sl / ys.size()), 0.9f / std::max(ys[ys.size() * 98 / 100], 1e-5f));
    for (size_t i = 0; i < lin.size(); i++) out[i] = (uint8_t)std::lround(srgbOetf(std::clamp(lin[i] * g, 0.f, 1.f)) * 255.f);
    return g;
}

void develop(const float* bay, const RawInfo& in, const Look& look, uint8_t* out, int* outW, int* outH) {
    std::vector<float> rgb((size_t)in.w * in.h * 3);
    sceneLinear(bay, in, rgb.data());
    Look params=look;params.haloBayer=bay;params.haloWhite=in.hdrMax;
    developRGB(rgb, in.w, in.h, params, out, outW, outH);
}

} // namespace gc
