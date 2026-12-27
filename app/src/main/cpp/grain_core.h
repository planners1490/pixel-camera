// Grain core: RAW burst -> aligned Wiener merge -> demosaic -> negative/print film model.
// Pure C++17, no platform deps, so the same file is tested on the Mac (tools/host_test.cpp).
#pragma once
#include <cstdint>
#include <vector>

namespace gc {

// Row-major C1, calibration1, C2, calibration2. On failure keep HAL gains
// and CCM unchanged. Input and result WB order is R,Geven,Godd,B.
bool fixedFilmColor(bool tungsten,int ill1,int ill2,const float* matrices,
                    float* wb,float* ccm);

struct RawInfo {
    int w = 0, h = 0;
    int cfa = 0;               // Camera2 SENSOR_INFO_COLOR_FILTER_ARRANGEMENT: 0 RGGB, 1 GRBG, 2 GBRG, 3 BGGR
    float black[4] = {};       // by 2x2 position ((y&1)*2 + (x&1)), Camera2 black-level order
    float white = 1023;
    float noiseS[4] = {}, noiseO[4] = {}; // SENSOR_NOISE_PROFILE by 2x2 position, normalized units
    float wb[4] = {1, 1, 1, 1};           // COLOR_CORRECTION_GAINS: R, Geven, Godd, B
    float ccm[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}; // COLOR_CORRECTION_TRANSFORM row-major: WB'd camera -> linear sRGB
    const float* shading = nullptr;       // lens shading gains, shW*shH*4 [R,Geven,Godd,B], may be null
    int shW = 0, shH = 0;
    float hdrMax = 1;          // after recoverHighlights: values may reach this (true clip level in merged units)
};

struct Look {
    float ev = 0;              // exposure compensation in stops on top of auto metering
    float warmth = 0;          // printer-light timing, -1..1 (cool..warm)
    float tint = 0;            // -1..1 (green..magenta)
    float grain = 1;           // 0..2 multiplier
    float halation = 1;        // 0..2 multiplier
    float ev100 = 99;          // EV at ISO 100 of the capture exposure; with the metering gain gives the scene's
                               // brightness, which drives each stock's night key
    float noiseSd = -1;        // sensor noise left in the shadows of the merged burst (scene-linear sd); -1 unknown.
                               // Caps the film paths' shadow denoise so clean daylight frames keep their dark texture
    const float* nirMap = nullptr; // infrared estimate from the neural net: log2(NIR / luminance), nirW*nirH, sensor
    int nirW = 0, nirH = 0;        // orientation, covering the whole frame; null: colour table only
    float whiteU=0,whiteV=0;   // Estimated scene white in CIE 1976 u',v'. Zero means unavailable.
    bool flicker=false;        // Camera2 detected a 50/60 Hz lighting component
    float nirExposure=1;        // scene-linear to the neural input before sRGB encoding
    int stock = 0;             // film stock: 0 Grain (daylight 200), 1 Tungsten 800, 2 Infrared (Kodak HIE), 3 Kodachrome 64
    int rotation = 0;          // clockwise 0/90/180/270 applied to the output
    uint32_t seed = 1;
    // Opt in only after successful fixed-white calibration on a mobile Bayer sensor.
    bool sensorProfile=false;
    // Optional normalized CFA after highlight recovery, borrowed only during developRGB.
    const float* haloBayer=nullptr;
    // One byte per complete 2x2 cell. Aligned shortest-exposure saturation
    // before the denoising mean, borrowed only for the lifetime of this shot.
    const uint8_t* haloShort=nullptr;
    // The aligned bracket already supplies measured highlight energy.
    bool haloPeaks=false;
    float haloWhite=1.f;
    int haloZoom=1;
    float toSensor[9]={}, neutralSensor[3]={};
};

// Map a device-space Camera2 neutral point through the calibrated fixed
// transform. Does not change the stock balance or the output DNG.
void sceneWhite(Look& look,const RawInfo& in,const float* neutral);

// Recover the camera chromaticity from the calibrated scene pipeline.
bool configureSensor(Look& look,const RawInfo& in,const float* neutral);

// Aligns frames[1..n-1] to frames[0] and merges. frames are w*h uint16 with rowStride in pixels.
// out: w*h floats, black-subtracted, normalized to white (0..1, linear, not white balanced).
void mergeBurst(const uint16_t* const* frames, const int* rowStrides, int n, const RawInfo& info, float* out);

// Single frame to the same normalized float layout (no merge). Used for n == 1 and tests.
void normalize(const uint16_t* frame, int rowStride, const RawInfo& info, float* out);

// SENSOR_NOISE_PROFILE must be normalized (0..1 units); some HALs report raw DN or nothing.
// If the profile is implausible, estimate it from the frame (MAD of same-colour differences).
void sanitizeNoise(const uint16_t* frame, int rowStride, RawInfo& info);

// Restrict the high-SNR highlight path to sufficiently deep brackets
// on the 800T negative. The same choice drives recovery and extra return.
inline bool usePeakRecovery(const Look& look,const float* ratios,int ns){
    return look.stock==1 && look.halation>0 && ratios && ns>=2 && ratios[ns-1]>=8.f;
}

// Highlight recovery from short exposures in the burst: Bayer samples near clip in `merged` are replaced
// by the aligned short frames scaled by their exposure ratio (base/short, ascending). Updates info.hdrMax.
// Light sources then keep their true brightness, which drives halation and the film's highlight response.
void recoverHighlights(float* merged, const uint16_t* const* shorts, const int* strides, const float* ratios, int ns, RawInfo& info, std::vector<uint8_t>* clipped=nullptr, bool retainPeaks=false);

// Small display-referred sRGB view of one raw frame (block-averaged Bayer, white balance, colour matrix, auto
// exposure, sRGB curve): the input of the infrared estimator. out: ow*oh*3 bytes.
float previewRGB(const uint16_t* frame, int rowStride, const RawInfo& info, int ow, int oh, uint8_t* out, int zoom=1);

// Back to raw units for DNG (with dither), so a merged burst can be saved as a DNG.
void toRaw16(const float* in, const RawInfo& info, uint16_t* out);

// Full development to display-referred Display P3 (sRGB transfer), RGBA8.
// outW/outH receive the rotated size; out must hold w*h*4 bytes.
void develop(const float* bayer, const RawInfo& info, const Look& look, uint8_t* out, int* outW, int* outH);

// 2x zoom: multi-frame super-resolution of the centred half-size crop, output at full w*h.
// merged (mergeBurst output, may be null) fills in where motion leaves too few frames.
// rgb: w*h*3 scene-linear Rec.2020 (same space as sceneLinear), ready for developRGB.
void superRes2x(const uint16_t* const* frames, const int* rowStrides, int n, const RawInfo& info, const float* merged, float* rgb);

// Film model + display transform on scene-linear Rec.2020 (rgb is used as scratch).
void developRGB(std::vector<float>& rgb, int w, int h, const Look& look, uint8_t* out, int* outW, int* outH);

// Same as develop up to scene-linear Rec.2020 (before the film model); w*h*3 floats. For tests.
void sceneLinear(const float* bayer, const RawInfo& info, float* rgb);

void filmPreview(uint8_t* dst,int stock);
void slidePreview(uint8_t* dst);
} // namespace gc
