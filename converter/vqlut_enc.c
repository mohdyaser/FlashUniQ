/* FlashUniQ Fast C Encoder: 16-point Walsh-Hadamard (H_16) + 2D Voronoi VQ2D_K256 (4.25 bpw) */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define SIGN16     0x5A3Cu
#define GRID_N     1024
#define GRID_LIM   4.0f
#define GRID_SCALE ((GRID_N - 1) / (2.0f * GRID_LIM))

static inline uint16_t f32_to_f16(float f) {
    __fp16 h = (__fp16)f;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

static inline float f16_to_f32(uint16_t u) {
    __fp16 h;
    memcpy(&h, &u, 2);
    return (float)h;
}

static inline void fwht16_sign(const float * in, float * out) {
    float v[16];
    for (int i = 0; i < 16; i++) {
        float s = ((SIGN16 >> i) & 1u) ? -1.0f : 1.0f;
        v[i] = in[i] * s;
    }
    for (int len = 1; len < 16; len <<= 1) {
        for (int i = 0; i < 16; i += (len << 1)) {
            for (int j = 0; j < len; j++) {
                float a = v[i + j];
                float b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 16; i++) out[i] = v[i] * 0.25f;
}

static inline uint8_t lookup_voronoi(const uint8_t * grid, float x, float y) {
    float fx = (x + GRID_LIM) * GRID_SCALE;
    float fy = (y + GRID_LIM) * GRID_SCALE;
    int ix = (int)(fx + 0.5f);
    int iy = (int)(fy + 0.5f);
    if (ix < 0) ix = 0; else if (ix >= GRID_N) ix = GRID_N - 1;
    if (iy < 0) iy = 0; else if (iy >= GRID_N) iy = GRID_N - 1;
    return grid[iy * GRID_N + ix];
}

/* Encodes [rows x cols] FP32 weights (cols % 256 == 0) into 136-byte VQ2D_K256 blocks (4.25 bpw). */
void encode_rows_vqlut256(const float * W, int rows, int cols, const uint8_t * grid256, uint8_t * out) {
    int nb = cols / 256;
    for (int r = 0; r < rows; r++) {
        const float * wr = W + (size_t)r * cols;
        for (int b = 0; b < nb; b++) {
            float rot[256];
            for (int il = 0; il < 16; il++) {
                fwht16_sign(wr + b * 256 + il * 16, rot + il * 16);
            }
            uint8_t  * dst    = out + ((size_t)r * nb + b) * 136;
            uint16_t * scales = (uint16_t *)dst;
            uint8_t  * qs     = dst + 8;
            for (int g = 0; g < 4; g++) {
                float e = 0.0f;
                const float * rg = rot + g * 64;
                for (int i = 0; i < 64; i++) e += rg[i] * rg[i];
                float sc = sqrtf(e * (1.0f / 64.0f) + 1e-12f);
                uint16_t sch = f32_to_f16(sc);
                scales[g] = sch;
                float d = f16_to_f32(sch);
                float inv_d = d > 1e-12f ? (1.0f / d) : 0.0f;
                for (int p = 0; p < 32; p++) {
                    qs[g * 32 + p] = lookup_voronoi(grid256, rg[2 * p] * inv_d, rg[2 * p + 1] * inv_d);
                }
            }
        }
    }
}
