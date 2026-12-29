// SPDX-License-Identifier: MIT
// Shared end of the color kernels: R'G'B' (0..1) -> X'Y'Z' codes via kernels/color_math.h,
// optional X'Y'Z' tap, DC shift and ICT into the three wavelet input planes.
layout(set = 0, binding = 1, std430) readonly buffer EotfBuf { float v[]; } g_eotf;
layout(set = 0, binding = 2, std430) readonly buffer ParamsBuf { float v[]; } g_cp;
layout(set = 0, binding = 3, std430) writeonly buffer PlanesBuf { float v[]; } g_planes;
layout(set = 0, binding = 4, std430) writeonly buffer XyzBuf { uint16_t v[]; } g_xyz;
layout(set = 0, binding = 5, std430) readonly buffer Lut3Buf { float v[]; } g_lut3;

#define CP(i) g_cp.v[i]
#define EOTF(i) g_eotf.v[i]
#define LUT3(i) g_lut3.v[i]
#define GAIL_GLSL 1
#include "kernels/color_math.h"

void finishPixel(uint i, vec3 rgb, uint writeXyz, uint numPixels) {
    float cx, cy, cz;
    cm_rgb_to_xyz12(rgb.r, rgb.g, rgb.b, cx, cy, cz);
    if (writeXyz != 0u) {
        g_xyz.v[3u * i] = uint16_t(cx);
        g_xyz.v[3u * i + 1u] = uint16_t(cy);
        g_xyz.v[3u * i + 2u] = uint16_t(cz);
    }
    vec3 s = vec3(cx, cy, cz) - 2048.0;
    // The forward ICT (kernels/ict.h), kept as written here: the GPU's compiler orders these
    // sums by the form of the expression, and the codestreams depend on the last bit.
    g_planes.v[i] = 0.299 * s.x + 0.587 * s.y + 0.114 * s.z;
    g_planes.v[numPixels + i] = -0.16875 * s.x - 0.33126 * s.y + 0.5 * s.z;
    g_planes.v[2u * numPixels + i] = 0.5 * s.x - 0.41869 * s.y - 0.08131 * s.z;
}
