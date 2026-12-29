// SPDX-License-Identifier: MIT
// Runtime-dispatched ARM SME (Streaming SVE) 9/7 column wavelet kernels for
// Apple M4+ and other ARMv9 CPUs with 512-bit streaming vectors (svcntw >= 16).
// Compiled as a separate translation unit with -march=armv8-a+sme so the rest of
// libgail stays baseline ARMv8.0 and runs on all M1-M3 Macs; functions here are
// entered only after the OS feature check in dwt_cpu.cpp confirms FEAT_SME.
#include <arm_sme.h>
#include <cstddef>

#include "kernels/dwt97.h"

namespace gail::detail {

namespace {

constexpr int kStrip = 16;

__arm_locally_streaming void liftStripSme(float* x, int n, int parity, float coef, svbool_t pg) {
    int i = parity;
    if (i == 0) {
        svfloat32_t a = svld1_f32(pg, x + kStrip);
        svfloat32_t cur = svld1_f32(pg, x);
        svst1_f32(pg, x, svmla_n_f32_x(pg, cur, svadd_f32_x(pg, a, a), coef));
        i = 2;
    }
    const int last = n - 1;
    for (; i < last; i += 2) {
        svfloat32_t a = svld1_f32(pg, x + (size_t)(i - 1) * kStrip);
        svfloat32_t b = svld1_f32(pg, x + (size_t)(i + 1) * kStrip);
        svfloat32_t cur = svld1_f32(pg, x + (size_t)i * kStrip);
        svst1_f32(pg, x + (size_t)i * kStrip, svmla_n_f32_x(pg, cur, svadd_f32_x(pg, a, b), coef));
    }
    if (i == last) {
        svfloat32_t a = svld1_f32(pg, x + (size_t)(last - 1) * kStrip);
        svfloat32_t cur = svld1_f32(pg, x + (size_t)last * kStrip);
        svst1_f32(pg, x + (size_t)last * kStrip, svmla_n_f32_x(pg, cur, svadd_f32_x(pg, a, a), coef));
    }
}

}  // namespace

__arm_locally_streaming bool armSmeHas16Floats() { return svcntw() >= 16; }

__arm_locally_streaming void fdwtColumnsSme(float* plane, int width, int h, int x0, int nx, float* strip) {
    if (h < 2) return;
    const svbool_t pg = svwhilelt_b32(0, nx);
    for (int y = 0; y < h; ++y) {
        svst1_f32(pg, strip + (size_t)y * kStrip, svld1_f32(pg, plane + (size_t)y * width + x0));
    }
    liftStripSme(strip, h, 1, (float)DWT97_ALPHA, pg);
    liftStripSme(strip, h, 0, (float)DWT97_BETA, pg);
    liftStripSme(strip, h, 1, (float)DWT97_GAMMA, pg);
    liftStripSme(strip, h, 0, (float)DWT97_DELTA, pg);
    const int sn = (h + 1) / 2;
    const float invK = (float)(1.0 / DWT97_K);
    const float k = (float)DWT97_K;
    for (int i = 0; i < sn; ++i) {
        svfloat32_t v = svld1_f32(pg, strip + (size_t)(2 * i) * kStrip);
        svst1_f32(pg, plane + (size_t)i * width + x0, svmul_n_f32_x(pg, v, invK));
    }
    for (int i = 0; i < h / 2; ++i) {
        svfloat32_t v = svld1_f32(pg, strip + (size_t)(2 * i + 1) * kStrip);
        svst1_f32(pg, plane + (size_t)(sn + i) * width + x0, svmul_n_f32_x(pg, v, k));
    }
}

__arm_locally_streaming void idwtColumnsSme(float* plane, int width, int h, int x0, int nx, float* strip) {
    if (h < 2) return;
    const svbool_t pg = svwhilelt_b32(0, nx);
    const int sn = (h + 1) / 2;
    const float k = (float)DWT97_K;
    const float invK = (float)(1.0 / DWT97_K);
    for (int i = 0; i < sn; ++i) {
        svfloat32_t v = svld1_f32(pg, plane + (size_t)i * width + x0);
        svst1_f32(pg, strip + (size_t)(2 * i) * kStrip, svmul_n_f32_x(pg, v, k));
    }
    for (int i = 0; i < h / 2; ++i) {
        svfloat32_t v = svld1_f32(pg, plane + (size_t)(sn + i) * width + x0);
        svst1_f32(pg, strip + (size_t)(2 * i + 1) * kStrip, svmul_n_f32_x(pg, v, invK));
    }
    liftStripSme(strip, h, 0, (float)-DWT97_DELTA, pg);
    liftStripSme(strip, h, 1, (float)-DWT97_GAMMA, pg);
    liftStripSme(strip, h, 0, (float)-DWT97_BETA, pg);
    liftStripSme(strip, h, 1, (float)-DWT97_ALPHA, pg);
    for (int y = 0; y < h; ++y) {
        svst1_f32(pg, plane + (size_t)y * width + x0, svld1_f32(pg, strip + (size_t)y * kStrip));
    }
}

}  // namespace gail::detail
