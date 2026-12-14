#include <algorithm>
#include <arm_neon.h>
#include <cmath>
extern "C" void lookup(const float *L, const float *R, const float *G,
                       const float *disp, float *ev, int h, int w) {
  int n = h * w, gn = n / 4;
#pragma omp parallel for
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      int p = y * w + x, gi = y / 2 * (w / 2) + x / 2;
      float s = x - disp[p], t = disp[p] * 0.5f;
      int si = floorf(s), ti = floorf(t);
      float u = s - si, v = t - ti;
      const float *a = L + p * 96;
      int start = si - 4;
      float tmp[10] = {};
      if (start >= 0 && start + 9 < w) {
        const float *b = R + (y * w + start) * 96;
        float32x4_t vs[10] = {};
        for (int c = 0; c < 96; c += 4) {
          auto left = vld1q_f32(a + c);
#pragma GCC unroll 10
          for (int j = 0; j < 10; j++)
            vs[j] = vfmaq_f32(vs[j], left, vld1q_f32(b + 96 * j + c));
        }
        for (int j = 0; j < 10; j++)
          tmp[j] = vaddvq_f32(vs[j]);
      } else
        for (int j = 0; j < 10; j++) {
          int xi = start + j;
          if (xi >= 0 && xi < w) {
            auto b = R + (y * w + xi) * 96;
            float32x4_t z = vdupq_n_f32(0);
            for (int c = 0; c < 96; c += 4)
              z = vfmaq_f32(z, vld1q_f32(a + c), vld1q_f32(b + c));
            tmp[j] = vaddvq_f32(z);
          }
        }
      for (int j = 0; j < 9; j++) {
        ev[j * n + p] = (1 - u) * tmp[j] + u * tmp[j + 1];
        int g = ti - 4 + j;
        ev[(j + 9) * n + p] =
            ((g >= 0 && g < 24) ? (1 - v) * G[g * gn + gi] : 0) +
            ((g >= -1 && g < 23) ? v * G[(g + 1) * gn + gi] : 0);
      }
    }
  }
}
