static void cost(T &l, T &r, T &dest) {
  constexpr int w = W / 2, n = N / 4;
  if (l.pack() != 8 || r.pack() != 8 || dest.pack() != 8)
    throw runtime_error("cost layout");
  auto lp = (halfp *)l.buf(), rp = (halfp *)r.buf(), op = (halfp *)dest.buf();
#pragma omp parallel for
  for (int row = 0; row < H / 2; row++) {
    alignas(64) halfp piv[w + 24][96] = {};
    for (int c = 0; c < 12; c++)
      for (int j = 0; j < w; j++)
        vst1q_f16(piv[j + 24] + c * 8,
                  vld1q_f16(rp + 8 * (c * n + row * w + j)));
    for (int j = 0; j < w; j++) {
      int p = row * w + j;
      for (int t = 0; t < 3; t++) {
        float32x4_t sum[8] = {};
        for (int c = 0; c < 12; c++) {
          auto a = vld1q_f16(lp + 8 * (c * n + p));
#pragma GCC unroll 8
          for (int i = 0; i < 8; i++) {
            auto v = vmulq_f16(a, vld1q_f16(piv[j + 24 - 8 * t - i] + 8 * c));
            sum[i] =
                vaddq_f32(sum[i], vaddq_f32(vcvt_f32_f16(vget_low_f16(v)),
                                            vcvt_f32_f16(vget_high_f16(v))));
          }
        }
        for (int i = 0; i < 8; i++)
          op[8 * (t * n + p) + i] = vaddvq_f32(sum[i]) * (1.f / 96);
      }
    }
  }
}
inline float32x4_t negexp(float32x4_t x) {
  x = vmaxq_f32(x, vdupq_n_f32(-80.f));
  auto q = vrndnq_f32(vmulq_n_f32(x, 1.44269504089f));
  auto a = vfmsq_n_f32(x, q, .69314718056f);
  auto p = vfmaq_n_f32(vdupq_n_f32(1.f / 120), a, 1.f / 720);
  p = vfmaq_f32(vdupq_n_f32(1.f / 24), p, a);
  p = vfmaq_f32(vdupq_n_f32(1.f / 6), p, a);
  p = vfmaq_f32(vdupq_n_f32(.5f), p, a);
  p = vfmaq_f32(vdupq_n_f32(1.f), p, a);
  p = vfmaq_f32(vdupq_n_f32(1.f), p, a);
  auto s = vshlq_n_s32(vaddq_s32(vdupq_n_s32(127), vcvtq_s32_f32(q)), 23);
  return vmulq_f32(p, vreinterpretq_f32_s32(s));
}
static void lift(T &logits, T &d, float *out) {
  if (logits.pack() != 8 || d.pack() != 8)
    throw runtime_error("logit layout");
  auto z = (halfp *)logits.buf(), dp = (halfp *)d.buf();
#pragma omp parallel for
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++) {
      float patch[9];
      for (int k = 0; k < 9; k++) {
        int a = y + k / 3 - 1, b = x + k % 3 - 1;
        patch[k] = (unsigned(a) < H && unsigned(b) < W)
                       ? 4.f * float(dp[8 * (a * W + b)])
                       : 0.f;
      }
      for (int j = 0; j < 4; j++) {
        int i = (2 * y + j / 2) * 2 * W + 2 * x + j % 2;
        float32x4_t v[9], mx = vdupq_n_f32(-65504.f);
#pragma GCC unroll 9
        for (int k = 0; k < 9; k++) {
          v[k] = vcvt_f32_f16(
              vld1_f16(z + 8 * (i + k / 2 * (4 * N)) + 4 * (k % 2)));
          mx = vmaxq_f32(v[k], mx);
        }
        float32x4_t count = vdupq_n_f32(0), val = count;
        for (int k = 0; k < 9; k++) {
          auto q = negexp(vsubq_f32(v[k], mx));
          count = vaddq_f32(count, q);
          val = vfmaq_n_f32(val, q, patch[k]);
        }
        auto result = vdivq_f32(val, count);
        int off = (4 * y + 2 * (j / 2)) * 4 * W + 4 * x + 2 * (j % 2);
        vst1_f32(out + off, vget_low_f32(result));
        vst1_f32(out + off + 4 * W, vget_high_f32(result));
      }
    }
}
