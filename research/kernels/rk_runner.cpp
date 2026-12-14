#include "rknn_api.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>

extern "C" int setup(const char *model, int cores, rknn_context *ctx) {
  int rc = rknn_init(
      ctx, (void *)model, 0,
      std::getenv("DEPTH_PROFILE") ? RKNN_FLAG_COLLECT_PERF_MASK : 0, nullptr);
  if (rc)
    return rc;
  rknn_sdk_version v{};
  if (!rknn_query(*ctx, RKNN_QUERY_SDK_VERSION, &v, sizeof(v)))
    std::fprintf(stderr, "runtime %s / driver %s\n", v.api_version,
                 v.drv_version);
  return rknn_set_core_mask(*ctx, static_cast<rknn_core_mask>(cores));
}

extern "C" int infer(rknn_context ctx, void *left, void *right, int pixels,
                     float *out) {
  rknn_input inputs[2]{};
  for (int i = 0; i < 2; ++i) {
    inputs[i].index = i;
    inputs[i].buf = i ? right : left;
    inputs[i].size = pixels * 3;
    inputs[i].type = RKNN_TENSOR_UINT8;
    inputs[i].fmt = RKNN_TENSOR_NHWC;
  }
  int rc = rknn_inputs_set(ctx, 2, inputs);
  if (rc)
    return rc;
  rc = rknn_run(ctx, nullptr);
  if (rc)
    return rc;
  rknn_output result{};
  result.want_float = 1;
  result.is_prealloc = 1;
  result.buf = out;
  result.size = pixels * sizeof(float);
  rc = rknn_outputs_get(ctx, 1, &result, nullptr);
  if (rc)
    return rc;
  return rknn_outputs_release(ctx, 1, &result);
}
extern "C" int close_model(rknn_context ctx) { return rknn_destroy(ctx); }

extern "C" const char *perf_detail(rknn_context ctx) {
  rknn_perf_detail detail{};
  if (rknn_query(ctx, RKNN_QUERY_PERF_DETAIL, &detail, sizeof(detail)))
    return nullptr;
  return detail.perf_data;
}
