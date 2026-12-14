#include "rknn_api.h"
#include <cstdio>
#include <cstring>
#include <vector>
extern "C" int blk_open(const char *path, rknn_context *ctx) {
  int rc = rknn_init(ctx, (void *)path, 0, 0, nullptr);
  if (rc)
    return rc;
  return rknn_set_core_mask(*ctx, RKNN_NPU_CORE_0_1_2);
}
extern "C" int blk_meta(rknn_context ctx, int output, int index, int *dims,
                        int *fmt, char *name) {
  rknn_tensor_attr attr{};
  attr.index = index;
  int rc =
      rknn_query(ctx, output ? RKNN_QUERY_OUTPUT_ATTR : RKNN_QUERY_INPUT_ATTR,
                 &attr, sizeof(attr));
  if (rc)
    return rc;
  *fmt = attr.fmt;
  if (attr.n_dims != 4)
    return -23;
  for (int j = 0; j < 4; ++j)
    dims[j] = attr.dims[j];
  std::snprintf(name, 256, "%s", attr.name);
  return 0;
}
extern "C" int blk_run(rknn_context ctx, int ni, void **in, int *bytes, int no,
                       void **out, int *outbytes) {
  std::vector<rknn_input> inputs(ni);
  for (int i = 0; i < ni; ++i) {
    inputs[i].index = i;
    inputs[i].type = RKNN_TENSOR_FLOAT32;
    inputs[i].fmt = RKNN_TENSOR_NHWC;
    inputs[i].buf = in[i];
    inputs[i].size = bytes[i];
  }
  int rc = rknn_inputs_set(ctx, ni, inputs.data());
  if (rc)
    return rc;
  rc = rknn_run(ctx, nullptr);
  if (rc)
    return rc;
  std::vector<rknn_output> outputs(no);
  for (int i = 0; i < no; ++i) {
    outputs[i].index = i;
    outputs[i].want_float = 1;
    outputs[i].is_prealloc = 1;
    outputs[i].buf = out[i];
    outputs[i].size = outbytes[i];
  }
  rc = rknn_outputs_get(ctx, no, outputs.data(), nullptr);
  if (rc)
    return rc;
  return rknn_outputs_release(ctx, no, outputs.data());
}
extern "C" int blk_close(rknn_context ctx) { return rknn_destroy(ctx); }
