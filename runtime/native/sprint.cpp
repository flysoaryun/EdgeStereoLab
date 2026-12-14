#include "rknn_api.h"
#include <algorithm>
#include <arm_neon.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using halfp = __fp16;
using Timer = std::chrono::steady_clock;
static void ck(int rc) {
  if (rc)
    throw runtime_error("RKNN error " + to_string(rc));
}
struct T {
  rknn_tensor_attr attr{};
  rknn_tensor_mem *m = nullptr;
  bool own = false;
  unsigned char *buf() { return (unsigned char *)m->virt_addr; }
  int size() { return attr.size_with_stride; }
  int pack() { return attr.dims[4]; }
  float val(int i) { return float(((halfp *)buf())[i]); }
  void set(int i, float f) { ((halfp *)buf())[i] = f; }
};
struct Stage {
  rknn_context h = 0;
  map<string, T> ts;
  Stage(const string &path, int core) {
    ck(rknn_init(&h, (void *)path.c_str(), 0,
                 getenv("PERF_LOG") ? RKNN_FLAG_COLLECT_PERF_MASK : 0,
                 nullptr));
    ck(rknn_set_core_mask(h, (rknn_core_mask)core));
    rknn_input_output_num n{};
    ck(rknn_query(h, RKNN_QUERY_IN_OUT_NUM, &n, sizeof(n)));
    for (int o = 0; o <= 1; o++)
      for (int i = 0; i < (o ? n.n_output : n.n_input); i++) {
        rknn_tensor_attr a{};
        a.index = i;
        ck(rknn_query(h, (rknn_query_cmd)(8 + o), &a, sizeof(a)));
        if (a.type != RKNN_TENSOR_FLOAT16)
          throw runtime_error("non-FP16 data");
        a.pass_through = 1;
        T &t = ts[a.name];
        t.attr = a;
      }
  }
  T &operator[](const string &k) { return ts.at(k); }
  void link(string name, T &t) {
    auto &v = ts.at(name);
    if (v.size() == t.size() && v.attr.type == t.attr.type &&
        v.attr.fmt == t.attr.fmt && v.attr.zp == t.attr.zp &&
        v.attr.scale == t.attr.scale)
      v.m = t.m;
  }
  void bind() {
    for (auto &kv : ts) {
      T &t = kv.second;
      if (!t.m) {
        t.own = true;
        t.m = rknn_create_mem(h, t.size());
        if (!t.m)
          throw runtime_error("alloc");
        memset(t.buf(), 0, t.size());
      }
      ck(rknn_set_io_mem(h, t.m, &t.attr));
    }
  }
  void run() {
    ck(rknn_run(h, nullptr));
    if (getenv("PERF_LOG")) {
      rknn_perf_detail pd{};
      if (!rknn_query(h, RKNN_QUERY_PERF_DETAIL, &pd, sizeof(pd)) &&
          pd.perf_data)
        fwrite(pd.perf_data, 1, pd.data_len, stderr);
    }
  }
  ~Stage() {
    for (auto &kv : ts)
      if (kv.second.own)
        rknn_destroy_mem(h, kv.second.m);
    if (h)
      rknn_destroy(h);
  }
};
const int W = 136, H = 64, N = W * H;
extern "C" void lookup(const float *, const float *, const float *,
                       const float *, float *, int, int);
static void move(T &dst, T &src, int n, int channels) {
  if (dst.m == src.m)
    return;
  if (dst.size() == src.size() && dst.attr.type == src.attr.type &&
      dst.attr.fmt == src.attr.fmt && dst.attr.zp == src.attr.zp &&
      dst.attr.scale == src.attr.scale) {
    memcpy(dst.buf(), src.buf(), dst.size());
    return;
  }
  int k = src.pack(), l = dst.pack();
#pragma omp parallel for
  for (int c = 0; c < channels; c++)
    for (int x = 0; x < n; x++) {
      float val = src.val((c / k * n + x) * k + c % k);
      if (dst.attr.fmt == RKNN_TENSOR_NCHW)
        dst.set(c * n + x, val);
      else
        dst.set((c / l * n + x) * l + c % l, val);
    }
}
static void unpack(T &src, float *dst, int n, int nc) {
  int k = src.pack();
#pragma omp parallel for
  for (int i = 0; i < nc; i++)
    for (int p = 0; p < n; p++)
      dst[i * n + p] = src.val((i / k * n + p) * k + i % k);
}
static void trans(T &src, float *dst) {
  int k = src.pack();
#pragma omp parallel for
  for (int p = 0; p < N; p++)
    for (int c = 0; c < 96; c += k) {
      auto a = dst + p * 96 + c;
      int pos = (c / k * N + p) * k;
      halfp *b = (halfp *)src.buf() + pos;
      vst1q_f32(a, vcvt_f32_f16(vld1_f16(b)));
      vst1q_f32(a + 4, vcvt_f32_f16(vld1_f16(b + 4)));
    }
}

// align_corners=True, 32x68 to 64x136, NC1HWC2 memory, eight channels per
// vector
static void enlarge(T &in, T &out) {
  if (in.pack() != 8 || out.pack() != 8 || in.attr.dims[3] != 68 ||
      out.attr.dims[3] != 136 || in.size() < 96 * 32 * 68 * 2 ||
      out.size() < 96 * 64 * 136 * 2)
    throw runtime_error("unsupported resize storage");
  auto p = (halfp *)in.buf();
  auto q = (halfp *)out.buf();
#pragma omp parallel for
  for (int i = 0; i < 12 * 64; i++) {
    int y = i % 64, group = i / 64;
    float src = y * (31.0f / 63);
    int u = min(31, int(src));
    float a = src - u;
    auto top = p + (group * 32 + u) * 68 * 8;
    auto lower_row = top + (u == 31 ? 0 : 68 * 8);
    float32x4_t buf[2][69];
    for (int k = 0; k < 2; k++) {
      for (int x = 0; x < 68; x++) {
        auto t = vcvt_f32_f16(vld1_f16(top + 8 * x + 4 * k)),
             b = vcvt_f32_f16(vld1_f16(lower_row + 8 * x + 4 * k));
        buf[k][x] = vfmaq_n_f32(t, vsubq_f32(b, t), a);
      }
      buf[k][68] = buf[k][67];
      for (int x = 0; x < W; x++) {
        float col = x * (67.0f / 135);
        int l = min(67, int(col));
        auto t = buf[k][l], b = buf[k][l + 1];
        vst1_f16(q + (i * W + x) * 8 + 4 * k,
                 vcvt_f16_f32(vfmaq_n_f32(t, vsubq_f32(b, t), col - l)));
      }
    }
  }
}
#include "accel.h"
#include <memory>
// Fixed 544 x 256 input. All stages share a single synchronous frame.
struct Engine {
  Stage e, a, b, c, u;
  unique_ptr<Stage> geometry;
  vector<float> x, y, g, d, ev;
  bool expand;
  Engine(const string &root, bool fast, int core = 7)
      : e(root + (fast ? "/opt/feature.rknn" : "/split544/enc.rknn"), core),
        a(root + (fast ? "/opt/wide.rknn" : "/opt/first.rknn"), core),
        b(root + "/opt/loop.rknn", core), c(root + "/opt/fine.rknn", core),
        u(root + (fast ? "/opt/logits.rknn" : "/split544/end.rknn"), core),
        x(N * 96), y(N * 96), g(N * 6), d(N), ev(N * 18) {
    for (auto tag : {"xl", "xr"})
      if (e[tag].pack() != 8)
        throw runtime_error("feature pack");
    expand = a["coarse"].attr.n_elems == N * 96;
    e.bind();
    if (e.ts.count("lo")) {
      geometry.reset(new Stage(root + "/opt/geometry.rknn", core));
      for (auto k : {"att0", "att2", "att4"})
        geometry->link(k, e[k]);
      geometry->bind();
    }
    a.link("a", e["a"]);
    if (!expand)
      a.link("coarse", e["coarse"]);
    a.bind();
    b.link("ctx", a["ctx"]);
    b.link("hidden", a["hidden"]);
    b.bind();
    c.link("ctx", a["ctx"]);
    c.link("hidden", b["new"]);
    c.bind();
    u.link("stem", e["stem"]);
    u.link("mask", c["mask2"]);
    u.bind();
  }
  void frame(const unsigned char *l, const unsigned char *r, float *out,
             float *tm) {
    if (e["left"].size() < 16 * N * 3 * 2 || e["right"].size() < 16 * N * 3 * 2)
      throw runtime_error("input layout");
    auto start = Timer::now();
    auto step = [&]() {
      auto stop = Timer::now();
      *tm++ = chrono::duration<float, milli>(stop - start).count();
      start = stop;
    };
    T &li = e["left"], &ri = e["right"];
    {
      auto p = (halfp *)li.buf();
      auto q = (halfp *)ri.buf();
#pragma omp parallel for
      for (int j = 0; j < 16 * N * 3; j++) {
        p[j] = float(l[j]);
        q[j] = float(r[j]);
      }
    }
    e.run();
    Stage &geo = geometry ? *geometry : e;
    if (geometry) {
      for (auto k : {"att0", "att2", "att4"})
        if (geo[k].m != e[k].m)
          memcpy(geo[k].buf(), e[k].buf(), geo[k].size());
      cost(e["lo"], e["ro"], geo["cost"]);
      geo.run();
    }
    step();
    trans(e["xl"], x.data());
    trans(e["xr"], y.data());
    unpack(geo["geo"], g.data(), N / 4, 24);
    move(a["a"], e["a"], N, 96);
    if (expand)
      enlarge(e["coarse"], a["coarse"]);
    else
      move(a["coarse"], e["coarse"], N / 4, 96);
    step();
    T *prev = &geo["d0"];
    // First update, two shared updates, then an update that also emits the
    // mask.
    for (int i = 0; i < 4; i++) {
      auto &st = i == 0 ? a : (i == 3 ? c : b);
      T &td = st[i ? "d1" : "d0"], &evin = st["ev"];
      unpack(*prev, d.data(), N, 1);
      for (int j = 0; j < N; j++)
        td.set(j / W * (td.attr.w_stride ? td.attr.w_stride : W) + j % W, d[j]);
      if (i) {
        move(st["hidden"], i == 1 ? a["hidden"] : b["new"], N, 64);
        if (i == 1 || i == 3)
          move(st["ctx"], a["ctx"], N, 192);
      }
      lookup(x.data(), y.data(), g.data(), d.data(), ev.data(), H, W);
      int k = evin.pack();
      if (k != 8 || evin.size() < N * 24 * 2)
        throw runtime_error("evidence layout");
#pragma omp parallel for
      for (int c = 0; c < 18; c++)
        for (int j = 0; j < N; j++)
          evin.set((c / k * N + j) * k + c % k, ev[c * N + j]);
      step();
      st.run();
      step();
      prev = &st[i ? "d2" : "d1"];
    }
    move(u["stem"], e["stem"], N * 4, 32);
    move(u["mask"], c["mask2"], N, 32);
    if (u.ts.count("preShuffle")) {
      u.run();
      lift(u["preShuffle"], *prev, out);
      step();
      return;
    }
    T &td = u["d1"];
    for (int j = 0; j < N; j++)
      td.set(j / W * (td.attr.w_stride ? td.attr.w_stride : W) + j % W,
             prev->val(j * prev->pack()));
    u.run();
    auto &z = u["disp"];
    auto p = (halfp *)z.buf();
    int stride = z.pack();
    if (stride < 1 || z.size() < stride * N * 16 * 2)
      throw runtime_error("out layout");
#pragma omp parallel for
    for (int j = 0; j < N * 16; j++)
      out[j] = float(p[j * stride]);
    step();
  }
};
extern "C" Engine *init_engine(const char *root, int fast) {
  try {
    return new Engine(root, fast != 0);
  } catch (exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return nullptr;
  }
}
extern "C" int frame(Engine *e, unsigned char *l, unsigned char *r, float *out,
                     float *times) {
  try {
    e->frame(l, r, out, times);
    return 0;
  } catch (exception &x) {
    fprintf(stderr, "%s\n", x.what());
    return -1;
  }
}
extern "C" void destroy(Engine *e) { delete e; }
