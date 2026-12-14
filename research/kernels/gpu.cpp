#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
static void check(int rc, int line) {
  if (rc)
    throw runtime_error("CL rc=" + to_string(rc) + " line=" + to_string(line));
}
#define chk(op) check((op), __LINE__)
cl_context ctx;
cl_command_queue q;
cl_program prog;
map<string, cl_kernel> ks;
cl_mem buf(int bytes, void *ptr = nullptr) {
  int rc;
  auto v =
      clCreateBuffer(ctx, CL_MEM_READ_WRITE | (ptr ? CL_MEM_COPY_HOST_PTR : 0),
                     bytes, ptr, &rc);
  chk(rc);
  return v;
}
template <class... A>
void run(const char *name, size_t x, size_t y, A... args) {
  auto &k = ks[name];
  int rc;
  if (!k) {
    k = clCreateKernel(prog, name, &rc);
    chk(rc);
  }
  int i = 0;
  (chk(clSetKernelArg(k, i++, sizeof(args), &args)), ...);
  size_t dim[] = {x, y};
  chk(clEnqueueNDRangeKernel(q, k, 2, nullptr, dim, nullptr, 0, nullptr,
                             nullptr));
}
constexpr int P = 128 * 136, F = P * 128;
cl_mem src, x, z, u, v, Q, K, V, T, S, Y, w[2];
extern "C" int init(const char *file, void *w0, void *w1) {
  try {
    cl_platform_id plat;
    cl_device_id dev;
    int rc;
    chk(clGetPlatformIDs(1, &plat, nullptr));
    chk(clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, nullptr));
    char name[256];
    chk(clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(name), name, nullptr));
    cerr << name << endl;
    ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &rc);
    chk(rc);
    q = clCreateCommandQueue(ctx, dev, 0, &rc);
    chk(rc);
    ifstream f(file);
    string s((istreambuf_iterator<char>(f)), {});
    auto str = s.c_str();
    prog = clCreateProgramWithSource(ctx, 1, &str, nullptr, &rc);
    chk(rc);
    rc = clBuildProgram(prog, 1, &dev, "-cl-std=CL1.2 -cl-mad-enable", nullptr,
                        nullptr);
    if (rc) {
      char msg[8192] = {};
      clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof(msg), msg,
                            nullptr);
      cerr << msg << endl;
      chk(rc);
    }
    src = buf(4 * F);
    x = buf(2 * F);
    z = buf(2 * F);
    u = buf(2 * F);
    v = buf(2 * F);
    Q = buf(2 * F);
    K = buf(2 * F);
    V = buf(2 * F);
    T = buf(2 * F);
    S = buf(2 * P * 136);
    Y = buf(2 * F);
    w[0] = buf(12 * 129 * 128 * 2, w0);
    w[1] = buf(12 * 129 * 128 * 2, w1);
    return 0;
  } catch (exception &e) {
    cerr << e.what() << endl;
    return -1;
  }
}
extern "C" int compute(int id, float *input, float *out) {
  try {
    chk(clEnqueueWriteBuffer(q, src, CL_FALSE, 0, 4 * F, input, 0, nullptr,
                             nullptr));
    run("pack", 128, P, src, x);
    for (int block = 0; block < 2; block++) {
      auto linear = [&](int i, cl_mem a, cl_mem skip, cl_mem b, int mode) {
        run("linear", 16, P / 4, a, w[id], skip, b, block * 6 + i, mode);
      };
      run("norm", P, 1, x, u);
      linear(0, u, x, Q, 0);
      linear(1, u, x, K, 0);
      linear(2, u, x, V, 0);
      run("transpose_k", 128, P, K, T);
      run("bmm", 17, P / 4, Q, T, S, 1 - block, 1);
      run("probabilities", P, 1, S);
      run("bmm", 16, P / 4, S, V, Y, 1 - block, 0);
      linear(3, Y, x, z, 1);
      run("norm", P, 1, z, u);
      linear(4, u, x, v, 2);
      linear(5, v, z, x, 1);
    }
    run("unpack", 128, P, x, src);
    chk(clEnqueueReadBuffer(q, src, CL_TRUE, 0, 4 * F, out, 0, nullptr,
                            nullptr));
    return 0;
  } catch (exception &e) {
    cerr << e.what() << endl;
    return -1;
  }
}
