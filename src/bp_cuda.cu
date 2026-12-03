#include "bp_cuda.h"
#include "bp_core.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace qldpc {

namespace {

void check(cudaError_t e, const char *what) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(e));
}

template <class T> struct DevBuf {
  T *p = nullptr;
  size_t count = 0;
  DevBuf() = default;
  explicit DevBuf(size_t n) : count(n) {
    check(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)), "cudaMalloc");
  }
  DevBuf(const DevBuf &) = delete;
  DevBuf &operator=(const DevBuf &) = delete;
  DevBuf &operator=(DevBuf &&o) noexcept {
    std::swap(p, o.p);
    std::swap(count, o.count);
    return *this;
  }
  ~DevBuf() {
    if (p)
      cudaFree(p);
  }
  void upload(const T *src, size_t n) {
    check(cudaMemcpy(p, src, n * sizeof(T), cudaMemcpyHostToDevice), "upload");
  }
  void download(T *dst, size_t n) const {
    check(cudaMemcpy(dst, p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
  }
  void zero(size_t n) { check(cudaMemset(p, 0, n * sizeof(T)), "cudaMemset"); }
};

__device__ inline size_t gid() { return size_t(blockIdx.x) * blockDim.x + threadIdx.x; }

__global__ void k_init(size_t total, int nnz, const int *col, const double *prior, double *v2c) {
  const size_t i = gid();
  if (i < total)
    v2c[i] = prior[col[i % nnz]];
}

// One thread per (syndrome, check).
__global__ void k_check(size_t total, int m, int nnz, const int *row_ptr, const uint8_t *synd,
                        const double *v2c, double *c2v, const uint8_t *done, int method,
                        double alpha, double clip_value) {
  const size_t i = gid();
  if (i >= total)
    return;
  const size_t b = i / m;
  if (done[b])
    return;
  const int r = int(i % m);
  core::check_update(row_ptr[r], row_ptr[r + 1], v2c + b * nnz, c2v + b * nnz, synd[i] != 0,
                     method, alpha, clip_value);
}

// One thread per (syndrome, variable).
__global__ void k_var(size_t total, int n, int nnz, const int *col_ptr, const int *col_edge,
                      const double *prior, const double *c2v, double *v2c, double *post,
                      const uint8_t *done, double clip_value) {
  const size_t i = gid();
  if (i >= total)
    return;
  const size_t b = i / n;
  if (done[b])
    return;
  const int v = int(i % n);
  post[i] = core::var_update(col_edge + col_ptr[v], col_ptr[v + 1] - col_ptr[v], prior[v],
                             c2v + b * nnz, v2c + b * nnz, clip_value);
}

// Flags a syndrome as unsatisfied if any of its checks fails. Concurrent
// writers all store 1, so the race is benign.
__global__ void k_parity(size_t total, int m, int n, const int *row_ptr, const int *col,
                         const double *post, const uint8_t *synd, const uint8_t *done,
                         uint8_t *unsat) {
  const size_t i = gid();
  if (i >= total)
    return;
  const size_t b = i / m;
  if (done[b])
    return;
  const int r = int(i % m);
  if (!core::check_satisfied(row_ptr[r], row_ptr[r + 1], col, post + b * n, synd[i] != 0))
    unsat[b] = 1;
}

__global__ void k_mark(size_t batch, const uint8_t *unsat, uint8_t *done, int *iters, int it) {
  const size_t b = gid();
  if (b < batch && !done[b] && !unsat[b]) {
    done[b] = 1;
    iters[b] = it;
  }
}

__global__ void k_hard(size_t total, const double *post, uint8_t *hard) {
  const size_t i = gid();
  if (i < total)
    hard[i] = post[i] <= 0.0 ? 1 : 0;
}

__global__ void k_fill_int(size_t total, int *dst, int value) {
  const size_t i = gid();
  if (i < total)
    dst[i] = value;
}

// Whole BP loop for one syndrome per block. Threads stride over checks, then
// variables, with block-level barriers between phases, so a decode costs one
// launch and no host round trips. `iters`, `done` and `hard` live in one
// output buffer.
__global__ void k_bp_block(int m, int n, int nnz, const int *row_ptr, const int *col,
                           const int *col_ptr, const int *col_edge, const double *prior,
                           const uint8_t *synd_all, double *v2c_all, double *c2v_all,
                           double *post_all, int *iters, uint8_t *done, uint8_t *hard_all,
                           int method, double scale_factor, double clip_value, int max_iterations,
                           int iter_per_check) {
  __shared__ int unsat;
  const size_t b = blockIdx.x;
  const int T = blockDim.x, t = threadIdx.x;
  const uint8_t *synd = synd_all + b * m;
  double *v2c = v2c_all + b * nnz, *c2v = c2v_all + b * nnz, *post = post_all + b * n;

  for (int e = t; e < nnz; e += T)
    v2c[e] = prior[col[e]];
  __syncthreads();

  int used = max_iterations;
  bool converged = false;
  for (int it = 0; it < max_iterations; ++it) {
    const double alpha = core::min_sum_alpha(scale_factor, it);
    for (int r = t; r < m; r += T)
      core::check_update(row_ptr[r], row_ptr[r + 1], v2c, c2v, synd[r] != 0, method, alpha,
                         clip_value);
    __syncthreads();
    for (int v = t; v < n; v += T)
      post[v] = core::var_update(col_edge + col_ptr[v], col_ptr[v + 1] - col_ptr[v], prior[v],
                                 c2v, v2c, clip_value);
    if (t == 0)
      unsat = 0;
    __syncthreads();
    if ((it + 1) % iter_per_check != 0 && it != max_iterations - 1)
      continue;
    bool bad = false;
    for (int r = t; r < m; r += T)
      if (!core::check_satisfied(row_ptr[r], row_ptr[r + 1], col, post, synd[r] != 0))
        bad = true;
    if (bad)
      unsat = 1; // every writer stores 1
    __syncthreads();
    // All threads read the same value, so the whole block leaves together.
    if (!unsat) {
      converged = true;
      used = it + 1;
      break;
    }
  }

  uint8_t *hard = hard_all + b * n;
  for (int v = t; v < n; v += T)
    hard[v] = post[v] <= 0.0 ? 1 : 0;
  if (t == 0) {
    done[b] = converged ? 1 : 0;
    iters[b] = used;
  }
}

const int kBlock = 256;
const int kMaxBlockThreads = 1024;
// Above this many checks or variables one block per syndrome does too much
// serial work, and the per-iteration launch path takes over.
const int kBlockPathLimit = 16 * kMaxBlockThreads;
inline unsigned blocks(size_t total) { return unsigned((total + kBlock - 1) / kBlock); }

} // namespace

struct CudaBp::Impl {
  int m, n, nnz;
  BpParams p;
  size_t max_batch;
  DevBuf<int> row_ptr, col, col_ptr, col_edge, iters;
  DevBuf<double> prior, v2c, c2v, post;
  DevBuf<uint8_t> synd, done, unsat, hard;
  std::vector<uint8_t> done_host;

  // Single-launch path.
  bool block_path = false;
  int block_threads = 0;
  DevBuf<uint8_t> out; // [iters: 4B][done: B][hard: B*n]
  std::vector<uint8_t> out_host;
};

CudaBp::CudaBp(const Graph &g, const std::vector<double> &prior, const BpParams &p,
               size_t max_batch)
    : impl_(new Impl) {
  Impl &d = *impl_;
  d.m = g.m;
  d.n = g.n;
  d.nnz = g.nnz;
  d.p = p;
  d.max_batch = max_batch;
  const size_t B = max_batch;
  d.row_ptr = DevBuf<int>(g.m + 1);
  d.col = DevBuf<int>(g.nnz);
  d.col_ptr = DevBuf<int>(g.n + 1);
  d.col_edge = DevBuf<int>(g.nnz);
  d.prior = DevBuf<double>(g.n);
  d.row_ptr.upload(g.row_ptr.data(), g.m + 1);
  d.col.upload(g.col.data(), g.nnz);
  d.col_ptr.upload(g.col_ptr.data(), g.n + 1);
  d.col_edge.upload(g.col_edge.data(), g.nnz);
  d.prior.upload(prior.data(), g.n);
  d.v2c = DevBuf<double>(B * g.nnz);
  d.c2v = DevBuf<double>(B * g.nnz);
  d.post = DevBuf<double>(B * g.n);
  d.synd = DevBuf<uint8_t>(B * g.m);
  d.hard = DevBuf<uint8_t>(B * g.n);
  d.done = DevBuf<uint8_t>(B);
  d.unsat = DevBuf<uint8_t>(B);
  d.iters = DevBuf<int>(B);
  d.done_host.resize(B);

  d.block_path = std::max(g.m, g.n) <= kBlockPathLimit;
  // Test hook: QLDPC_GPU_PATH=launch|block forces one path.
  if (const char *force = std::getenv("QLDPC_GPU_PATH"))
    d.block_path = std::string(force) == "block" || (d.block_path && std::string(force) != "launch");
  d.block_threads = std::min(kMaxBlockThreads, std::max(32, (std::max(g.m, g.n) + 31) / 32 * 32));
  d.out = DevBuf<uint8_t>(B * (5 + size_t(g.n)));
  d.out_host.resize(B * (5 + size_t(g.n)));
}

CudaBp::~CudaBp() = default;

size_t CudaBp::max_batch() const { return impl_->max_batch; }

void CudaBp::decode(const uint8_t *syndromes, size_t B, uint8_t *hard, uint8_t *converged,
                    int32_t *iterations, double *posterior) {
  Impl &d = *impl_;
  if (B == 0)
    return;
  if (B > d.max_batch)
    throw std::invalid_argument("batch exceeds the configured GPU batch size");
  const size_t edges = B * d.nnz, checks = B * d.m, vars = B * d.n;

  d.synd.upload(syndromes, checks);
  if (d.block_path) {
    int *dev_iters = reinterpret_cast<int *>(d.out.p);
    k_bp_block<<<unsigned(B), d.block_threads>>>(
        d.m, d.n, d.nnz, d.row_ptr.p, d.col.p, d.col_ptr.p, d.col_edge.p, d.prior.p, d.synd.p,
        d.v2c.p, d.c2v.p, d.post.p, dev_iters, d.out.p + 4 * B, d.out.p + 5 * B, d.p.method,
        d.p.scale_factor, d.p.clip_value, d.p.max_iterations, d.p.iter_per_check);
    check(cudaGetLastError(), "kernel launch");
    d.out.download(d.out_host.data(), 5 * B + vars);
    std::memcpy(iterations, d.out_host.data(), 4 * B);
    std::memcpy(converged, d.out_host.data() + 4 * B, B);
    std::memcpy(hard, d.out_host.data() + 5 * B, vars);
    if (posterior && std::find(converged, converged + B, uint8_t(0)) != converged + B)
      d.post.download(posterior, vars);
    return;
  }
  d.done.zero(B);
  k_fill_int<<<blocks(B), kBlock>>>(B, d.iters.p, d.p.max_iterations);
  if (edges)
    k_init<<<blocks(edges), kBlock>>>(edges, d.nnz, d.col.p, d.prior.p, d.v2c.p);

  for (int it = 0; it < d.p.max_iterations; ++it) {
    const double alpha = core::min_sum_alpha(d.p.scale_factor, it);
    k_check<<<blocks(checks), kBlock>>>(checks, d.m, d.nnz, d.row_ptr.p, d.synd.p, d.v2c.p,
                                         d.c2v.p, d.done.p, d.p.method, alpha, d.p.clip_value);
    k_var<<<blocks(vars), kBlock>>>(vars, d.n, d.nnz, d.col_ptr.p, d.col_edge.p, d.prior.p,
                                     d.c2v.p, d.v2c.p, d.post.p, d.done.p, d.p.clip_value);
    if ((it + 1) % d.p.iter_per_check != 0 && it != d.p.max_iterations - 1)
      continue;
    d.unsat.zero(B);
    k_parity<<<blocks(checks), kBlock>>>(checks, d.m, d.n, d.row_ptr.p, d.col.p, d.post.p,
                                          d.synd.p, d.done.p, d.unsat.p);
    k_mark<<<blocks(B), kBlock>>>(B, d.unsat.p, d.done.p, d.iters.p, it + 1);
    d.done.download(d.done_host.data(), B);
    bool all = true;
    for (size_t b = 0; b < B && all; ++b)
      all = d.done_host[b] != 0;
    if (all)
      break;
  }

  k_hard<<<blocks(vars), kBlock>>>(vars, d.post.p, d.hard.p);
  check(cudaGetLastError(), "kernel launch");
  d.hard.download(hard, vars);
  d.done.download(converged, B);
  d.iters.download(iterations, B);
  if (posterior)
    d.post.download(posterior, vars);
}

bool cuda_device_present() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

} // namespace qldpc
