#include "bp_cuda.h"
#include "bp_core.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace qldpc {

namespace cg = cooperative_groups;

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

// Variables per partial sum when scoring a relay solution (see relay.cpp).
const int kQualityChunk = 256;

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

// Min-sum check update for one check by a group of G lanes (G a power of
// two, at most 32, all lanes of the warp present). The minimum, second
// minimum and sign parity do not depend on the order they are combined in,
// so the messages are bit-identical to core::check_update.
const int kLoadBatch = 8;

__device__ void min_sum_group(int e0, int e1, const double *v2c, double *c2v, bool syndrome,
                              double alpha,
                              double clip_value, int lane, int G, bool active,
                              const int *col = nullptr, double *acc = nullptr) {
  const unsigned full = 0xffffffffu;
  const double inf = HUGE_VAL;
  double min1 = inf, min2 = inf;
  int arg = -1, parity = 0;
  // Each lane walks its edges in ascending order; loads are issued in
  // batches of kLoadBatch so they overlap (wide checks are latency-bound
  // otherwise). The order of the comparisons is unchanged.
  if (active) {
    int e = e0 + lane;
    for (; e + (kLoadBatch - 1) * G < e1; e += kLoadBatch * G) {
      double xs[kLoadBatch];
#pragma unroll
      for (int j = 0; j < kLoadBatch; ++j)
        xs[j] = v2c[e + j * G];
#pragma unroll
      for (int j = 0; j < kLoadBatch; ++j) {
        const double x = xs[j];
        const double a = fabs(x);
        parity ^= x < 0.0 ? 1 : 0;
        if (a < min1) {
          min2 = min1;
          min1 = a;
          arg = e + j * G;
        } else if (a < min2) {
          min2 = a;
        }
      }
    }
    for (; e < e1; e += G) {
      const double x = v2c[e];
      const double a = fabs(x);
      parity ^= x < 0.0 ? 1 : 0;
      if (a < min1) {
        min2 = min1;
        min1 = a;
        arg = e;
      } else if (a < min2) {
        min2 = a;
      }
    }
  }
  for (int off = G / 2; off > 0; off >>= 1) {
    const double o1 = __shfl_xor_sync(full, min1, off, G);
    const double o2 = __shfl_xor_sync(full, min2, off, G);
    const int oa = __shfl_xor_sync(full, arg, off, G);
    parity ^= __shfl_xor_sync(full, parity, off, G);
    if (o1 < min1 || (o1 == min1 && oa >= 0 && (arg < 0 || oa < arg))) {
      min2 = fmin(min1, o2);
      min1 = o1;
      arg = oa;
    } else {
      min2 = fmin(min2, o1);
    }
  }
  if (!active)
    return;
  parity ^= syndrome ? 1 : 0;
  int e = e0 + lane;
  for (; e + (kLoadBatch - 1) * G < e1; e += kLoadBatch * G) {
    bool neg[kLoadBatch];
#pragma unroll
    for (int j = 0; j < kLoadBatch; ++j)
      neg[j] = v2c[e + j * G] < 0.0;
#pragma unroll
    for (int j = 0; j < kLoadBatch; ++j) {
      const int ej = e + j * G;
      const double mag = alpha * (ej == arg ? min2 : min1);
      const int negative = parity ^ (neg[j] ? 1 : 0);
      const double out = core::clip(negative ? -mag : mag, clip_value);
      c2v[ej] = out;
      if (acc) // fast mode: add straight into the variable's total
        atomicAdd(&acc[col[ej]], out);
    }
  }
  for (; e < e1; e += G) {
    const double mag = alpha * (e == arg ? min2 : min1);
    const int negative = parity ^ (v2c[e] < 0.0 ? 1 : 0);
    const double out = core::clip(negative ? -mag : mag, clip_value);
    c2v[e] = out;
    if (acc) // fast mode: add straight into the variable's total
      atomicAdd(&acc[col[e]], out);
  }
}

// True when every check handled by this group is satisfied (group-reduced).
__device__ bool check_satisfied_group(int e0, int e1, const int *col, const double *post,
                                      bool syndrome, int lane, int G, bool active) {
  int parity = 0;
  if (active) {
    int e = e0 + lane;
    for (; e + 3 * G < e1; e += 4 * G) { // four independent index/value loads
      const int c0 = col[e], c1 = col[e + G], c2 = col[e + 2 * G], c3 = col[e + 3 * G];
      parity ^= (post[c0] <= 0.0) ^ (post[c1] <= 0.0) ^ (post[c2] <= 0.0) ^ (post[c3] <= 0.0);
    }
    for (; e < e1; e += G)
      parity ^= post[col[e]] <= 0.0 ? 1 : 0;
  }
  for (int off = G / 2; off > 0; off >>= 1)
    parity ^= __shfl_xor_sync(0xffffffffu, parity, off, G);
  return !active || parity == (syndrome ? 1 : 0);
}

// Serial prefix and suffix products of one check, in core::check_update's
// multiplication order. Values are loaded eight at a time into registers
// before the dependent multiplies, so the loads overlap instead of each
// step waiting for memory.
const int kChunk = 8;

__device__ inline void prefix_chain(int e0, int e1, const double *th, double *out) {
  double prefix = 1.0;
  int e = e0;
  for (; e + kChunk <= e1; e += kChunk) {
    double x[kChunk];
#pragma unroll
    for (int k = 0; k < kChunk; ++k)
      x[k] = th[e + k];
#pragma unroll
    for (int k = 0; k < kChunk; ++k) {
      out[e + k] = prefix;
      prefix *= x[k];
    }
  }
  for (; e < e1; ++e) {
    const double x = th[e];
    out[e] = prefix;
    prefix *= x;
  }
}

__device__ inline void suffix_chain(int e0, int e1, const double *th, double *out) {
  double suffix = 1.0;
  int e = e1;
  for (; e - kChunk >= e0; e -= kChunk) {
    double x[kChunk];
#pragma unroll
    for (int k = 0; k < kChunk; ++k)
      x[k] = th[e - 1 - k];
#pragma unroll
    for (int k = 0; k < kChunk; ++k) {
      out[e - 1 - k] = suffix;
      suffix *= x[k];
    }
  }
  for (--e; e >= e0; --e) {
    const double x = th[e];
    out[e] = suffix;
    suffix *= x;
  }
}

// core::var_update with the incoming messages gathered into registers
// first (all index loads, then all message loads), for variables of degree
// up to kMaxRegDeg; larger degrees use core::var_update. Same arithmetic in
// the same order.
const int kMaxRegDeg = 8;

__device__ inline double var_update_dev(const int *edges, int deg, double prior,
                                        const double *c2v, double *v2c, double clip_value) {
  if (deg > kMaxRegDeg)
    return core::var_update(edges, deg, prior, c2v, v2c, clip_value);
  int idx[kMaxRegDeg];
  double in[kMaxRegDeg];
#pragma unroll
  for (int k = 0; k < kMaxRegDeg; ++k)
    if (k < deg)
      idx[k] = edges[k];
#pragma unroll
  for (int k = 0; k < kMaxRegDeg; ++k)
    if (k < deg)
      in[k] = c2v[idx[k]];
  double sum = 0.0;
#pragma unroll
  for (int k = 0; k < kMaxRegDeg; ++k)
    if (k < deg)
      sum += in[k];
  sum += prior;
#pragma unroll
  for (int k = 0; k < kMaxRegDeg; ++k) {
    if (k >= deg)
      break;
    double v = sum - in[k];
    if (v != v) {
      v = prior;
      for (int j = 0; j < deg; ++j)
        if (j != k)
          v += c2v[idx[j]];
      if (v != v)
        v = 0.0;
    }
    v = core::clip(v, clip_value);
    if (fabs(v) < core::kMessageFloor)
      v = core::kMessageFloor;
    v2c[idx[k]] = v;
  }
  if (sum != sum)
    sum = 0.0;
  return core::clip(sum, clip_value);
}

// Whole BP loop for one syndrome per block, so a decode costs one launch
// and no host round trips. Checks are handled by groups of G lanes (G = 1
// is one thread per check); variables by one thread each.
//
// layout bit 0: v2c, c2v and the posterior live in dynamic shared memory;
//        bit 1: so does the sum-product scratch (suffix products).
// `iters`, `done` and `hard` live in one output buffer.
__global__ void __launch_bounds__(1024) k_bp_block(int m, int n, int nnz, const int *row_ptr, const int *col,
                           const int *erow, const int *col_ptr,
                           const int *col_edge, const double *prior, const uint8_t *synd_all,
                           double *v2c_all, double *c2v_all, double *post_all,
                           double *scratch_all, int *iters, uint8_t *done, uint8_t *hard_all,
                           int method, double scale_factor, double clip_value,
                           int max_iterations, int iter_per_check, int G, int layout) {
  extern __shared__ double smem[];
  __shared__ int unsat;
  const size_t b = blockIdx.x;
  const int T = blockDim.x, t = threadIdx.x;
  const int lane = t % G, group = t / G, groups = T / G;
  const uint8_t *synd = synd_all + b * m;
  double *v2c = v2c_all + b * nnz, *c2v = c2v_all + b * nnz, *post = post_all + b * n;
  double *scratch = scratch_all + b * size_t(nnz);
  double *const post_out = post;
  if (layout & 1) {
    v2c = smem;
    c2v = smem + nnz;
    post = smem + 2 * size_t(nnz);
    if (layout & 2)
      scratch = smem + 2 * size_t(nnz) + n;
  }
  double *th = c2v; // the tanh terms, overwritten by the outputs

  for (int e = t; e < nnz; e += T)
    v2c[e] = prior[col[e]];
  __syncthreads();

  int used = max_iterations;
  bool converged = false;
  for (int it = 0; it < max_iterations; ++it) {
    const double alpha = core::min_sum_alpha(scale_factor, it);
    if (G == 1) {
      for (int r = t; r < m; r += T)
        core::check_update(row_ptr[r], row_ptr[r + 1], v2c, c2v, synd[r] != 0, method, alpha,
                           clip_value);
    } else if (method != 1) {
      // Sum-product on wide checks, bit-identical to core::check_update, in
      // three block-wide phases: tanh per edge; one thread per (check,
      // direction) for the multiply chains, which keep the serial order,
      // all checks at once; the log terms per edge. The prefix is parked in
      // v2c, which the check no longer needs.
      for (int e = t; e < nnz; e += T)
        th[e] = tanh(0.5 * v2c[e]);
      __syncthreads();
      for (int j = t; j < 2 * m; j += T) {
        const int r = j >> 1;
        if (j & 1)
          suffix_chain(row_ptr[r], row_ptr[r + 1], th, scratch);
        else
          prefix_chain(row_ptr[r], row_ptr[r + 1], th, v2c);
      }
      __syncthreads();
      const double inf = HUGE_VAL;
      for (int e = t; e < nnz; e += T) {
        const double x = v2c[e] * scratch[e];
        double out;
        if (x >= 1.0)
          out = inf;
        else if (x <= -1.0)
          out = -inf;
        else
          out = log1p(x) - log1p(-x);
        c2v[e] = core::clip(synd[erow[e]] ? -out : out, clip_value);
      }
    } else {
      // Uniform trip count so every lane reaches the warp shuffles.
      for (int base = 0; base < m; base += groups) {
        const int r = base + group;
        const bool active = r < m;
        const int e0 = active ? row_ptr[r] : 0, e1 = active ? row_ptr[r + 1] : 0;
        min_sum_group(e0, e1, v2c, c2v, active && synd[r] != 0, alpha, clip_value, lane, G,
                      active);
      }
    }
    __syncthreads();
    for (int v = t; v < n; v += T)
      post[v] = var_update_dev(col_edge + col_ptr[v], col_ptr[v + 1] - col_ptr[v], prior[v], c2v,
                               v2c, clip_value);
    if (t == 0)
      unsat = 0;
    __syncthreads();
    if ((it + 1) % iter_per_check != 0 && it != max_iterations - 1)
      continue;
    bool bad = false;
    if (G == 1) {
      for (int r = t; r < m; r += T)
        if (!core::check_satisfied(row_ptr[r], row_ptr[r + 1], col, post, synd[r] != 0))
          bad = true;
    } else {
      for (int base = 0; base < m; base += groups) {
        const int r = base + group;
        const bool active = r < m;
        const int e0 = active ? row_ptr[r] : 0, e1 = active ? row_ptr[r + 1] : 0;
        if (!check_satisfied_group(e0, e1, col, post, active && synd[r] != 0, lane, G, active))
          bad = true;
      }
    }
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
  for (int v = t; v < n; v += T) {
    hard[v] = post[v] <= 0.0 ? 1 : 0;
    if (post != post_out)
      post_out[v] = post[v];
  }
  if (t == 0) {
    done[b] = converged ? 1 : 0;
    iters[b] = used;
  }
}

// The same BP loop for one syndrome spread over the whole grid (cooperative
// launch): used when the messages do not fit in one SM's shared memory, so
// that one SM's bandwidth to L2 is not the limit. Phases are separated by
// grid-wide barriers; the arithmetic is k_bp_block's. `flags` holds two
// "unsatisfied" slots used on alternate iterations.
//
// For sum-product, block i owns checks [block_rows[i], block_rows[i+1]),
// whose edges are contiguous: it stages their tanh terms and prefix/suffix
// products in its shared memory and writes only the outgoing messages.
__global__ void __launch_bounds__(1024)
    k_bp_coop(int m, int n, int nnz, const int *row_ptr, const int *col, const int *erow,
              const int *col_ptr, const int *col_edge, const double *prior, const uint8_t *synd,
              double *v2c, double *c2v, double *post, const int *block_rows, int block_cap,
              int *iters, uint8_t *done, uint8_t *hard, int *flags, int method,
              double scale_factor, double clip_value, int max_iterations, int iter_per_check,
              int G) {
  extern __shared__ double smem[];
  cg::grid_group grid = cg::this_grid();
  const int gt = int(blockIdx.x * blockDim.x + threadIdx.x);
  const int GT = int(gridDim.x * blockDim.x);
  const int lane = gt % G, group = gt / G, groups = GT / G;
  volatile int *vflags = flags;

  for (int e = gt; e < nnz; e += GT)
    v2c[e] = prior[col[e]];
  if (gt == 0)
    flags[0] = flags[1] = 0;
  grid.sync();

  int used = max_iterations;
  bool converged = false;
  for (int it = 0; it < max_iterations; ++it) {
    const double alpha = core::min_sum_alpha(scale_factor, it);
    if (method != 1) {
      const int rs = block_rows[blockIdx.x], re = block_rows[blockIdx.x + 1];
      const int es = row_ptr[rs], ee = row_ptr[re];
      double *s_th = smem, *s_pre = smem + block_cap, *s_suf = smem + 2 * size_t(block_cap);
      for (int e = es + int(threadIdx.x); e < ee; e += int(blockDim.x))
        s_th[e - es] = tanh(0.5 * v2c[e]);
      __syncthreads();
      for (int j = int(threadIdx.x); j < 2 * (re - rs); j += int(blockDim.x)) {
        const int r = rs + (j >> 1);
        if (j & 1)
          suffix_chain(row_ptr[r] - es, row_ptr[r + 1] - es, s_th, s_suf);
        else
          prefix_chain(row_ptr[r] - es, row_ptr[r + 1] - es, s_th, s_pre);
      }
      __syncthreads();
      const double inf = HUGE_VAL;
      for (int e = es + int(threadIdx.x); e < ee; e += int(blockDim.x)) {
        const double x = s_pre[e - es] * s_suf[e - es];
        double out;
        if (x >= 1.0)
          out = inf;
        else if (x <= -1.0)
          out = -inf;
        else
          out = log1p(x) - log1p(-x);
        c2v[e] = core::clip(synd[erow[e]] ? -out : out, clip_value);
      }
    } else {
      for (int base = 0; base < m; base += groups) {
        const int r = base + group;
        const bool active = r < m;
        const int e0 = active ? row_ptr[r] : 0, e1 = active ? row_ptr[r + 1] : 0;
        min_sum_group(e0, e1, v2c, c2v, active && synd[r] != 0, alpha, clip_value, lane, G,
                      active);
      }
    }
    grid.sync();
    // Every thread has read the previous iteration's slot by now.
    if (gt == 0)
      vflags[(it + 1) & 1] = 0;
    for (int v = gt; v < n; v += GT)
      post[v] = var_update_dev(col_edge + col_ptr[v], col_ptr[v + 1] - col_ptr[v], prior[v], c2v,
                               v2c, clip_value);
    grid.sync();
    if ((it + 1) % iter_per_check != 0 && it != max_iterations - 1)
      continue;
    bool bad = false;
    for (int base = 0; base < m; base += groups) {
      const int r = base + group;
      const bool active = r < m;
      const int e0 = active ? row_ptr[r] : 0, e1 = active ? row_ptr[r + 1] : 0;
      if (!check_satisfied_group(e0, e1, col, post, active && synd[r] != 0, lane, G, active))
        bad = true;
    }
    if (bad)
      vflags[it & 1] = 1;
    grid.sync();
    if (!vflags[it & 1]) {
      converged = true;
      used = it + 1;
      break;
    }
  }

  for (int v = gt; v < n; v += GT)
    hard[v] = post[v] <= 0.0 ? 1 : 0;
  if (gt == 0) {
    *done = converged ? 1 : 0;
    *iters = used;
  }
}


// ---------------------------------------------------------------------------
// Memory BP / Relay-BP. Arithmetic follows relay_decode_cpu exactly
// (explicit roundings, per-variable sums in edge order, the quality summed
// in fixed chunks), so CPU and GPU give the same results. One template runs
// either as one block per syndrome (batches) or as a cooperative grid on
// one syndrome (latency).

struct RelayK {
  int max_iterations, iter_per_check, pre_iter, num_sets, stop, stop_nconv;
  double scale_factor, clip_value, gamma0;
};

struct RelayState {
  int unsat, total, count, stop_now;
  double quality, best_quality;
};

struct BlockSync {
  __device__ void operator()() const { __syncthreads(); }
  __device__ int index() const { return int(threadIdx.x); }
  __device__ int stride() const { return int(blockDim.x); }
};

struct GridSync {
  __device__ void operator()() const { cg::this_grid().sync(); }
  __device__ int index() const { return int(blockIdx.x * blockDim.x + threadIdx.x); }
  __device__ int stride() const { return int(gridDim.x * blockDim.x); }
};

__device__ inline double relay_clip(double x, double c) {
  if (c > 0.0)
    x = x > c ? c : (x < -c ? -c : x);
  return x;
}

// Quality of the current marginals: summed prior weight of the 1-bits, in
// chunks of kQualityChunk variables, then over the chunks (same order as
// the CPU).
template <class Sync>
__device__ void relay_quality(const Sync &sync, int n, const double *prior, const double *M,
                              double *part, volatile RelayState *st) {
  const int chunks = (n + kQualityChunk - 1) / kQualityChunk;
  for (int c = sync.index(); c < chunks; c += sync.stride()) {
    double q = 0.0;
    const int end = min(n, (c + 1) * kQualityChunk);
    for (int v = c * kQualityChunk; v < end; ++v)
      if (!(M[v] > 0.0))
        q = __dadd_rn(q, prior[v]);
    part[c] = q;
  }
  sync();
  if (sync.index() == 0) {
    double q = 0.0;
    for (int c = 0; c < chunks; ++c)
      q = __dadd_rn(q, part[c]);
    st->quality = q;
  }
  sync();
}

// One phase (pre-iterations or a leg). Returns true when it converged; the
// quality is then in st->quality. Every thread returns the same.
template <class Sync>
__device__ bool relay_phase(const Sync &sync, int m, int n, int nnz, const int *row_ptr,
                            const int *col,
                            const int *col_ptr, const int *col_edge, const double *prior,
                            const uint8_t *synd, double *v2c, double *c2v, double *sum,
                            double *tot, double *acc, double *M, double *part,
                            const RelayK &k, bool pre,
                            const double *grow, int iters, int G, volatile RelayState *st) {
  const int t = sync.index(), T = sync.stride();
  const int lane = t % G, group = t / G, groups = T / G;
  double alpha = 0.0;
  for (int it = 0; it < iters; ++it) {
    alpha = k.scale_factor != 0.0
                ? k.scale_factor
                : (it == 0 ? 0.5 : __dsub_rn(1.0, __dmul_rn(__dsub_rn(1.0, alpha), 0.5)));
    if (G == 1) {
      for (int r = t; r < m; r += T) {
        core::check_update(row_ptr[r], row_ptr[r + 1], v2c, c2v, synd[r] != 0, 1, alpha,
                           k.clip_value);
        if (acc)
          for (int e = row_ptr[r]; e < row_ptr[r + 1]; ++e)
            atomicAdd(&acc[col[e]], c2v[e]);
      }
    } else {
      for (int base = 0; base < m; base += groups) {
        const int r = base + group;
        const bool active = r < m;
        const int e0 = active ? row_ptr[r] : 0, e1 = active ? row_ptr[r + 1] : 0;
        min_sum_group(e0, e1, v2c, c2v, active && synd[r] != 0, alpha, k.clip_value, lane, G,
                      active, col, acc);
      }
    }
    sync();
    // Per variable: incoming total, the memory-weighted total used for the
    // outgoing messages (old marginal), and the new marginal. These depend
    // on the variable only, so they are computed once rather than per edge;
    for (int v = t; v < n; v += T) {
      double s = 0.0;
      if (acc) { // fast mode: totals were added by the checks (order varies)
        s = acc[v];
        acc[v] = 0.0;
      } else { // deterministic: summed here in edge order, loads batched
        const int q1 = col_ptr[v + 1];
        int q = col_ptr[v];
        for (; q + kLoadBatch <= q1; q += kLoadBatch) {
          int idx[kLoadBatch];
          double val[kLoadBatch];
#pragma unroll
          for (int j = 0; j < kLoadBatch; ++j)
            idx[j] = col_edge[q + j];
#pragma unroll
          for (int j = 0; j < kLoadBatch; ++j)
            val[j] = c2v[idx[j]];
#pragma unroll
          for (int j = 0; j < kLoadBatch; ++j)
            s = __dadd_rn(s, val[j]);
        }
        for (; q < q1; ++q)
          s = __dadd_rn(s, c2v[col_edge[q]]);
      }
      const double g = pre ? k.gamma0 : grow[v];
      const double mv = M[v], pv = prior[v];
      double mp;
      if (pre)
        mp = __fma_rn(__dsub_rn(1.0, k.gamma0), pv, __dmul_rn(mv, k.gamma0));
      else
        mp = __fma_rn(mv, g, __dmul_rn(pv, __dsub_rn(1.0, g)));
      sum[v] = s;
      tot[v] = __dadd_rn(mp, s);
      M[v] = __dadd_rn(s, __fma_rn(mv, g, __dmul_rn(pv, __dsub_rn(1.0, g))));
    }
    if (t == 0) {
      st->unsat = 0; // everyone read the previous value before the last barrier
      st->total = st->total + 1;
    }
    sync();
    const bool check = it == iters - 1 || (it + 1) % k.iter_per_check == 0;
    for (int e = t; e < nnz; e += T) {
      const int v = col[e];
      const double sv = sum[v], c = c2v[e];
      double out = (isinf(sv) && isinf(c)) ? sv : __dsub_rn(tot[v], c);
      out = relay_clip(out, k.clip_value);
      if (fabs(out) < core::kMessageFloor)
        out = core::kMessageFloor;
      v2c[e] = out;
    }
    if (check) {
      for (int base = 0; base < m; base += groups) {
        const int r = base + group;
        const bool active = r < m;
        const int e0 = active ? row_ptr[r] : 0, e1 = active ? row_ptr[r + 1] : 0;
        if (!check_satisfied_group(e0, e1, col, tot, active && synd[r] != 0, lane, G, active) &&
            lane == 0)
          st->unsat = 1;
      }
    }
    sync();
    if (check && !st->unsat) {
      relay_quality(sync, n, prior, M, part, st);
      return true;
    }
  }
  return false;
}

template <class Sync>
__device__ void relay_run(const Sync &sync, int m, int n, int nnz, const int *row_ptr,
                          const int *col, const int *col_ptr, const int *col_edge,
                          const double *prior, const uint8_t *synd, double *v2c, double *c2v,
                          double *sum, double *tot, double *acc, double *M, double *best,
                          double *part,
                          const double *gammas, int *iters, uint8_t *done, uint8_t *hard,
                          double *post, const RelayK &k, int G, volatile RelayState *st) {
  const int t = sync.index(), T = sync.stride();
  for (int e = t; e < nnz; e += T)
    v2c[e] = prior[col[e]];
  for (int v = t; v < n; v += T) {
    M[v] = prior[v];
    if (acc)
      acc[v] = 0.0;
  }
  if (t == 0) {
    st->total = 0;
    st->count = 0;
    st->stop_now = 0;
    st->best_quality = 1e20;
  }
  sync();
  if (k.pre_iter > 0 && relay_phase(sync, m, n, nnz, row_ptr, col, col_ptr, col_edge, prior, synd,
                                    v2c, c2v, sum, tot, acc, M, part, k, true, nullptr, k.pre_iter, G, st)) {
    for (int v = t; v < n; v += T)
      best[v] = M[v];
    if (t == 0) {
      st->best_quality = st->quality;
      st->count = 1;
      st->stop_now = k.stop == 1 || (k.stop == 2 && 1 >= k.stop_nconv);
    }
    sync();
  }
  for (int leg = 0; leg < k.num_sets && !st->stop_now; ++leg) {
    for (int e = t; e < nnz; e += T)
      v2c[e] = prior[col[e]];
    sync();
    if (relay_phase(sync, m, n, nnz, row_ptr, col, col_ptr, col_edge, prior, synd, v2c, c2v, sum, tot,
                    acc, M, part, k, false, gammas + size_t(leg) * n, k.max_iterations, G, st)) {
      const bool better = st->quality < st->best_quality;
      if (better)
        for (int v = t; v < n; v += T)
          best[v] = M[v];
      sync();
      if (t == 0) {
        const int count = st->count + 1;
        st->count = count;
        if (better)
          st->best_quality = st->quality;
        st->stop_now = k.stop == 1 || (k.stop == 2 && count >= k.stop_nconv);
      }
    }
    sync();
  }
  const bool converged = st->count > 0;
  const double *out = converged ? best : M;
  for (int v = t; v < n; v += T) {
    hard[v] = out[v] > 0.0 ? 0 : 1;
    post[v] = out[v];
  }
  if (t == 0) {
    *done = converged ? 1 : 0;
    *iters = st->total;
  }
}

// Instantiated separately for shared and global working arrays, so that in
// the global version every pointer is known to be global and loads take the
// global path (generic loads were a measured bottleneck).
template <bool kShared>
__global__ void __launch_bounds__(1024)
    k_relay_block(int m, int n, int nnz, const int *row_ptr, const int *col, const int *col_ptr,
                  const int *col_edge, const double *prior, const uint8_t *synd_all,
                  double *v2c_all, double *c2v_all, double *sum_all, double *tot_all,
                  double *acc_all, double *M_all, double *best_all, double *part_all,
                  const double *gammas, int *iters, uint8_t *done, uint8_t *hard_all,
                  double *post_all, RelayK k, int G, int fast) {
  extern __shared__ double smem[];
  __shared__ RelayState st;
  const size_t b = blockIdx.x;
  const int chunks = (n + kQualityChunk - 1) / kQualityChunk;
  double *v2c = v2c_all + b * nnz, *c2v = c2v_all + b * nnz, *sum = sum_all + b * n;
  double *tot = tot_all + b * n, *acc = fast ? acc_all + b * n : nullptr;
  double *M = M_all + b * n, *best = best_all + b * n, *part = part_all + b * chunks;
  if (kShared) { // every working array in shared memory
    v2c = smem;
    c2v = v2c + nnz;
    sum = c2v + nnz;
    tot = sum + n;
    if (fast)
      acc = tot + n;
    M = tot + 2 * n;
    best = M + n;
    part = best + n;
  }
  relay_run(BlockSync{}, m, n, nnz, row_ptr, col, col_ptr, col_edge, prior, synd_all + b * m,
            v2c, c2v, sum, tot, acc, M, best, part, gammas, iters + b, done + b, hard_all + b * n,
            post_all + b * n, k, G, &st);
}

__global__ void __launch_bounds__(1024)
    k_relay_coop(int m, int n, int nnz, const int *row_ptr, const int *col, const int *col_ptr,
                 const int *col_edge, const double *prior, const uint8_t *synd, double *v2c,
                 double *c2v, double *sum, double *tot, double *acc, double *M, double *best,
                 double *part, const double *gammas, int *iters, uint8_t *done, uint8_t *hard,
                 double *post, RelayK k, int G, RelayState *st) {
  relay_run(GridSync{}, m, n, nnz, row_ptr, col, col_ptr, col_edge, prior, synd, v2c, c2v, sum,
            tot, acc, M, best, part, gammas, iters, done, hard, post, k, G, st);
}

const int kBlock = 256;
// Batches up to this size take the pinned, single-wait path.
const size_t kPinnedBatch = 64;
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
  int group = 1;            // lanes per check
  int shared_layout = 0;    // `layout` of k_bp_block
  size_t shared_bytes = 0;
  DevBuf<double> scratch;   // sum-product suffix products when not in shared memory
  DevBuf<int> erow;         // check of each edge
  // Cooperative single-syndrome path (graphs too big for shared memory).
  int coop_blocks = 0;      // 0: not used
  int coop_group = 1;
  int coop_cap = 0;         // most edges owned by one block (sum-product)
  size_t coop_shared = 0;
  DevBuf<int> flags, block_rows;
  DevBuf<uint8_t> out;      // [iters: 4B][done: B][hard: B*n]
  std::vector<uint8_t> out_host; // reused by large batches
  cudaStream_t stream = nullptr;
  uint8_t *synd_pinned = nullptr, *out_pinned = nullptr;
  double *post_pinned = nullptr;

  ~Impl() {
    if (synd_pinned)
      cudaFreeHost(synd_pinned);
    if (out_pinned)
      cudaFreeHost(out_pinned);
    if (post_pinned)
      cudaFreeHost(post_pinned);
    if (stream)
      cudaStreamDestroy(stream);
  }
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
  if (!d.block_path)
    return;

  // Lanes per check: about a quarter of the mean check degree, as a power of
  // two, so wide checks (detector error models) are not walked by one thread.
  // Capped so that every check gets its own group within one block.
  const double mean_deg = g.m ? double(g.nnz) / g.m : 0.0;
  d.group = 1;
  while (d.group < 32 && d.group * 4 < mean_deg && 2 * d.group * g.m <= kMaxBlockThreads)
    d.group *= 2;

  int dev = 0, optin = 0;
  check(cudaGetDevice(&dev), "cudaGetDevice");
  check(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev),
        "cudaDeviceGetAttribute");
  const size_t msgs = (2 * size_t(g.nnz) + g.n) * sizeof(double);
  const size_t with_scratch = msgs + size_t(g.nnz) * sizeof(double);
  const bool sum_product = p.method != 1;
  const bool no_shared = std::getenv("QLDPC_GPU_NO_SHARED") != nullptr;
  if (!no_shared && sum_product && with_scratch <= size_t(optin)) {
    d.shared_layout = 3;
    d.shared_bytes = with_scratch;
  } else if (!no_shared && msgs <= size_t(optin)) {
    d.shared_layout = 1;
    d.shared_bytes = msgs;
  }
  // Min-sum with messages in global memory: up to 16 lanes per wide check
  // even if checks then take several rounds, so a warp's loads coalesce
  // (lanes spread over many checks fetch far more memory sectors).
  // Measured 40% faster batches on a [[72,12,6]] detector error model.
  if (!sum_product && !(d.shared_layout & 1))
    while (d.group < 16 && d.group * 4 < mean_deg)
      d.group *= 2;
  if (const char *force = std::getenv("QLDPC_GPU_GROUP"))
    if (*force)
      d.group = std::max(1, std::min(32, std::atoi(force)));
  d.block_threads = std::max(d.block_threads, std::min(kMaxBlockThreads, d.group * g.m));
  d.block_threads = (d.block_threads + 31) / 32 * 32;
  if (sum_product && !(d.shared_layout & 2))
    d.scratch = DevBuf<double>(B * g.nnz);
  std::vector<int> erow(size_t(std::max(g.nnz, 1)));
  for (int r = 0; r < g.m; ++r)
    for (int e = g.row_ptr[r]; e < g.row_ptr[r + 1]; ++e)
      erow[size_t(e)] = r;
  d.erow = DevBuf<int>(erow.size());
  d.erow.upload(erow.data(), erow.size());
  if (d.shared_bytes > 48 * 1024)
    check(cudaFuncSetAttribute(k_bp_block, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               int(d.shared_bytes)),
          "cudaFuncSetAttribute");

  // Pinned staging for the latency path (small batches only).
  const size_t P = std::min(B, kPinnedBatch);
  // A single syndrome is spread over several SMs with a cooperative launch
  // when that is faster than one block: always for sum-product on wide
  // checks (its serial products then run in many blocks' shared memory, about
  // 512 edges per block), and for min-sum when the messages do not fit in
  // one block's shared memory (about 2048 edges per block).
  int sms = 0, coop = 0, per_sm = 0;
  check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "attribute");
  check(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev), "attribute");
  if (d.group > 1 && coop && (sum_product || d.shared_layout == 0)) {
    int want = sum_product ? std::min(g.m, (g.nnz + 511) / 512)
                           : (std::max(g.nnz, g.n) + 2047) / 2048;
    want = std::max(2, want);
    if (const char *force = std::getenv("QLDPC_GPU_COOP_BLOCKS"))
      want = std::atoi(force);
    want = std::max(want, 0);
    // Sum-product: split the checks into `want` contiguous ranges of about
    // equal edge count; each block keeps three doubles per owned edge.
    std::vector<int> rows(size_t(want) + 1, 0);
    int cap = 0;
    for (int i = 0, r = 0; i < want; ++i) {
      const long target = long(g.nnz) * (i + 1) / want;
      while (r < g.m && g.row_ptr[size_t(r) + 1] <= target)
        ++r;
      if (i == want - 1)
        r = g.m;
      rows[size_t(i) + 1] = r;
      cap = std::max(cap, g.row_ptr[size_t(r)] - g.row_ptr[size_t(rows[size_t(i)])]);
    }
    d.coop_cap = cap;
    d.coop_shared = sum_product ? 3 * size_t(cap) * sizeof(double) : 0;
    if (d.coop_shared > size_t(optin))
      want = 0;
    if (d.coop_shared > 48 * 1024)
      check(cudaFuncSetAttribute(k_bp_coop, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 int(d.coop_shared)),
            "cudaFuncSetAttribute");
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k_bp_coop, kMaxBlockThreads,
                                                        d.coop_shared),
          "occupancy");
    d.coop_blocks = (want <= sms * per_sm) ? want : 0;
    if (d.coop_blocks < 2)
      d.coop_blocks = 0;
    if (d.coop_blocks) {
      d.block_rows = DevBuf<int>(rows.size());
      d.block_rows.upload(rows.data(), rows.size());
    }
    const int threads = d.coop_blocks * kMaxBlockThreads;
    d.coop_group = 1;
    while (d.coop_group < 32 && d.coop_group * 4 < mean_deg &&
           2 * d.coop_group * g.m <= threads)
      d.coop_group *= 2;
    d.coop_group = std::max(d.coop_group, 2); // the group code path
    d.flags = DevBuf<int>(2);
  }

  check(cudaStreamCreateWithFlags(&d.stream, cudaStreamNonBlocking), "cudaStreamCreate");
  check(cudaMallocHost(&d.synd_pinned, P * g.m + 1), "cudaMallocHost");
  check(cudaMallocHost(&d.out_pinned, P * (5 + size_t(g.n))), "cudaMallocHost");
  check(cudaMallocHost(&d.post_pinned, (P * g.n + 1) * sizeof(double)), "cudaMallocHost");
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

  if (d.block_path && B <= kPinnedBatch) {
    // Pinned staging and one stream: upload, launch and download are queued
    // back to back and the host waits once.
    std::memcpy(d.synd_pinned, syndromes, checks);
    check(cudaMemcpyAsync(d.synd.p, d.synd_pinned, checks, cudaMemcpyHostToDevice, d.stream),
          "upload");
    int *dev_iters = reinterpret_cast<int *>(d.out.p);
    if (B == 1 && d.coop_blocks) {
      int m = d.m, n = d.n, nnz = d.nnz, method = d.p.method, max_it = d.p.max_iterations;
      int ipc = d.p.iter_per_check, G = d.coop_group;
      double scale = d.p.scale_factor, clip = d.p.clip_value;
      int cap = d.coop_cap;
      uint8_t *done_p = d.out.p + 4, *hard_p = d.out.p + 5;
      void *args[] = {&m,           &n,         &nnz,        &d.row_ptr.p, &d.col.p,
                      &d.erow.p,    &d.col_ptr.p, &d.col_edge.p, &d.prior.p,  &d.synd.p,
                      &d.v2c.p,     &d.c2v.p,   &d.post.p,   &d.block_rows.p, &cap,
                      &dev_iters,   &done_p,    &hard_p,     &d.flags.p,  &method,
                      &scale,       &clip,      &max_it,     &ipc,        &G};
      check(cudaLaunchCooperativeKernel((void *)k_bp_coop, dim3(unsigned(d.coop_blocks)),
                                        dim3(unsigned(kMaxBlockThreads)), args, d.coop_shared,
                                        d.stream),
            "cooperative launch");
    } else {
      k_bp_block<<<unsigned(B), d.block_threads, d.shared_bytes, d.stream>>>(
        d.m, d.n, d.nnz, d.row_ptr.p, d.col.p, d.erow.p, d.col_ptr.p, d.col_edge.p, d.prior.p,
        d.synd.p, d.v2c.p, d.c2v.p, d.post.p, d.scratch.p, dev_iters, d.out.p + 4 * B, d.out.p + 5 * B,
        d.p.method, d.p.scale_factor, d.p.clip_value, d.p.max_iterations, d.p.iter_per_check,
        d.group, d.shared_layout);
    }
    check(cudaGetLastError(), "kernel launch");
    check(cudaMemcpyAsync(d.out_pinned, d.out.p, 5 * B + vars, cudaMemcpyDeviceToHost, d.stream),
          "download");
    // The posterior is only needed for OSD; fetching it in the same wait is
    // cheaper than a second round trip when BP fails.
    if (posterior)
      check(cudaMemcpyAsync(d.post_pinned, d.post.p, vars * sizeof(double),
                            cudaMemcpyDeviceToHost, d.stream),
            "download");
    check(cudaStreamSynchronize(d.stream), "cudaStreamSynchronize");
    std::memcpy(iterations, d.out_pinned, 4 * B);
    std::memcpy(converged, d.out_pinned + 4 * B, B);
    std::memcpy(hard, d.out_pinned + 5 * B, vars);
    if (posterior)
      std::memcpy(posterior, d.post_pinned, vars * sizeof(double));
    return;
  }
  d.synd.upload(syndromes, checks);
  if (d.block_path) {
    int *dev_iters = reinterpret_cast<int *>(d.out.p);
    k_bp_block<<<unsigned(B), d.block_threads, d.shared_bytes>>>(
        d.m, d.n, d.nnz, d.row_ptr.p, d.col.p, d.erow.p, d.col_ptr.p, d.col_edge.p, d.prior.p,
        d.synd.p, d.v2c.p, d.c2v.p, d.post.p, d.scratch.p, dev_iters, d.out.p + 4 * B, d.out.p + 5 * B,
        d.p.method, d.p.scale_factor, d.p.clip_value, d.p.max_iterations, d.p.iter_per_check,
        d.group, d.shared_layout);
    check(cudaGetLastError(), "kernel launch");
    d.out_host.resize(5 * B + vars);
    d.out.download(d.out_host.data(), d.out_host.size());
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

struct CudaRelay::Impl {
  int m, n, nnz;
  RelayK k;
  size_t max_batch;
  int threads = 32, group = 1;
  DevBuf<int> row_ptr, col, col_ptr, col_edge, iters;
  DevBuf<double> prior, gammas, v2c, c2v, sum, tot, acc, M, best, post, part;
  bool fast = true; // atomics for the per-variable totals (not reproducible)
  DevBuf<uint8_t> synd, out;
  DevBuf<RelayState> state;
  std::vector<uint8_t> out_host;
  int coop_blocks = 0, coop_group = 1; // single-syndrome cooperative launch
  size_t shared_bytes = 0;              // block kernel: working arrays in shared memory
  cudaStream_t stream = nullptr;
  uint8_t *synd_pinned = nullptr, *out_pinned = nullptr;
  double *post_pinned = nullptr;
  ~Impl() {
    if (synd_pinned)
      cudaFreeHost(synd_pinned);
    if (out_pinned)
      cudaFreeHost(out_pinned);
    if (post_pinned)
      cudaFreeHost(post_pinned);
    if (stream)
      cudaStreamDestroy(stream);
  }
};

CudaRelay::CudaRelay(const Graph &g, const std::vector<double> &prior, const RelayParams &p,
                     const std::vector<double> &gammas, size_t max_batch)
    : impl_(new Impl) {
  Impl &d = *impl_;
  d.m = g.m;
  d.n = g.n;
  d.nnz = g.nnz;
  d.max_batch = max_batch;
  d.k = RelayK{p.max_iterations, p.iter_per_check, p.pre_iter, p.num_sets, int(p.stop),
               p.stop_nconv, p.scale_factor, p.clip_value, p.gamma0};
  const size_t B = max_batch;
  d.row_ptr = DevBuf<int>(g.m + 1);
  d.col = DevBuf<int>(g.nnz);
  d.col_ptr = DevBuf<int>(g.n + 1);
  d.col_edge = DevBuf<int>(g.nnz);
  d.prior = DevBuf<double>(g.n);
  d.gammas = DevBuf<double>(std::max<size_t>(gammas.size(), 1));
  d.row_ptr.upload(g.row_ptr.data(), g.m + 1);
  d.col.upload(g.col.data(), g.nnz);
  d.col_ptr.upload(g.col_ptr.data(), g.n + 1);
  d.col_edge.upload(g.col_edge.data(), g.nnz);
  d.prior.upload(prior.data(), g.n);
  if (!gammas.empty())
    d.gammas.upload(gammas.data(), gammas.size());
  d.v2c = DevBuf<double>(B * g.nnz);
  d.c2v = DevBuf<double>(B * g.nnz);
  d.sum = DevBuf<double>(B * g.n);
  d.tot = DevBuf<double>(B * g.n);
  d.fast = !p.deterministic;
  d.acc = DevBuf<double>(d.fast ? B * g.n : 1);
  d.M = DevBuf<double>(B * g.n);
  d.best = DevBuf<double>(B * g.n);
  d.post = DevBuf<double>(B * g.n);
  d.synd = DevBuf<uint8_t>(B * g.m);
  d.out = DevBuf<uint8_t>(B * (5 + size_t(g.n)));
  d.part = DevBuf<double>(B * size_t((g.n + kQualityChunk - 1) / kQualityChunk));
  d.state = DevBuf<RelayState>(1);
  d.threads = std::min(kMaxBlockThreads, std::max(32, (std::max(g.m, g.n) + 31) / 32 * 32));
  d.threads = std::max(d.threads, std::min(kMaxBlockThreads, (d.group * g.m + 31) / 32 * 32));

  int dev = 0, sms = 0, coop = 0, per_sm = 0, optin = 0;
  check(cudaGetDevice(&dev), "cudaGetDevice");
  check(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev), "attribute");
  const size_t chunks = size_t((g.n + kQualityChunk - 1) / kQualityChunk);
  const size_t bytes = (2 * size_t(g.nnz) + 5 * size_t(g.n) + chunks) * sizeof(double);
  if (bytes <= size_t(optin) && !std::getenv("QLDPC_GPU_NO_SHARED")) {
    d.shared_bytes = bytes;
    if (bytes > 48 * 1024)
      check(cudaFuncSetAttribute(k_relay_block<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 int(bytes)),
            "cudaFuncSetAttribute");
  }

  // Lanes per check. In global memory, up to 16 for wide checks even if
  // checks then take several rounds: neighbouring lanes read neighbouring
  // messages, so loads coalesce (with fewer lanes a warp's loads scatter
  // over many checks, fetching far more memory sectors). In shared memory coalescing does not matter, and
  // giving every check its own group at once is faster.
  const double mean_deg = g.m ? double(g.nnz) / g.m : 0.0;
  d.group = 1;
  while (d.group < 16 && d.group * 4 < mean_deg &&
         (!d.shared_bytes || 2 * d.group * g.m <= kMaxBlockThreads))
    d.group *= 2;
  if (const char *force = std::getenv("QLDPC_RELAY_GROUP"))
    if (*force)
      d.group = std::max(1, std::min(32, std::atoi(force)));
  d.threads = std::max(d.threads, std::min(kMaxBlockThreads, (d.group * g.m + 31) / 32 * 32));
  d.threads = (d.threads + 31) / 32 * 32;

  // A single syndrome too big for one SM's shared memory is spread over
  // several SMs: about one block per 4096 edges, at least 4, as many as can
  // be resident (QLDPC_GPU_COOP_BLOCKS overrides).
  check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "attribute");
  check(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev), "attribute");
  check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k_relay_coop, kMaxBlockThreads, 0),
        "occupancy");
  int want = d.shared_bytes ? 0 : (std::max(g.nnz, g.n) + 4095) / 4096;
  if (want < 4)
    want = 0;
  const char *force = std::getenv("QLDPC_GPU_COOP_BLOCKS");
  if (force && *force)
    want = std::atoi(force);
  want = std::min(want, sms * per_sm);
  if (coop && per_sm > 0 && want >= 2) {
    d.coop_blocks = want;
    const int threads = want * kMaxBlockThreads;
    d.coop_group = 1;
    while (d.coop_group < 32 && d.coop_group * 4 < mean_deg && 2 * d.coop_group * g.m <= threads)
      d.coop_group *= 2;
  }

  const size_t P = std::min(B, kPinnedBatch);
  check(cudaStreamCreateWithFlags(&d.stream, cudaStreamNonBlocking), "cudaStreamCreate");
  check(cudaMallocHost(&d.synd_pinned, P * g.m + 1), "cudaMallocHost");
  check(cudaMallocHost(&d.out_pinned, P * (5 + size_t(g.n))), "cudaMallocHost");
  check(cudaMallocHost(&d.post_pinned, (P * g.n + 1) * sizeof(double)), "cudaMallocHost");
}

CudaRelay::~CudaRelay() = default;

size_t CudaRelay::max_batch() const { return impl_->max_batch; }

void CudaRelay::decode(const uint8_t *syndromes, size_t B, uint8_t *hard, uint8_t *converged,
                       int32_t *iterations, double *posterior) {
  Impl &d = *impl_;
  if (B == 0)
    return;
  if (B > d.max_batch)
    throw std::invalid_argument("batch exceeds the configured GPU batch size");
  const size_t vars = B * d.n;
  const bool pinned = B <= kPinnedBatch;
  // Small batches: pinned staging on one stream, one wait. Large ones: plain copies.
  cudaStream_t stream = pinned ? d.stream : nullptr;
  if (pinned) {
    std::memcpy(d.synd_pinned, syndromes, B * d.m);
    check(cudaMemcpyAsync(d.synd.p, d.synd_pinned, B * d.m, cudaMemcpyHostToDevice, stream),
          "upload");
  } else {
    d.synd.upload(syndromes, B * d.m);
  }
  if (B == 1 && d.coop_blocks) {
    int m = d.m, n = d.n, nnz = d.nnz, G = d.coop_group;
    int *it = reinterpret_cast<int *>(d.out.p);
    uint8_t *done = d.out.p + 4, *hard_p = d.out.p + 5;
    RelayK k = d.k;
    double *acc_p = d.fast ? d.acc.p : nullptr;
    void *args[] = {&m,       &n,          &nnz,        &d.row_ptr.p, &d.col.p,  &d.col_ptr.p,
                    &d.col_edge.p, &d.prior.p, &d.synd.p, &d.v2c.p,     &d.c2v.p,  &d.sum.p,
                    &d.tot.p, &acc_p, &d.M.p,   &d.best.p,   &d.part.p,   &d.gammas.p,  &it,       &done,
                    &hard_p,  &d.post.p,   &k,          &G,           &d.state.p};
    check(cudaLaunchCooperativeKernel((void *)k_relay_coop, dim3(unsigned(d.coop_blocks)),
                                      dim3(unsigned(kMaxBlockThreads)), args, 0, stream),
          "cooperative launch");
  } else {
    auto kernel = d.shared_bytes ? k_relay_block<true> : k_relay_block<false>;
    kernel<<<unsigned(B), d.threads, d.shared_bytes, stream>>>(
        d.m, d.n, d.nnz, d.row_ptr.p, d.col.p, d.col_ptr.p, d.col_edge.p, d.prior.p, d.synd.p,
        d.v2c.p, d.c2v.p, d.sum.p, d.tot.p, d.acc.p, d.M.p, d.best.p, d.part.p, d.gammas.p,
        reinterpret_cast<int *>(d.out.p), d.out.p + 4 * B, d.out.p + 5 * B, d.post.p, d.k,
        d.group, d.fast ? 1 : 0);
  }
  check(cudaGetLastError(), "kernel launch");
  const uint8_t *res;
  if (pinned) {
    check(cudaMemcpyAsync(d.out_pinned, d.out.p, 5 * B + vars, cudaMemcpyDeviceToHost, stream),
          "download");
    if (posterior)
      check(cudaMemcpyAsync(d.post_pinned, d.post.p, vars * sizeof(double),
                            cudaMemcpyDeviceToHost, stream),
            "download");
    check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    res = d.out_pinned;
    if (posterior)
      std::memcpy(posterior, d.post_pinned, vars * sizeof(double));
  } else {
    d.out_host.resize(5 * B + vars);
    d.out.download(d.out_host.data(), d.out_host.size());
    res = d.out_host.data();
    if (posterior)
      d.post.download(posterior, vars);
  }
  std::memcpy(iterations, res, 4 * B);
  std::memcpy(converged, res + 4 * B, B);
  std::memcpy(hard, res + 5 * B, vars);
}

bool cuda_device_present() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

} // namespace qldpc
