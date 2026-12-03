#include "qldpc/decoder.hpp"

#include "bp_cpu.h"
#include "graph.h"
#include "osd.h"
#ifdef QLDPC_HAVE_CUDA
#include "bp_cuda.h"
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace qldpc {

namespace {

// Runs fn(i, worker) for i in [0, count) on up to `threads` workers.
template <class Fn> void parallel_for(size_t count, int threads, Fn fn) {
  threads = int(std::min<size_t>(size_t(std::max(threads, 1)), count));
  if (threads <= 1) {
    for (size_t i = 0; i < count; ++i)
      fn(i, 0);
    return;
  }
  std::atomic<size_t> next{0};
  std::exception_ptr error;
  std::mutex error_mutex;
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t)
    pool.emplace_back([&, t] {
      try {
        for (size_t i; (i = next.fetch_add(1)) < count;)
          fn(i, t);
      } catch (...) {
        std::lock_guard<std::mutex> lock(error_mutex);
        if (!error)
          error = std::current_exception();
        next.store(count);
      }
    });
  for (auto &th : pool)
    th.join();
  if (error)
    std::rethrow_exception(error);
}

const int kMaxExhaustiveOrder = 24;
#ifdef QLDPC_HAVE_CUDA
const size_t kGpuMessageBudget = size_t(1) << 30; // bytes of message storage per launch
#endif

} // namespace

struct Decoder::Impl {
  Graph g;
  Config cfg;
  BpParams bp;
  std::vector<double> prior;
  std::unique_ptr<Osd> osd;
  int threads = 1;
#ifdef QLDPC_HAVE_CUDA
  std::unique_ptr<CudaBp> gpu;
  std::mutex gpu_mutex;
#endif
};

Decoder::Decoder(const uint8_t *H, int m, int n, const Config &c) : impl_(new Impl) {
  Impl &d = *impl_;
  if (!H)
    throw std::invalid_argument("parity-check matrix is null");
  d.g = Graph::from_dense(H, m, n);
  d.cfg = c;

  if (c.max_iterations < 1)
    throw std::invalid_argument("max_iterations must be a positive integer");
  if (c.iter_per_check < 1)
    throw std::invalid_argument("iter_per_check must be a positive integer");
  if (c.clip_value < 0.0)
    throw std::invalid_argument("clip_value must be non-negative");
  if (c.scale_factor < 0.0)
    throw std::invalid_argument("scale_factor must be non-negative");
  if (c.osd_order < 0)
    throw std::invalid_argument("osd_order must be non-negative");
  if (c.batch_size < 0 || c.num_threads < 0)
    throw std::invalid_argument("batch_size and num_threads must be non-negative");
  if (!c.error_rate_vec.empty() && int(c.error_rate_vec.size()) != n)
    throw std::invalid_argument("error_rate_vec must have one entry per column");
  if (c.use_osd && c.osd_method == OsdMethod::Exhaustive && c.osd_order > kMaxExhaustiveOrder)
    throw std::invalid_argument("exhaustive OSD supports osd_order up to 24");

  d.bp.max_iterations = c.max_iterations;
  d.bp.iter_per_check = std::min(c.iter_per_check, c.max_iterations);
  d.bp.method = int(c.bp_method);
  d.bp.scale_factor = c.scale_factor;
  d.bp.clip_value = c.clip_value;

  d.prior.resize(n);
  std::vector<double> weights(n);
  for (int v = 0; v < n; ++v) {
    double p = c.error_rate_vec.empty() ? c.error_rate : c.error_rate_vec[v];
    if (!(p == p))
      throw std::invalid_argument("error rate is NaN");
    p = std::min(1.0, std::max(0.0, p));
    d.prior[v] = std::log((1.0 - p) / p); // +inf at p = 0, -inf at p = 1
    weights[v] = std::min(1e6, std::max(-1e6, d.prior[v]));
  }

  d.threads = c.num_threads > 0 ? c.num_threads
                                : int(std::max(1u, std::thread::hardware_concurrency()));
  if (c.use_osd)
    d.osd.reset(new Osd(d.g, std::move(weights), c.osd_order, Osd::Method(int(c.osd_method))));

  if (c.device == Device::Cuda) {
#ifdef QLDPC_HAVE_CUDA
    if (!cuda_device_present())
      throw std::runtime_error("no CUDA device is available");
    size_t batch = size_t(c.batch_size);
    if (batch == 0) {
      const size_t per = std::max<size_t>(1, size_t(2 * d.g.nnz + d.g.n) * sizeof(double));
      batch = std::max<size_t>(1, std::min<size_t>(kGpuMessageBudget / per, 1 << 16));
    }
    d.gpu.reset(new CudaBp(d.g, d.prior, d.bp, batch));
#else
    throw std::runtime_error("this build has no CUDA backend");
#endif
  }
}

Decoder::~Decoder() = default;

int Decoder::num_checks() const { return impl_->g.m; }
int Decoder::num_bits() const { return impl_->g.n; }

void Decoder::decode_batch(const uint8_t *syndromes, size_t batch, uint8_t *errors,
                           uint8_t *converged, int32_t *iterations) {
  Impl &d = *impl_;
  if (batch == 0)
    return;
  if (!syndromes || !errors)
    throw std::invalid_argument("syndromes and errors must not be null");
  const size_t m = size_t(d.g.m), n = size_t(d.g.n);

  std::vector<uint8_t> conv_local;
  std::vector<int32_t> iter_local;
  if (!converged) {
    conv_local.resize(batch);
    converged = conv_local.data();
  }
  if (!iterations) {
    iter_local.resize(batch);
    iterations = iter_local.data();
  }

#ifdef QLDPC_HAVE_CUDA
  if (d.gpu) {
    std::lock_guard<std::mutex> lock(d.gpu_mutex);
    const size_t chunk = d.gpu->max_batch();
    std::vector<double> post;
    if (d.osd)
      post.resize(std::min(chunk, batch) * n);
    for (size_t start = 0; start < batch; start += chunk) {
      const size_t count = std::min(chunk, batch - start);
      d.gpu->decode(syndromes + start * m, count, errors + start * n, converged + start,
                    iterations + start, d.osd ? post.data() : nullptr);
      if (!d.osd)
        continue;
      std::vector<size_t> failed;
      for (size_t b = 0; b < count; ++b)
        if (!converged[start + b])
          failed.push_back(b);
      parallel_for(failed.size(), d.threads, [&](size_t i, int) {
        const size_t b = failed[i];
        d.osd->decode(syndromes + (start + b) * m, post.data() + b * n,
                      errors + (start + b) * n);
      });
    }
    return;
  }
#endif

  std::vector<BpWork> work(size_t(std::max(1, d.threads)));
  parallel_for(batch, d.threads, [&](size_t b, int t) {
    BpWork &w = work[size_t(t)];
    int iters = 0;
    const uint8_t *s = syndromes + b * m;
    uint8_t *out = errors + b * n;
    const bool ok = bp_decode_cpu(d.g, d.prior.data(), s, d.bp, w, iters);
    converged[b] = ok ? 1 : 0;
    iterations[b] = iters;
    if (ok || !d.osd) {
      for (size_t v = 0; v < n; ++v)
        out[v] = w.post[v] <= 0.0 ? 1 : 0;
    } else {
      d.osd->decode(s, w.post.data(), out);
    }
  });
}

bool cuda_available() {
#ifdef QLDPC_HAVE_CUDA
  return cuda_device_present();
#else
  return false;
#endif
}

} // namespace qldpc
