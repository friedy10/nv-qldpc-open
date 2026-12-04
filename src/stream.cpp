#include "qldpc/stream.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

namespace qldpc {

namespace {

using Clock = std::chrono::steady_clock;

double micros(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::micro>(b - a).count();
}

// Rows of a -1 terminated sparse matrix. Empty rows are kept, so the row
// count is the number of terminators.
std::vector<std::vector<int>> split_rows(const std::vector<int64_t> &flat, int64_t num_cols,
                                         const char *name) {
  if (!flat.empty() && flat.back() != -1)
    throw std::invalid_argument(std::string(name) + " must end with -1");
  std::vector<std::vector<int>> rows(1);
  for (int64_t v : flat) {
    if (v == -1) {
      rows.emplace_back();
      continue;
    }
    if (v < -1 || (num_cols >= 0 && v >= num_cols))
      throw std::invalid_argument(std::string(name) + " has an out-of-range entry " +
                                  std::to_string(v));
    rows.back().push_back(int(v));
  }
  rows.pop_back();
  return rows;
}

// Transposes rows -> columns: for each column, the rows that contain it.
std::vector<std::vector<int>> transpose(const std::vector<std::vector<int>> &rows, int cols) {
  std::vector<std::vector<int>> t(size_t(std::max(cols, 0)));
  for (size_t r = 0; r < rows.size(); ++r)
    for (int c : rows[r])
      t[size_t(c)].push_back(int(r));
  return t;
}

} // namespace

struct StreamDecoder::Impl {
  std::unique_ptr<Decoder> dec;
  int m = 0, n = 0;
  size_t msyn = 0, nobs = 0;
  std::vector<std::vector<int>> meas_to_det; // measurement -> detectors it feeds
  std::vector<std::vector<int>> col_to_obs;  // mechanism -> observables it flips

  // Producer side (the caller of enqueue).
  std::vector<uint8_t> det; // detector bits of the window being filled
  size_t filled = 0;

  // Shared with the worker.
  mutable std::mutex mu;
  mutable std::condition_variable cv_work, cv_done;
  std::vector<uint8_t> corrections;
  struct Job {
    std::vector<uint8_t> det;
    Clock::time_point ready;
    double detectors_us;
  };
  std::deque<Job> jobs;
  // Async hand-off: the first enqueue of a window sets `expecting`, which
  // wakes the worker; it then spins (up to spin_us) for the window to
  // complete instead of sleeping, so the completing enqueue does not pay
  // for a thread wake-up.
  std::atomic<bool> expecting{false};
  std::atomic<uint32_t> queued_jobs{0};
  std::atomic<uint32_t> in_flight{0}; // windows queued or decoding
  std::atomic<bool> stopping{false};
  int spin_us = 0;
  std::vector<std::vector<uint8_t>> spare; // recycled detector buffers
  bool busy = false, stop = false;
  uint64_t generation = 0; // bumped by reset(); stale results are dropped
  StreamTiming timing;
  uint64_t count = 0;
  bool async = false;
  std::thread worker;

  // Decoder-side scratch, used by one decode at a time.
  std::vector<uint8_t> errors;

  void decode(const std::vector<uint8_t> &d, double detectors_us, double queued_us,
              uint64_t gen) {
    const auto t0 = Clock::now();
    uint8_t conv = 0;
    int32_t iters = 0;
    dec->decode_batch(d.data(), 1, errors.data(), &conv, &iters);
    const auto t1 = Clock::now();
    std::vector<uint8_t> flips(nobs, 0);
    for (int c = 0; c < n; ++c)
      if (errors[size_t(c)])
        for (int o : col_to_obs[size_t(c)])
          flips[size_t(o)] ^= 1;
    std::lock_guard<std::mutex> lock(mu);
    if (gen != generation)
      return; // reset() ran while this window was decoding
    for (size_t o = 0; o < nobs; ++o)
      corrections[o] ^= flips[o];
    const auto t2 = Clock::now();
    timing = StreamTiming{detectors_us, micros(t0, t1), micros(t1, t2), queued_us};
    ++count;
  }

  void run() {
    std::unique_lock<std::mutex> lock(mu);
    for (;;) {
      cv_work.wait(lock, [&] { return stop || !jobs.empty() || expecting.load(); });
      if (stop)
        return;
      if (jobs.empty()) {
        // A window has started: spin for it without holding the lock.
        lock.unlock();
        const auto deadline = Clock::now() + std::chrono::microseconds(spin_us);
        while (queued_jobs.load(std::memory_order_acquire) == 0 && !stopping.load() &&
               Clock::now() < deadline) {
        }
        lock.lock();
        if (jobs.empty()) {
          expecting.store(false); // timed out; sleep until the job is queued
          continue;
        }
      }
      Job job = std::move(jobs.front());
      jobs.pop_front();
      queued_jobs.fetch_sub(1, std::memory_order_relaxed);
      expecting.store(false); // this window has arrived
      busy = true;
      const uint64_t gen = generation;
      lock.unlock();
      const double queued = micros(job.ready, Clock::now());
      try {
        decode(job.det, job.detectors_us, queued, gen);
      } catch (...) {
        // A decode cannot fail for a validated configuration; if it does,
        // the window is dropped rather than taking down the worker.
      }
      lock.lock();
      spare.push_back(std::move(job.det));
      busy = false;
      in_flight.fetch_sub(1, std::memory_order_release);
      cv_done.notify_all();
    }
  }
};

StreamDecoder::StreamDecoder(const StreamConfig &c, bool async, int spin_us)
    : impl_(new Impl) {
  Impl &s = *impl_;
  if (c.block_size <= 0 || c.syndrome_size <= 0)
    throw std::invalid_argument("block_size and syndrome_size must be positive");
  s.m = c.syndrome_size;
  s.n = c.block_size;

  const auto H = split_rows(c.H_sparse, s.n, "H_sparse");
  if (int(H.size()) != s.m)
    throw std::invalid_argument("H_sparse has " + std::to_string(H.size()) +
                                " rows but syndrome_size is " + std::to_string(s.m));
  std::vector<uint8_t> dense(size_t(s.m) * size_t(s.n), 0);
  for (int r = 0; r < s.m; ++r)
    for (int col : H[size_t(r)])
      dense[size_t(r) * size_t(s.n) + size_t(col)] ^= 1;

  const auto O = split_rows(c.O_sparse, s.n, "O_sparse");
  s.nobs = O.size();
  s.col_to_obs = transpose(O, s.n);
  for (auto &obs : s.col_to_obs) { // a column listed twice in a row cancels
    std::sort(obs.begin(), obs.end());
    std::vector<int> odd;
    for (size_t i = 0; i < obs.size();) {
      size_t j = i;
      while (j < obs.size() && obs[j] == obs[i])
        ++j;
      if ((j - i) % 2)
        odd.push_back(obs[i]);
      i = j;
    }
    obs.swap(odd);
  }

  const auto D = split_rows(c.D_sparse, -1, "D_sparse");
  if (D.empty())
    throw std::invalid_argument("D_sparse must be provided");
  if (int(D.size()) != s.m)
    throw std::invalid_argument("D_sparse has " + std::to_string(D.size()) +
                                " rows but syndrome_size is " + std::to_string(s.m));
  int max_meas = -1;
  for (const auto &row : D)
    for (int j : row)
      max_meas = std::max(max_meas, j);
  if (max_meas < 0)
    throw std::invalid_argument("D_sparse refers to no measurements");
  s.msyn = size_t(max_meas) + 1;
  s.meas_to_det = transpose(D, int(s.msyn));

  Config dc = c.decoder;
  if (dc.device == Device::Cuda && dc.batch_size == 0)
    dc.batch_size = 1; // one window at a time; many models may share the GPU
  if (dc.num_threads == 0)
    dc.num_threads = 1;
  s.dec.reset(new Decoder(dense.data(), s.m, s.n, dc));

  s.det.assign(size_t(s.m), 0);
  s.errors.assign(size_t(s.n), 0);
  s.corrections.assign(s.nobs, 0);

  // Warm up (allocations, GPU context, kernel load) before the first shot.
  std::vector<uint8_t> zeros(size_t(s.m), 0);
  s.dec->decode_batch(zeros.data(), 1, s.errors.data(), nullptr, nullptr);

  s.async = async;
  s.spin_us = std::max(0, spin_us);
  if (async)
    s.worker = std::thread([&s] { s.run(); });
}

StreamDecoder::~StreamDecoder() {
  Impl &s = *impl_;
  if (s.worker.joinable()) {
    {
      std::lock_guard<std::mutex> lock(s.mu);
      s.stop = true;
      s.stopping.store(true);
    }
    s.cv_work.notify_all();
    s.worker.join();
  }
}

size_t StreamDecoder::measurements_per_decode() const { return impl_->msyn; }
size_t StreamDecoder::num_observables() const { return impl_->nobs; }

bool StreamDecoder::enqueue(const uint8_t *bits, size_t length) {
  Impl &s = *impl_;
  if (length == 0)
    throw std::invalid_argument("syndrome length must be greater than 0");
  if (!bits)
    throw std::invalid_argument("syndrome buffer is null");
  if (length > s.msyn)
    throw std::invalid_argument("syndrome length (" + std::to_string(length) +
                                ") exceeds the measurements per decode (" +
                                std::to_string(s.msyn) + ")");
  if (s.filled + length > s.msyn)
    throw std::length_error("syndrome would overflow the decode window (" +
                            std::to_string(s.filled) + " + " + std::to_string(length) + " > " +
                            std::to_string(s.msyn) + "); it was ignored");

  if (s.async && s.filled == 0 && s.spin_us > 0 && length < s.msyn) {
    s.expecting.store(true);
    s.cv_work.notify_one();
  }

  // Detectors are built as measurements arrive, so a completed window is
  // ready to decode without a pass over D.
  const auto t0 = Clock::now();
  for (size_t i = 0; i < length; ++i)
    if (bits[i])
      for (int d : s.meas_to_det[s.filled + i])
        s.det[size_t(d)] ^= 1;
  s.filled += length;
  if (s.filled < s.msyn)
    return false;
  const auto t1 = Clock::now();
  const double detectors_us = micros(t0, t1);
  s.filled = 0;

  if (!s.async) {
    uint64_t gen;
    {
      std::lock_guard<std::mutex> lock(s.mu);
      gen = s.generation;
    }
    s.decode(s.det, detectors_us, 0.0, gen);
    std::fill(s.det.begin(), s.det.end(), 0);
    return true;
  }

  std::vector<uint8_t> next;
  {
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.spare.empty()) {
      next = std::move(s.spare.back());
      s.spare.pop_back();
    }
    s.jobs.push_back(Impl::Job{std::move(s.det), t1, detectors_us});
    s.queued_jobs.fetch_add(1, std::memory_order_release);
    s.in_flight.fetch_add(1, std::memory_order_relaxed);
  }
  s.cv_work.notify_one();
  next.assign(size_t(s.m), 0);
  s.det.swap(next);
  return true;
}

void StreamDecoder::wait() const {
  Impl &s = *impl_;
  if (!s.async)
    return;
  std::unique_lock<std::mutex> lock(s.mu);
  s.cv_done.wait(lock, [&] { return s.jobs.empty() && !s.busy; });
}

void StreamDecoder::get_corrections(uint8_t *out, size_t length, bool reset) {
  Impl &s = *impl_;
  if (length == 0)
    throw std::invalid_argument("correction length must be greater than 0");
  if (!out)
    throw std::invalid_argument("corrections buffer is null");
  if (length != s.nobs)
    throw std::invalid_argument("correction length (" + std::to_string(length) +
                                ") does not match the number of observables (" +
                                std::to_string(s.nobs) + ")");
  if (s.async && s.spin_us > 0) {
    // The decode usually finishes within microseconds of the last enqueue;
    // spinning avoids paying for a thread wake-up on top.
    const auto deadline = Clock::now() + std::chrono::microseconds(s.spin_us);
    while (s.in_flight.load(std::memory_order_acquire) != 0 && Clock::now() < deadline) {
    }
  }
  std::unique_lock<std::mutex> lock(s.mu);
  if (s.async)
    s.cv_done.wait(lock, [&] { return s.jobs.empty() && !s.busy; });
  std::copy(s.corrections.begin(), s.corrections.end(), out);
  if (reset)
    std::fill(s.corrections.begin(), s.corrections.end(), 0);
}

void StreamDecoder::reset() {
  Impl &s = *impl_;
  std::unique_lock<std::mutex> lock(s.mu);
  ++s.generation;
  for (auto &job : s.jobs)
    s.spare.push_back(std::move(job.det));
  s.queued_jobs.fetch_sub(uint32_t(s.jobs.size()), std::memory_order_relaxed);
  s.in_flight.fetch_sub(uint32_t(s.jobs.size()), std::memory_order_relaxed);
  s.jobs.clear();
  if (s.async)
    s.cv_done.wait(lock, [&] { return !s.busy; });
  std::fill(s.corrections.begin(), s.corrections.end(), 0);
  std::fill(s.det.begin(), s.det.end(), 0);
  s.filled = 0;
}

StreamTiming StreamDecoder::last_timing() const {
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->timing;
}

uint64_t StreamDecoder::decodes() const {
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->count;
}

// ---------------------------------------------------------------------------
// Process-wide registry.

namespace {
std::mutex registry_mutex;
std::vector<std::unique_ptr<StreamDecoder>> registry;
} // namespace

void configure_decoders(const std::vector<StreamConfig> &configs, bool async, int spin_us) {
  std::vector<bool> seen(configs.size(), false);
  for (const auto &c : configs) {
    if (c.id < 0 || size_t(c.id) >= configs.size())
      throw std::invalid_argument("decoder ids must be 0 .. " +
                                  std::to_string(configs.size() - 1) + ", got " +
                                  std::to_string(c.id));
    if (seen[size_t(c.id)])
      throw std::invalid_argument("duplicate decoder id " + std::to_string(c.id));
    seen[size_t(c.id)] = true;
  }
  std::vector<std::unique_ptr<StreamDecoder>> built(configs.size());
  for (const auto &c : configs)
    built[size_t(c.id)].reset(new StreamDecoder(c, async, spin_us));
  std::lock_guard<std::mutex> lock(registry_mutex);
  registry.swap(built);
}

void finalize_decoders() {
  std::vector<std::unique_ptr<StreamDecoder>> old;
  {
    std::lock_guard<std::mutex> lock(registry_mutex);
    old.swap(registry);
  }
}

StreamDecoder &stream_decoder(uint64_t id) {
  std::lock_guard<std::mutex> lock(registry_mutex);
  if (id >= registry.size() || !registry[size_t(id)])
    throw std::invalid_argument("decoder " + std::to_string(id) + " not found");
  return *registry[size_t(id)];
}

bool enqueue_syndromes(uint64_t id, const uint8_t *bits, size_t length, uint64_t) {
  return stream_decoder(id).enqueue(bits, length);
}

void get_corrections(uint64_t id, uint8_t *out, size_t length, bool reset) {
  stream_decoder(id).get_corrections(out, length, reset);
}

void reset_decoder(uint64_t id) { stream_decoder(id).reset(); }

} // namespace qldpc
