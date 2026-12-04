#include "qldpc/qldpc.h"
#include "qldpc/decoder.hpp"
#include "qldpc/stream.hpp"
#include "relay.h"

#include <algorithm>

#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>

namespace {
thread_local std::string last_error;
}

struct qldpc_decoder {
  qldpc::Decoder impl;
  qldpc_decoder(const uint8_t *H, int m, int n, const qldpc::Config &c) : impl(H, m, n, c) {}
};

extern "C" {

void qldpc_default_config(qldpc_config *c) {
  const qldpc::Config d;
  c->error_rate = d.error_rate;
  c->error_rate_vec = nullptr;
  c->max_iterations = d.max_iterations;
  c->iter_per_check = d.iter_per_check;
  c->bp_method = int(d.bp_method);
  c->scale_factor = d.scale_factor;
  c->clip_value = d.clip_value;
  c->use_osd = d.use_osd ? 1 : 0;
  c->osd_method = int(d.osd_method);
  c->osd_order = d.osd_order;
  c->device = int(d.device);
  c->batch_size = d.batch_size;
  c->num_threads = d.num_threads;
  c->gamma0 = d.gamma0;
  c->has_gamma_dist = 0;
  c->gamma_dist_min = c->gamma_dist_max = 0.0;
  c->explicit_gammas = nullptr;
  c->explicit_gamma_rows = 0;
  c->composition = d.composition;
  c->relay_pre_iter = d.relay_pre_iter;
  c->relay_num_sets = d.relay_num_sets;
  c->relay_stop = int(d.relay_stop);
  c->relay_stop_nconv = d.relay_stop_nconv;
  c->bp_seed = d.bp_seed;
  c->deterministic = d.deterministic ? 1 : 0;
}

}

namespace {

qldpc::Config to_config(const qldpc_config *c, int n) {
  if (!c)
    throw std::invalid_argument("config is null");
  if (c->bp_method < 0 || c->bp_method > 3)
    throw std::invalid_argument("bp_method must be 0, 1, 2 or 3");
  if (c->relay_stop < 0 || c->relay_stop > 2)
    throw std::invalid_argument("relay_stop must be 0 (All), 1 (FirstConv) or 2 (NConv)");
  if (c->osd_method < 0 || c->osd_method > 2)
    throw std::invalid_argument("osd_method must be 0, 1 or 2");
  if (c->device < 0 || c->device > 1)
    throw std::invalid_argument("device must be 0 or 1");
  qldpc::Config cfg;
  cfg.error_rate = c->error_rate;
  if (c->error_rate_vec && n > 0)
    cfg.error_rate_vec.assign(c->error_rate_vec, c->error_rate_vec + n);
  cfg.max_iterations = c->max_iterations;
  cfg.iter_per_check = c->iter_per_check;
  cfg.bp_method = qldpc::BpMethod(c->bp_method);
  cfg.scale_factor = c->scale_factor;
  cfg.clip_value = c->clip_value;
  cfg.use_osd = c->use_osd != 0;
  cfg.osd_method = qldpc::OsdMethod(c->osd_method);
  cfg.osd_order = c->osd_order;
  cfg.device = qldpc::Device(c->device);
  cfg.batch_size = c->batch_size;
  cfg.num_threads = c->num_threads;
  cfg.gamma0 = c->gamma0;
  if (c->has_gamma_dist)
    cfg.gamma_dist = {c->gamma_dist_min, c->gamma_dist_max};
  if (c->explicit_gammas && c->explicit_gamma_rows > 0 && n > 0)
    for (int r = 0; r < c->explicit_gamma_rows; ++r)
      cfg.explicit_gammas.emplace_back(c->explicit_gammas + size_t(r) * size_t(n),
                                       c->explicit_gammas + size_t(r + 1) * size_t(n));
  cfg.composition = c->composition;
  cfg.relay_pre_iter = c->relay_pre_iter;
  cfg.relay_num_sets = c->relay_num_sets;
  cfg.relay_stop = qldpc::RelayStop(c->relay_stop);
  cfg.relay_stop_nconv = c->relay_stop_nconv;
  cfg.bp_seed = c->bp_seed;
  cfg.deterministic = c->deterministic != 0;
  return cfg;
}

int fail(const std::exception &e) {
  last_error = e.what();
  return -1;
}

} // namespace

extern "C" {

qldpc_decoder *qldpc_create(const uint8_t *H, int m, int n, const qldpc_config *c) {
  try {
    return new qldpc_decoder(H, m, n, to_config(c, n));
  } catch (const std::exception &e) {
    last_error = e.what();
    return nullptr;
  }
}

void qldpc_destroy(qldpc_decoder *d) { delete d; }

int qldpc_decode_batch(qldpc_decoder *d, const uint8_t *syndromes, size_t batch, uint8_t *errors,
                       uint8_t *converged, int32_t *iterations) {
  try {
    if (!d)
      throw std::invalid_argument("decoder is null");
    d->impl.decode_batch(syndromes, batch, errors, converged, iterations);
    return 0;
  } catch (const std::exception &e) {
    last_error = e.what();
    return 1;
  }
}

int qldpc_cuda_available(void) { return qldpc::cuda_available() ? 1 : 0; }

void qldpc_relay_gammas(uint64_t seed, double min, double max, size_t count, double *out) {
  const auto g = qldpc::relay_gammas(seed, min, max, count);
  std::copy(g.begin(), g.end(), out);
}

int qldpc_configure_decoders(const qldpc_stream_config *configs, size_t count, int async,
                             int spin_us) {
  try {
    if (!configs && count)
      throw std::invalid_argument("configs is null");
    std::vector<qldpc::StreamConfig> list(count);
    for (size_t i = 0; i < count; ++i) {
      const qldpc_stream_config &c = configs[i];
      qldpc::StreamConfig &s = list[i];
      s.id = c.id;
      s.block_size = c.block_size;
      s.syndrome_size = c.syndrome_size;
      if ((!c.H_sparse && c.H_len) || (!c.O_sparse && c.O_len) || (!c.D_sparse && c.D_len))
        throw std::invalid_argument("sparse matrix pointer is null");
      s.H_sparse.assign(c.H_sparse, c.H_sparse + c.H_len);
      s.O_sparse.assign(c.O_sparse, c.O_sparse + c.O_len);
      s.D_sparse.assign(c.D_sparse, c.D_sparse + c.D_len);
      s.decoder = to_config(&c.decoder, c.block_size);
    }
    qldpc::configure_decoders(list, async != 0, spin_us);
    return 0;
  } catch (const std::exception &e) {
    return fail(e);
  }
}

void qldpc_finalize_decoders(void) { qldpc::finalize_decoders(); }

int qldpc_enqueue_syndromes(uint64_t id, const uint8_t *bits, size_t length, uint64_t tag) {
  try {
    return qldpc::enqueue_syndromes(id, bits, length, tag) ? 1 : 0;
  } catch (const std::exception &e) {
    return fail(e);
  }
}

int qldpc_get_corrections(uint64_t id, uint8_t *out, size_t length, int reset) {
  try {
    qldpc::get_corrections(id, out, length, reset != 0);
    return 0;
  } catch (const std::exception &e) {
    return fail(e);
  }
}

int qldpc_reset_decoder(uint64_t id) {
  try {
    qldpc::reset_decoder(id);
    return 0;
  } catch (const std::exception &e) {
    return fail(e);
  }
}

int qldpc_stream_shape(uint64_t id, size_t *measurements, size_t *observables) {
  try {
    auto &s = qldpc::stream_decoder(id);
    if (measurements)
      *measurements = s.measurements_per_decode();
    if (observables)
      *observables = s.num_observables();
    return 0;
  } catch (const std::exception &e) {
    return fail(e);
  }
}

int qldpc_stream_timing(uint64_t id, double timing[4]) {
  try {
    const auto t = qldpc::stream_decoder(id).last_timing();
    timing[0] = t.detectors;
    timing[1] = t.decode;
    timing[2] = t.corrections;
    timing[3] = t.queued;
    return 0;
  } catch (const std::exception &e) {
    return fail(e);
  }
}

void enqueue_syndromes_ui64(uint64_t id, uint64_t size, uint64_t word, uint64_t tag) {
  if (size > 64) {
    last_error = "syndrome_size must be at most 64 for a packed word";
    std::fprintf(stderr, "qldpc: %s\n", last_error.c_str());
    return;
  }
  uint8_t bits[64];
  for (uint64_t i = 0; i < size; ++i)
    bits[i] = uint8_t((word >> i) & 1);
  if (qldpc_enqueue_syndromes(id, bits, size_t(size), tag) < 0)
    std::fprintf(stderr, "qldpc: %s\n", last_error.c_str());
}

uint64_t get_corrections_ui64(uint64_t id, uint64_t size, uint64_t reset) {
  if (size > 64) {
    last_error = "return_size must be at most 64 for a packed word";
    std::fprintf(stderr, "qldpc: %s\n", last_error.c_str());
    return 0;
  }
  uint8_t bits[64] = {0};
  if (qldpc_get_corrections(id, bits, size_t(size), reset != 0) < 0) {
    std::fprintf(stderr, "qldpc: %s\n", last_error.c_str());
    return 0;
  }
  uint64_t word = 0;
  for (uint64_t i = 0; i < size; ++i)
    word |= uint64_t(bits[i]) << i;
  return word;
}

void reset_decoder_ui64(uint64_t id) {
  if (qldpc_reset_decoder(id) < 0)
    std::fprintf(stderr, "qldpc: %s\n", last_error.c_str());
}

const char *qldpc_last_error(void) { return last_error.c_str(); }

} // extern "C"
