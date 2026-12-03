#include "qldpc/qldpc.h"
#include "qldpc/decoder.hpp"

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
}

qldpc_decoder *qldpc_create(const uint8_t *H, int m, int n, const qldpc_config *c) {
  try {
    if (!c)
      throw std::invalid_argument("config is null");
    if (c->bp_method < 0 || c->bp_method > 1)
      throw std::invalid_argument("bp_method must be 0 or 1");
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
    return new qldpc_decoder(H, m, n, cfg);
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

const char *qldpc_last_error(void) { return last_error.c_str(); }

} // extern "C"
