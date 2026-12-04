/* C interface to the qldpc BP+OSD decoder. */
#ifndef QLDPC_H
#define QLDPC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qldpc_decoder qldpc_decoder;

typedef struct {
  double error_rate;
  const double *error_rate_vec; /* n entries, or NULL to use error_rate */
  int max_iterations;
  int iter_per_check;
  int bp_method; /* 0 sum-product, 1 min-sum */
  double scale_factor;
  double clip_value;
  int use_osd;
  int osd_method; /* 0 OSD-0, 1 exhaustive, 2 combination sweep */
  int osd_order;
  int device; /* 0 CPU, 1 CUDA */
  int batch_size;
  int num_threads;
  /* Memory BP and Relay-BP (bp_method 2 or 3). gamma0 NaN means unset. */
  double gamma0;
  int has_gamma_dist;
  double gamma_dist_min, gamma_dist_max;
  const double *explicit_gammas; /* explicit_gamma_rows rows of n, or NULL */
  int explicit_gamma_rows;
  int composition; /* 1: sequential relay */
  int relay_pre_iter, relay_num_sets;
  int relay_stop; /* 0 All, 1 FirstConv, 2 NConv */
  int relay_stop_nconv;
  uint64_t bp_seed;
  int deterministic; /* memory BP / Relay-BP on the GPU: 1 = reproducible */
} qldpc_config;

void qldpc_default_config(qldpc_config *config);

/* Returns NULL on failure; see qldpc_last_error(). */
qldpc_decoder *qldpc_create(const uint8_t *H, int m, int n, const qldpc_config *config);
void qldpc_destroy(qldpc_decoder *decoder);

/* Returns 0 on success. converged and iterations may be NULL. */
int qldpc_decode_batch(qldpc_decoder *decoder, const uint8_t *syndromes, size_t batch,
                       uint8_t *errors, uint8_t *converged, int32_t *iterations);

int qldpc_cuda_available(void);

/* The per-variable gammas drawn for gamma_dist = [min, max] with seed
 * bp_seed: count values from std::mt19937_64, row-major (the same values
 * nv-qldpc-decoder uses for that seed). */
void qldpc_relay_gammas(uint64_t seed, double min, double max, size_t count, double *out);

/* ---- Streaming (real-time) decoding ------------------------------------
 * Same model as CUDA-Q QEC's real-time API: each decoder id owns a window of
 * measurements. D maps measurements to detectors, H detectors to error
 * mechanisms and O mechanisms to observables. Sparse matrices are flattened
 * row by row with every row terminated by -1. */
typedef struct {
  int64_t id;
  int block_size;    /* error mechanisms (columns of H) */
  int syndrome_size; /* detectors (rows of H and D) */
  const int64_t *H_sparse;
  size_t H_len;
  const int64_t *O_sparse;
  size_t O_len;
  const int64_t *D_sparse;
  size_t D_len;
  qldpc_config decoder;
} qldpc_stream_config;

/* Replaces all configured decoders. With async != 0 each decoder decodes on
 * its own worker thread, so enqueue returns as soon as a window completes;
 * the worker spins for up to spin_us microseconds once a window has started
 * so that the hand-off is immediate (0: it sleeps instead).
 * Returns 0 on success. */
int qldpc_configure_decoders(const qldpc_stream_config *configs, size_t count, int async,
                             int spin_us);
void qldpc_finalize_decoders(void);

/* Returns 1 when the bits completed a window (now being decoded), 0 when more
 * are needed, -1 on error (an overflowing enqueue is rejected and ignored). */
int qldpc_enqueue_syndromes(uint64_t decoder_id, const uint8_t *bits, size_t length,
                            uint64_t tag);
/* Waits for pending decodes, then copies one byte per observable. */
int qldpc_get_corrections(uint64_t decoder_id, uint8_t *corrections, size_t length, int reset);
int qldpc_reset_decoder(uint64_t decoder_id);
/* Measurement bits per window, and observables. Return 0 on success. */
int qldpc_stream_shape(uint64_t decoder_id, size_t *measurements, size_t *observables);
/* Microseconds spent on the last window: detectors, decode, corrections,
 * queued (async). Returns 0 on success. */
int qldpc_stream_timing(uint64_t decoder_id, double timing[4]);

/* Packed entry points with the signatures CUDA-Q QEC exports for Quantinuum
 * targets: bit i of the word is measurement i. Errors go to
 * qldpc_last_error() and stderr. */
void enqueue_syndromes_ui64(uint64_t decoder_id, uint64_t syndrome_size, uint64_t syndrome,
                            uint64_t tag);
uint64_t get_corrections_ui64(uint64_t decoder_id, uint64_t return_size, uint64_t reset);
void reset_decoder_ui64(uint64_t decoder_id);

/* Message for the most recent failure on the calling thread. */
const char *qldpc_last_error(void);

#ifdef __cplusplus
}
#endif

#endif
