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
} qldpc_config;

void qldpc_default_config(qldpc_config *config);

/* Returns NULL on failure; see qldpc_last_error(). */
qldpc_decoder *qldpc_create(const uint8_t *H, int m, int n, const qldpc_config *config);
void qldpc_destroy(qldpc_decoder *decoder);

/* Returns 0 on success. converged and iterations may be NULL. */
int qldpc_decode_batch(qldpc_decoder *decoder, const uint8_t *syndromes, size_t batch,
                       uint8_t *errors, uint8_t *converged, int32_t *iterations);

int qldpc_cuda_available(void);

/* Message for the most recent failure on the calling thread. */
const char *qldpc_last_error(void);

#ifdef __cplusplus
}
#endif

#endif
