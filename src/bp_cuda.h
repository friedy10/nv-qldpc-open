#pragma once
#include "graph.h"
#include <cstddef>
#include <memory>
#include <vector>

namespace qldpc {

// Batched BP on one GPU. Each syndrome in a batch is decoded independently.
class CudaBp {
public:
  CudaBp(const Graph &g, const std::vector<double> &prior, const BpParams &p, size_t max_batch);
  ~CudaBp();

  size_t max_batch() const;

  // Decodes `batch` (<= max_batch) syndromes of m bytes each. `hard` gets
  // batch*n decided bits, `posterior` (optional) batch*n LLRs.
  void decode(const uint8_t *syndromes, size_t batch, uint8_t *hard, uint8_t *converged,
              int32_t *iterations, double *posterior);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

bool cuda_device_present();

} // namespace qldpc
