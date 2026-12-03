#pragma once
#include "graph.h"
#include <vector>

namespace qldpc {

struct BpWork {
  std::vector<double> v2c, c2v, post;
};

// Runs BP for one syndrome. On return work.post holds the posterior LLRs.
// Returns true when the hard decision reproduces the syndrome.
bool bp_decode_cpu(const Graph &g, const double *prior, const uint8_t *syndrome,
                   const BpParams &p, BpWork &work, int &iterations);

} // namespace qldpc
