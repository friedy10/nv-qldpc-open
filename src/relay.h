// Memory BP and Relay-BP (min-sum only), with nv-qldpc-decoder 0.6's options.
//
// Memory BP replaces each variable's prior by a mix of the prior and its
// previous marginal, with memory strength gamma: the prior used in an
// iteration is (1 - gamma) * prior + gamma * marginal. Relay-BP (Müller et
// al., arXiv:2506.01779) runs memory BP with a uniform gamma0 for
// `pre_iter` iterations, then up to `num_sets` legs, each with its own
// per-variable gammas, starting from the previous leg's marginals; every
// converged leg is scored by the summed prior weight of its error, and the
// lowest-weight one is returned.
#pragma once
#include "graph.h"
#include "qldpc/decoder.hpp"

#include <cstdint>
#include <vector>

namespace qldpc {

struct RelayParams {
  int max_iterations = 30; // per leg (and for plain memory BP)
  int iter_per_check = 1;
  double scale_factor = 1.0;
  double clip_value = 0.0;
  // Plain memory BP: legs = 0, pre_iter = max_iterations with gamma0
  // (uniform), or one leg with gammas row 0 (disordered).
  double gamma0 = 0.0;
  int pre_iter = 0;
  int num_sets = 0;
  RelayStop stop = RelayStop::All;
  int stop_nconv = 1;
  // GPU only: false adds messages into per-variable totals with
  // floating-point atomics, whose order (and so the last bits) varies from
  // run to run; true sums them in a fixed order (reproducible, identical to
  // the CPU).
  bool deterministic = true;
};

struct RelayWork {
  std::vector<double> v2c, c2v, sum, marginal, best;
};

// gammas: num_sets rows of n per-variable strengths. On return
// work.marginal (or work.best when converged) holds the output marginals,
// `post` receives them, and the return value says whether any phase
// converged.
bool relay_decode_cpu(const Graph &g, const double *prior, const uint8_t *syndrome,
                      const RelayParams &p, const std::vector<double> &gammas, RelayWork &w,
                      double *post, int &iterations);

// The gamma rows drawn from std::mt19937_64(seed): count
// values, each (max - min) * u + min with u = draw * 2^-64.
std::vector<double> relay_gammas(uint64_t seed, double min, double max, size_t count);

} // namespace qldpc
