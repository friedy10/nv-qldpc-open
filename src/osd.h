#pragma once
#include "graph.h"
#include <vector>

namespace qldpc {

// Ordered-statistics post-processing over GF(2).
class Osd {
public:
  enum Method { kOsd0 = 0, kExhaustive = 1, kCombinationSweep = 2 };

  // weights[v] is the cost of setting bit v (log((1-p)/p)).
  Osd(const Graph &g, std::vector<double> weights, int order, Method method);

  // Finds an error consistent with the syndrome, trusting the bits with the
  // lowest LLR least. `errors` receives n bytes.
  void decode(const uint8_t *syndrome, const double *llr, uint8_t *errors) const;

private:
  const Graph &g_;
  std::vector<double> w_;
  int order_;
  Method method_;
  bool nonneg_; // all weights >= 0, so a partial cost is a lower bound
};

} // namespace qldpc
