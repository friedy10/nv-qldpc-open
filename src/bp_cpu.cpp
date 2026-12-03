#include "bp_cpu.h"
#include "bp_core.h"

namespace qldpc {

bool bp_decode_cpu(const Graph &g, const double *prior, const uint8_t *syndrome,
                   const BpParams &p, BpWork &w, int &iterations) {
  w.v2c.resize(g.nnz);
  w.c2v.resize(g.nnz);
  w.post.assign(prior, prior + g.n);
  for (int e = 0; e < g.nnz; ++e)
    w.v2c[e] = prior[g.col[e]];

  iterations = p.max_iterations;
  for (int it = 0; it < p.max_iterations; ++it) {
    const double alpha = core::min_sum_alpha(p.scale_factor, it);
    for (int r = 0; r < g.m; ++r)
      core::check_update(g.row_ptr[r], g.row_ptr[r + 1], w.v2c.data(), w.c2v.data(),
                         syndrome[r] != 0, p.method, alpha, p.clip_value);
    for (int v = 0; v < g.n; ++v)
      w.post[v] = core::var_update(g.col_edge.data() + g.col_ptr[v],
                                   g.col_ptr[v + 1] - g.col_ptr[v], prior[v], w.c2v.data(),
                                   w.v2c.data(), p.clip_value);

    if ((it + 1) % p.iter_per_check != 0 && it != p.max_iterations - 1)
      continue;
    bool ok = true;
    for (int r = 0; r < g.m && ok; ++r)
      ok = core::check_satisfied(g.row_ptr[r], g.row_ptr[r + 1], g.col.data(), w.post.data(),
                                 syndrome[r] != 0);
    if (ok) {
      iterations = it + 1;
      return true;
    }
  }
  return false;
}

} // namespace qldpc
