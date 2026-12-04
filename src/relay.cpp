#include "relay.h"
#include "bp_core.h"

#include <algorithm>
#include <cmath>
#include <random>

namespace qldpc {

std::vector<double> relay_gammas(uint64_t seed, double min, double max, size_t count) {
  // Uniform draws from mt19937_64: one draw per
  // value, u = draw * 2^-64 (pinned below 1), then (max - min) * u + min.
  std::mt19937_64 rng(seed);
  std::vector<double> out(count);
  const double span = max - min;
  for (size_t i = 0; i < count; ++i) {
    double u = double(rng()) * 5.421010862427522e-20;
    if (u >= 1.0)
      u = 0.9999999999999999;
    const double scaled = span * u; // two roundings, not fused
    out[i] = scaled + min;
  }
  return out;
}

namespace {

struct Phase {
  bool pre;             // pre-iterations: uniform gamma0
  double gamma0;
  const double *gammas; // per-variable gammas for a leg
};

// Memory-weighted prior used for the variable-to-check messages. The
// pre-iterations and the legs use different rounding forms.
inline double edge_prior(const Phase &ph, double prior, double marginal, int v) {
  if (ph.pre) {
    const double kept = marginal * ph.gamma0;
    return std::fma(1.0 - ph.gamma0, prior, kept);
  }
  const double g = ph.gammas[v];
  const double fresh = prior * (1.0 - g);
  return std::fma(marginal, g, fresh);
}

// Memory-weighted prior used when storing the new marginal (same form in
// both phases).
inline double marginal_prior(const Phase &ph, double prior, double marginal, int v) {
  const double g = ph.pre ? ph.gamma0 : ph.gammas[v];
  const double fresh = prior * (1.0 - g);
  return std::fma(marginal, g, fresh);
}

} // namespace

bool relay_decode_cpu(const Graph &g, const double *prior, const uint8_t *syndrome,
                      const RelayParams &p, const std::vector<double> &gammas, RelayWork &w,
                      double *post, int &iterations) {
  const int m = g.m, n = g.n;
  w.v2c.resize(size_t(g.nnz));
  w.c2v.resize(size_t(g.nnz));
  w.sum.assign(size_t(n), 0.0);
  w.marginal.assign(prior, prior + n);
  w.best.resize(size_t(n));
  for (int e = 0; e < g.nnz; ++e)
    w.v2c[size_t(e)] = prior[g.col[size_t(e)]];

  const double clip = p.clip_value;
  int total = 0;

  // Runs one phase; true when it converged. The quality of a converged
  // solution (summed prior weight of its 1-bits) goes to `quality`.
  auto run = [&](const Phase &ph, int iters, double &quality) -> bool {
    double alpha = 0.0;
    for (int it = 0; it < iters; ++it) {
      alpha = p.scale_factor != 0.0 ? p.scale_factor : (it == 0 ? 0.5 : 1.0 - (1.0 - alpha) * 0.5);

      // Check update: scaled min-sum. Ties compare by value, so every edge
      // at the minimum magnitude gets the second minimum (equal values).
      for (int r = 0; r < m; ++r) {
        const int e0 = g.row_ptr[size_t(r)], e1 = g.row_ptr[size_t(r) + 1];
        double min1 = HUGE_VAL, min2 = HUGE_VAL;
        int parity = 0;
        for (int e = e0; e < e1; ++e) {
          const double x = w.v2c[size_t(e)];
          const double a = std::fabs(x);
          parity ^= x < 0.0 ? 1 : 0;
          min2 = std::fmin(std::fmax(min1, a), min2);
          min1 = std::fmin(min1, a);
        }
        const int s = syndrome[r] ? 1 : 0;
        for (int e = e0; e < e1; ++e) {
          const double x = w.v2c[size_t(e)];
          const double mag = alpha * (std::fabs(x) == min1 ? min2 : min1);
          const int own = parity ^ (x < 0.0 ? 1 : 0);
          double c = own == s ? mag : -mag;
          if (clip > 0.0)
            c = c > clip ? clip : (c < -clip ? -clip : c);
          w.c2v[size_t(e)] = c;
        }
      }

      // Incoming totals, summed in edge order so results are reproducible.
      for (int v = 0; v < n; ++v) {
        double s = 0.0;
        for (int k = g.col_ptr[size_t(v)]; k < g.col_ptr[size_t(v) + 1]; ++k)
          s += w.c2v[size_t(g.col_edge[size_t(k)])];
        w.sum[size_t(v)] = s;
      }

      const bool check = it == iters - 1 || (it + 1) % p.iter_per_check == 0;
      bool satisfied = true;
      for (int r = 0; r < m; ++r) {
        int parity = 0;
        for (int e = g.row_ptr[size_t(r)]; e < g.row_ptr[size_t(r) + 1]; ++e) {
          const int v = g.col[size_t(e)];
          const double sum = w.sum[size_t(v)];
          const double total_llr = edge_prior(ph, prior[v], w.marginal[size_t(v)], v) + sum;
          const double c = w.c2v[size_t(e)];
          double out = (std::isinf(sum) && std::isinf(c)) ? sum : total_llr - c;
          parity ^= total_llr <= 0.0 ? 1 : 0;
          if (clip > 0.0)
            out = out > clip ? clip : (out < -clip ? -clip : out);
          if (std::fabs(out) < core::kMessageFloor)
            out = core::kMessageFloor;
          w.v2c[size_t(e)] = out;
        }
        if (check && parity != (syndrome[r] ? 1 : 0))
          satisfied = false;
      }

      for (int v = 0; v < n; ++v) {
        w.marginal[size_t(v)] =
            w.sum[size_t(v)] + marginal_prior(ph, prior[v], w.marginal[size_t(v)], v);
        w.sum[size_t(v)] = 0.0;
      }
      ++total;
      if (check && satisfied) {
        // Summed in chunks of 256 variables, then over the chunks: the
        // order the GPU uses.
        double q = 0.0;
        for (int c0 = 0; c0 < n; c0 += 256) {
          double part = 0.0;
          for (int v = c0; v < std::min(n, c0 + 256); ++v)
            if (!(w.marginal[size_t(v)] > 0.0))
              part += prior[v];
          q += part;
        }
        quality = q;
        return true;
      }
    }
    return false;
  };

  double best_quality = 1e20;
  int converged_count = 0;
  bool stop = false;
  auto stop_now = [&] {
    return p.stop == RelayStop::FirstConv ||
           (p.stop == RelayStop::NConv && converged_count >= p.stop_nconv);
  };

  if (p.pre_iter > 0) {
    double q = 0.0;
    if (run(Phase{true, p.gamma0, nullptr}, p.pre_iter, q)) {
      best_quality = q;
      ++converged_count;
      w.best = w.marginal;
      stop = stop_now();
    }
  }
  for (int leg = 0; leg < p.num_sets && !stop; ++leg) {
    for (int e = 0; e < g.nnz; ++e)
      w.v2c[size_t(e)] = prior[g.col[size_t(e)]];
    double q = 0.0;
    if (run(Phase{false, 0.0, gammas.data() + size_t(leg) * size_t(n)}, p.max_iterations, q)) {
      ++converged_count;
      if (q < best_quality) {
        best_quality = q;
        w.best = w.marginal;
      }
      stop = stop_now();
    }
  }

  iterations = total;
  const bool converged = converged_count > 0;
  const std::vector<double> &out = converged ? w.best : w.marginal;
  for (int v = 0; v < n; ++v)
    post[v] = out[size_t(v)];
  return converged;
}

} // namespace qldpc
