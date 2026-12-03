// Per-check and per-variable belief-propagation updates.
//
// These are shared verbatim by the CPU loop and the CUDA kernels so both
// backends compute the same messages. LLR convention: positive means
// "no error"; a bit is decided as 1 when its posterior is <= 0.
#pragma once
#include <cmath>

#ifdef __CUDACC__
#define QLDPC_FN __host__ __device__ inline
#else
#define QLDPC_FN inline
#endif

namespace qldpc {
namespace core {

const double kMessageFloor = 1e-20;

QLDPC_FN double clip(double x, double c) {
  if (c > 0.0) {
    if (x > c)
      return c;
    if (x < -c)
      return -c;
  }
  return x;
}

// Min-sum scale for iteration `it` (0-based): fixed, or 1 - 2^-(it+1) when
// the configured factor is 0.
QLDPC_FN double min_sum_alpha(double scale_factor, int it) {
  if (scale_factor != 0.0)
    return scale_factor;
  return 1.0 - std::ldexp(1.0, -(it + 1));
}

// Check-to-variable messages for one check whose edges are [e0, e1).
QLDPC_FN void check_update(int e0, int e1, const double *v2c, double *c2v, bool syndrome,
                           int method, double alpha, double clip_value) {
  const double inf = HUGE_VAL;
  if (method == 1) {
    double min1 = inf, min2 = inf;
    int arg = -1;
    int parity = syndrome ? 1 : 0;
    for (int e = e0; e < e1; ++e) {
      const double x = v2c[e];
      const double a = std::fabs(x);
      if (x < 0.0)
        parity ^= 1;
      if (a < min1) {
        min2 = min1;
        min1 = a;
        arg = e;
      } else if (a < min2) {
        min2 = a;
      }
    }
    for (int e = e0; e < e1; ++e) {
      const double mag = alpha * (e == arg ? min2 : min1);
      const int negative = parity ^ (v2c[e] < 0.0 ? 1 : 0);
      c2v[e] = clip(negative ? -mag : mag, clip_value);
    }
  } else {
    // Leave-one-out product of tanh(x/2): prefix products are parked in c2v,
    // then combined with a running suffix product. No division, so a zero
    // incoming message is harmless.
    double prefix = 1.0;
    for (int e = e0; e < e1; ++e) {
      c2v[e] = prefix;
      prefix *= std::tanh(0.5 * v2c[e]);
    }
    double suffix = 1.0;
    for (int e = e1 - 1; e >= e0; --e) {
      const double t = c2v[e] * suffix;
      suffix *= std::tanh(0.5 * v2c[e]);
      double out;
      if (t >= 1.0)
        out = inf;
      else if (t <= -1.0)
        out = -inf;
      else
        out = std::log1p(t) - std::log1p(-t); // 2 * atanh(t)
      c2v[e] = clip(syndrome ? -out : out, clip_value);
    }
  }
}

// Posterior and variable-to-check messages for one variable. `edges` lists
// the `deg` edges that touch it. Returns the (clipped) posterior LLR.
QLDPC_FN double var_update(const int *edges, int deg, double prior, const double *c2v, double *v2c,
                           double clip_value) {
  // The prior is added last: when messages cancel, the rounding of this sum
  // decides the bit, so the order is part of the decoder's behaviour.
  double sum = 0.0;
  for (int k = 0; k < deg; ++k)
    sum += c2v[edges[k]];
  sum += prior;
  for (int k = 0; k < deg; ++k) {
    double v = sum - c2v[edges[k]];
    if (v != v) {
      // inf - inf: rebuild the extrinsic sum without this edge.
      v = prior;
      for (int j = 0; j < deg; ++j)
        if (j != k)
          v += c2v[edges[j]];
      if (v != v)
        v = 0.0;
    }
    v = clip(v, clip_value);
    // A message of exactly zero carries no sign; nudge it to a tiny positive
    // value so ties resolve the same way on every backend.
    if (std::fabs(v) < kMessageFloor)
      v = kMessageFloor;
    v2c[edges[k]] = v;
  }
  if (sum != sum)
    sum = 0.0;
  return clip(sum, clip_value);
}

// True when the hard decision satisfies this check.
QLDPC_FN bool check_satisfied(int e0, int e1, const int *col, const double *post, bool syndrome) {
  int parity = 0;
  for (int e = e0; e < e1; ++e)
    parity ^= (post[col[e]] <= 0.0) ? 1 : 0;
  return parity == (syndrome ? 1 : 0);
}

} // namespace core
} // namespace qldpc
