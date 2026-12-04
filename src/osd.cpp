#include "osd.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace qldpc {

namespace {
inline int ctz64(uint64_t x) { return __builtin_ctzll(x); }
} // namespace

Osd::Osd(const Graph &g, std::vector<double> weights, int order, Method method)
    : g_(g), w_(std::move(weights)), order_(order), method_(method) {
  nonneg_ = std::all_of(w_.begin(), w_.end(), [](double x) { return x >= 0.0; });
}

void Osd::decode(const uint8_t *syndrome, const double *llr, uint8_t *errors) const {
  const int m = g_.m, n = g_.n;

  // Least reliable (most error-like) columns first; index breaks ties.
  std::vector<double> key(n);
  for (int v = 0; v < n; ++v)
    key[v] = (llr[v] != llr[v]) ? 0.0 : llr[v];
  std::vector<int> order(n), pos(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return key[a] < key[b]; });
  for (int j = 0; j < n; ++j)
    pos[order[j]] = j;

  // Augmented bit matrix [H P | s]; bit n of each row is the syndrome.
  const int W = (n + 1 + 63) / 64;
  std::vector<uint64_t> A(size_t(m) * W, 0);
  for (int r = 0; r < m; ++r) {
    uint64_t *row = &A[size_t(r) * W];
    for (int e = g_.row_ptr[r]; e < g_.row_ptr[r + 1]; ++e) {
      const int p = pos[g_.col[e]];
      row[p >> 6] |= 1ull << (p & 63);
    }
    if (syndrome[r])
      row[n >> 6] |= 1ull << (n & 63);
  }

  // Gauss-Jordan elimination in column order.
  std::vector<int> piv, nonpiv;
  piv.reserve(m);
  int pr = 0;
  for (int j = 0; j < n; ++j) {
    if (pr == m) {
      nonpiv.push_back(j);
      continue;
    }
    const int w = j >> 6;
    const uint64_t bit = 1ull << (j & 63);
    int found = -1;
    for (int r = pr; r < m; ++r)
      if (A[size_t(r) * W + w] & bit) {
        found = r;
        break;
      }
    if (found < 0) {
      nonpiv.push_back(j);
      continue;
    }
    uint64_t *prow = &A[size_t(pr) * W];
    if (found != pr)
      std::swap_ranges(prow + w, prow + W, &A[size_t(found) * W + w]);
    for (int r = 0; r < m; ++r) {
      if (r == pr)
        continue;
      uint64_t *row = &A[size_t(r) * W];
      if (row[w] & bit)
        for (int k = w; k < W; ++k)
          row[k] ^= prow[k];
    }
    piv.push_back(j);
    ++pr;
  }
  const int rank = pr;
  const int k = int(nonpiv.size());

  // Reduced columns restricted to the pivot rows, as rank-bit vectors.
  const int RW = std::max(1, (rank + 63) / 64);
  auto column = [&](int j, uint64_t *dst) {
    std::fill(dst, dst + RW, 0);
    const int w = j >> 6, b = j & 63;
    for (int i = 0; i < rank; ++i)
      if ((A[size_t(i) * W + w] >> b) & 1)
        dst[i >> 6] |= 1ull << (i & 63);
  };

  std::vector<uint64_t> best(RW);
  column(n, best.data()); // OSD-0: pivot bits equal the reduced syndrome
  std::vector<int> best_flips;

  const int t = std::min(order_, k);
  if (method_ != kOsd0 && order_ > 0 && k > 0 && rank > 0) {
    std::vector<double> wp(rank), wn(k);
    for (int i = 0; i < rank; ++i)
      wp[i] = w_[order[piv[i]]];
    for (int f = 0; f < k; ++f)
      wn[f] = w_[order[nonpiv[f]]];

    // Total cost of a candidate; stops early once it cannot beat `budget`.
    auto cost = [&](const uint64_t *v, double start, double budget) {
      double c = start;
      for (int w = 0; w < RW; ++w) {
        uint64_t bits = v[w];
        while (bits) {
          c += wp[w * 64 + ctz64(bits)];
          bits &= bits - 1;
        }
        if (nonneg_ && c >= budget)
          return c;
      }
      return c;
    };

    const std::vector<uint64_t> base = best;
    double best_cost = cost(base.data(), 0.0, std::numeric_limits<double>::infinity());

    std::vector<uint64_t> cols(size_t(t) * RW);
    for (int f = 0; f < t; ++f)
      column(nonpiv[f], &cols[size_t(f) * RW]);

    std::vector<uint64_t> cur(base);
    if (method_ == kExhaustive) {
      // Gray-code walk over every non-empty subset of the first t columns.
      uint64_t mask = 0;
      for (uint64_t g = 1; g < (1ull << t); ++g) {
        const int b = ctz64(g);
        mask ^= 1ull << b;
        const uint64_t *c = &cols[size_t(b) * RW];
        for (int w = 0; w < RW; ++w)
          cur[w] ^= c[w];
        double flip_cost = 0.0;
        for (uint64_t bits = mask; bits; bits &= bits - 1)
          flip_cost += wn[ctz64(bits)];
        const double c_total = cost(cur.data(), flip_cost, best_cost);
        if (c_total < best_cost) {
          best_cost = c_total;
          best = cur;
          best_flips.clear();
          for (uint64_t bits = mask; bits; bits &= bits - 1)
            best_flips.push_back(ctz64(bits));
        }
      }
    } else {
      // Every single flip, then every pair among the first t columns.
      //
      // Screening: flipping free column f toggles the pivot bits where the
      // reduced column has ones, so its cost is
      //   base + wn[f] + sum over those rows of (base bit ? -wp : +wp).
      // These sums for all f come from one pass over the rows (cheap,
      // sequential) instead of extracting every column. A candidate is then
      // scored exactly, in the original order and with the original
      // summation, only if the estimate could beat the best so far, so the
      // result is identical to scoring every candidate.
      std::vector<double> signed_w(rank);
      double scale = std::fabs(best_cost);
      for (int i = 0; i < rank; ++i) {
        const bool on = (base[i >> 6] >> (i & 63)) & 1;
        signed_w[i] = on ? -wp[i] : wp[i];
        scale += std::fabs(wp[i]);
      }
      double wn_max = 0.0;
      for (int f = 0; f < k; ++f)
        wn_max = std::max(wn_max, std::fabs(wn[f]));
      const double tol = 1e-9 * (scale + 2.0 * wn_max) + 1e-300;

      std::vector<int> free_index(n, -1);
      for (int f = 0; f < k; ++f)
        free_index[nonpiv[f]] = f;
      std::vector<double> delta(k, 0.0);
      for (int i = 0; i < rank; ++i) {
        const uint64_t *row = &A[size_t(i) * W];
        const double sw = signed_w[i];
        for (int w = 0; w < W; ++w) {
          for (uint64_t bits = row[w]; bits; bits &= bits - 1) {
            const int j = w * 64 + ctz64(bits);
            if (j < n && free_index[j] >= 0)
              delta[free_index[j]] += sw;
          }
        }
      }
      const double base_cost = best_cost;

      std::vector<uint64_t> tmp(RW);
      for (int f = 0; f < k; ++f) {
        if (base_cost + wn[f] + delta[f] > best_cost + tol)
          continue;
        const uint64_t *c;
        if (f < t) {
          c = &cols[size_t(f) * RW];
        } else {
          column(nonpiv[f], tmp.data());
          c = tmp.data();
        }
        for (int w = 0; w < RW; ++w)
          cur[w] = base[w] ^ c[w];
        const double c_total = cost(cur.data(), wn[f], best_cost);
        if (c_total < best_cost) {
          best_cost = c_total;
          best = cur;
          best_flips = {f};
        }
      }
      for (int a = 0; a < t; ++a)
        for (int b = a + 1; b < t; ++b) {
          const uint64_t *ca = &cols[size_t(a) * RW], *cb = &cols[size_t(b) * RW];
          // Rows where both columns have ones are toggled twice: no change.
          double overlap = 0.0;
          for (int w = 0; w < RW; ++w)
            for (uint64_t bits = ca[w] & cb[w]; bits; bits &= bits - 1)
              overlap += signed_w[w * 64 + ctz64(bits)];
          const double estimate =
              base_cost + wn[a] + wn[b] + delta[a] + delta[b] - 2.0 * overlap;
          if (estimate > best_cost + tol)
            continue;
          for (int w = 0; w < RW; ++w)
            cur[w] = base[w] ^ ca[w] ^ cb[w];
          const double c_total = cost(cur.data(), wn[a] + wn[b], best_cost);
          if (c_total < best_cost) {
            best_cost = c_total;
            best = cur;
            best_flips = {a, b};
          }
        }
    }
  }

  std::fill(errors, errors + n, uint8_t(0));
  for (int i = 0; i < rank; ++i)
    if ((best[i >> 6] >> (i & 63)) & 1)
      errors[order[piv[i]]] = 1;
  for (int f : best_flips)
    errors[order[nonpiv[f]]] = 1;
}

} // namespace qldpc
