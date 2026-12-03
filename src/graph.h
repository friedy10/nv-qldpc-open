// Tanner graph of a parity-check matrix in CSR form, plus a column view.
#pragma once
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace qldpc {

struct Graph {
  int m = 0;   // checks (rows)
  int n = 0;   // variables (columns)
  int nnz = 0; // edges

  // Edges are numbered in row-major order: edge e of row r is in
  // [row_ptr[r], row_ptr[r+1]) and touches variable col[e].
  std::vector<int> row_ptr, col;
  // Column view: the edges touching variable v are col_edge[col_ptr[v] .. col_ptr[v+1]).
  std::vector<int> col_ptr, col_edge;

  static Graph from_dense(const uint8_t *H, int m, int n) {
    if (m <= 0 || n <= 0)
      throw std::invalid_argument("parity-check matrix must have positive dimensions");
    Graph g;
    g.m = m;
    g.n = n;
    g.row_ptr.assign(m + 1, 0);
    g.col_ptr.assign(n + 1, 0);
    for (int r = 0; r < m; ++r) {
      for (int c = 0; c < n; ++c)
        if (H[size_t(r) * n + c]) {
          g.col.push_back(c);
          ++g.col_ptr[c + 1];
        }
      g.row_ptr[r + 1] = int(g.col.size());
    }
    g.nnz = int(g.col.size());
    for (int c = 0; c < n; ++c)
      g.col_ptr[c + 1] += g.col_ptr[c];
    g.col_edge.resize(g.nnz);
    std::vector<int> fill(g.col_ptr.begin(), g.col_ptr.end() - 1);
    for (int e = 0; e < g.nnz; ++e)
      g.col_edge[fill[g.col[e]]++] = e;
    return g;
  }
};

struct BpParams {
  int max_iterations = 30;
  int iter_per_check = 1;
  int method = 0;            // 0 sum-product, 1 min-sum
  double scale_factor = 1.0; // min-sum only; 0 selects the adaptive schedule
  double clip_value = 0.0;   // 0 disables clipping
};

} // namespace qldpc
