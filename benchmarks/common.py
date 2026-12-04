"""Codes and GF(2) helpers shared by the benchmark scripts."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))


def gf2_rref(M):
    """Reduced row echelon form over GF(2). Returns (non-zero rows, pivot columns)."""
    M = (np.array(M) % 2).astype(np.uint8)
    pivots, r = [], 0
    for c in range(M.shape[1]):
        if r == M.shape[0]:
            break
        hits = np.flatnonzero(M[r:, c])
        if hits.size == 0:
            continue
        p = r + hits[0]
        if p != r:
            M[[r, p]] = M[[p, r]]
        others = np.flatnonzero(M[:, c])
        others = others[others != r]
        M[others] ^= M[r]
        pivots.append(c)
        r += 1
    return M[:r], pivots


def gf2_rank(M):
    return len(gf2_rref(M)[1])


def gf2_nullspace(M):
    R, pivots = gf2_rref(M)
    n = M.shape[1]
    basis = []
    for f in sorted(set(range(n)) - set(pivots)):
        v = np.zeros(n, dtype=np.uint8)
        v[f] = 1
        for i, p in enumerate(pivots):
            v[p] = R[i, f]
        basis.append(v)
    return np.array(basis, dtype=np.uint8).reshape(-1, n)


def logical_tests(H_detect, H_other):
    """Rows L such that a residual r with H_detect r = 0 is a logical error iff L r != 0.

    These span ker(H_other) modulo the row space of H_detect.
    """
    basis = gf2_rref(H_detect)[0]
    rank = len(basis)
    logicals = []
    for v in gf2_nullspace(H_other):
        trial = np.vstack([basis, v])
        if gf2_rank(trial) > rank:
            basis, rank = trial, rank + 1
            logicals.append(v)
    return np.array(logicals, dtype=np.uint8)


def bivariate_bicycle(l, m, a, b):
    """CSS code from polynomials in x, y; terms are ('x'|'y', power)."""
    def shift(n):
        return np.roll(np.eye(n, dtype=np.int64), 1, axis=1)
    mono = {"x": np.kron(shift(l), np.eye(m, dtype=np.int64)),
            "y": np.kron(np.eye(l, dtype=np.int64), shift(m))}

    def poly(terms):
        return sum(np.linalg.matrix_power(mono[v], k) for v, k in terms) % 2
    A, B = poly(a), poly(b)
    HX = np.hstack([A, B]).astype(np.uint8)
    HZ = np.hstack([B.T, A.T]).astype(np.uint8)
    assert not ((HX @ HZ.T) % 2).any()
    return HX, HZ


def gross_code():
    """The [[144, 12, 12]] bivariate bicycle code."""
    return bivariate_bicycle(12, 6, [("x", 3), ("y", 1), ("y", 2)], [("y", 3), ("x", 1), ("x", 2)])


def bring_code():
    """Bring's code [[30,8,3]]: the {5,5} tiling of a genus-4 surface.

    Built as the great dodecahedron: qubits are the 30 edges of an
    icosahedron, X checks the 12 vertex stars (edges at a vertex) and Z checks
    the 12 faces, each the pentagon of edges linking a vertex's neighbours.
    Returns (HX, HZ), each 12 x 30 with one redundant row.
    """
    phi = (1 + 5 ** 0.5) / 2
    verts = []
    for a in (-1, 1):
        for b in (-phi, phi):
            verts += [(0, a, b), (a, b, 0), (b, 0, a)]
    verts = np.array(verts)
    dist = np.linalg.norm(verts[:, None] - verts[None], axis=2)
    edges = [(i, j) for i in range(12) for j in range(i + 1, 12) if abs(dist[i, j] - 2) < 1e-9]
    index = {e: k for k, e in enumerate(edges)}
    nbrs = [[j for j in range(12) if abs(dist[v, j] - 2) < 1e-9] for v in range(12)]
    HX = np.zeros((12, 30), dtype=np.uint8)
    HZ = np.zeros((12, 30), dtype=np.uint8)
    for v in range(12):
        for u in nbrs[v]:
            HX[v, index[tuple(sorted((u, v)))]] = 1
        for a in nbrs[v]:
            for b in nbrs[v]:
                if a < b and (a, b) in index:
                    HZ[v, index[(a, b)]] = 1
    return HX, HZ


def repetition(d):
    H = np.zeros((d - 1, d), dtype=np.uint8)
    for i in range(d - 1):
        H[i, i] = H[i, i + 1] = 1
    return H


def surface_code_hx(d):
    h = repetition(d)
    return np.hstack([np.kron(h, np.eye(d, dtype=np.uint8)),
                      np.kron(np.eye(d - 1, dtype=np.uint8), h.T)]).astype(np.uint8)


def reference_decoder(H, **options):
    """The cudaq-qec nv-qldpc-decoder, or None when cudaq-qec is not installed."""
    try:
        import cudaq_qec as qec
    except ImportError:
        return None
    return qec.get_decoder("nv-qldpc-decoder", H, use_sparsity=True, **options)
