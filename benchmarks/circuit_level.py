"""Logical error rate under circuit-level noise.

A noisy memory experiment is simulated with Stim, its detector error model
becomes the check matrix (detectors x error mechanisms, with one prior per
mechanism), and BP+OSD decodes the detector outcomes. A shot fails when the
decoded mechanisms flip the logical observables differently from what
actually happened.

Codes:
  - rotated surface code, Stim's built-in memory circuit, d rounds
  - bivariate bicycle codes [[72,12,6]] and [[144,12,12]] with a simple
    sequential schedule (all X-check CNOT layers, then all Z-check layers).
    This is a valid extraction circuit but not the depth-optimised one from
    the literature, so its logical error rates are not comparable to
    published numbers for these codes.

Noise, strength p everywhere, the same for both code families (it is the
model Stim's generated surface-code circuits use): two-qubit depolarising
after each CNOT, one-qubit depolarising after each H and on every data qubit
at the start of each round, bit flips after reset and before measurement.
There is no idle noise.

Run: python3 benchmarks/circuit_level.py [shots] [results.json]
`shots` is for [[144,12,12]] (default 5000); [[72,12,6]] gets 4x and the
surface codes 10x.
Needs stim. When cudaq-qec is installed, its nv-qldpc-decoder runs on the
same shots.
"""

import json
import sys
import time

import numpy as np
import stim

from common import bivariate_bicycle, logical_tests, reference_decoder
import qldpc

MAX_ITERATIONS = 50
SCALE = 0.625
OSD_ORDER = 10
REF_OSD = {"osd0": 1, "combination_sweep": 3}
CONFIGS = [("BP + OSD-0", "osd0", 0), (f"BP + OSD-CS({OSD_ORDER})", "combination_sweep", OSD_ORDER)]


def bb_memory_circuit(l, m, a, b, rounds, p):
    """Z-basis memory experiment for a bivariate bicycle code."""
    def shift(n):
        return np.roll(np.eye(n, dtype=np.int64), 1, axis=1)
    mono = {"x": np.kron(shift(l), np.eye(m, dtype=np.int64)),
            "y": np.kron(np.eye(l, dtype=np.int64), shift(m))}
    A = [np.linalg.matrix_power(mono[v], k) for v, k in a]
    B = [np.linalg.matrix_power(mono[v], k) for v, k in b]
    HX, HZ = bivariate_bicycle(l, m, a, b)
    h = l * m
    left, right = np.arange(h), np.arange(h, 2 * h)
    xanc, zanc = np.arange(2 * h, 3 * h), np.arange(3 * h, 4 * h)
    data = np.arange(2 * h)

    # Each monomial is a permutation, so each layer is a set of disjoint CNOTs.
    # X check i: ancilla -> data. Z check i: data -> ancilla.
    x_layers = [(side, np.argmax(M, axis=1)) for side, Ms in ((left, A), (right, B)) for M in Ms]
    z_layers = [(side, np.argmax(M.T, axis=1)) for side, Ms in ((left, B), (right, A)) for M in Ms]

    c = stim.Circuit()
    c.append("R", data)
    c.append("X_ERROR", data, p)
    measured = 0
    prev_x = prev_z = None
    for r in range(rounds):
        c.append("R", np.concatenate([xanc, zanc]))
        c.append("X_ERROR", np.concatenate([xanc, zanc]), p)
        c.append("DEPOLARIZE1", data, p)
        c.append("H", xanc)
        c.append("DEPOLARIZE1", xanc, p)
        c.append("TICK")
        for side, perm in x_layers:
            pairs = np.column_stack([xanc, side[perm]]).ravel()
            c.append("CX", pairs)
            c.append("DEPOLARIZE2", pairs, p)
            c.append("TICK")
        for side, perm in z_layers:
            pairs = np.column_stack([side[perm], zanc]).ravel()
            c.append("CX", pairs)
            c.append("DEPOLARIZE2", pairs, p)
            c.append("TICK")
        c.append("H", xanc)
        c.append("DEPOLARIZE1", xanc, p)
        c.append("X_ERROR", np.concatenate([xanc, zanc]), p)
        c.append("M", np.concatenate([xanc, zanc]))
        this_x = measured + np.arange(h)
        this_z = measured + h + np.arange(h)
        measured += 2 * h

        def rec(i):
            return stim.target_rec(int(i) - measured)
        for i in range(h):
            if prev_x is not None:
                c.append("DETECTOR", [rec(this_x[i]), rec(prev_x[i])])
        for i in range(h):
            targets = [rec(this_z[i])] + ([rec(prev_z[i])] if prev_z is not None else [])
            c.append("DETECTOR", targets)
        prev_x, prev_z = this_x, this_z
        c.append("TICK")

    c.append("X_ERROR", data, p)
    c.append("M", data)
    final = measured + np.arange(2 * h)
    measured += 2 * h
    for i in range(h):
        support = np.flatnonzero(HZ[i])
        c.append("DETECTOR", [stim.target_rec(int(final[q]) - measured) for q in support]
                 + [stim.target_rec(int(prev_z[i]) - measured)])
    for k, logical in enumerate(logical_tests(HZ, HX)):
        c.append("OBSERVABLE_INCLUDE",
                 [stim.target_rec(int(final[q]) - measured) for q in np.flatnonzero(logical)], k)
    return c


def surface_memory_circuit(d, p):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=d, rounds=d, after_clifford_depolarization=p,
        after_reset_flip_probability=p, before_measure_flip_probability=p,
        before_round_data_depolarization=p)


def dem_matrices(circuit):
    """Check matrix, observable matrix and priors of a circuit's error model."""
    dem = circuit.detector_error_model(decompose_errors=False).flattened()
    merged = {}
    for inst in dem:
        if inst.type != "error":
            continue
        dets = frozenset(t.val for t in inst.targets_copy() if t.is_relative_detector_id())
        obs = frozenset(t.val for t in inst.targets_copy() if t.is_logical_observable_id())
        if not dets:
            continue  # invisible to every detector, so no decoder can act on it
        q = inst.args_copy()[0]
        prev = merged.get((dets, obs), 0.0)
        merged[(dets, obs)] = prev * (1 - q) + q * (1 - prev)
    H = np.zeros((circuit.num_detectors, len(merged)), dtype=np.uint8)
    L = np.zeros((circuit.num_observables, len(merged)), dtype=np.uint8)
    priors = np.zeros(len(merged))
    for j, ((dets, obs), q) in enumerate(merged.items()):
        H[list(dets), j] = 1
        L[list(obs), j] = 1
        priors[j] = q
    return H, L, priors


def decode_reference(H, priors, detectors, osd_method, osd_order):
    dec = reference_decoder(H, error_rate_vec=np.asarray(priors, dtype=np.float64), max_iterations=MAX_ITERATIONS,
                            bp_method=1, scale_factor=SCALE, use_osd=True,
                            osd_method=REF_OSD[osd_method], osd_order=osd_order, bp_batch_size=1000)
    if dec is None:
        return None, None
    out = np.empty((len(detectors), H.shape[1]), dtype=np.uint8)
    start = time.perf_counter()
    for begin in range(0, len(detectors), 2000):
        chunk = detectors[begin:begin + 2000].astype(np.float64).tolist()
        for i, r in enumerate(dec.decode_batch(chunk)):
            out[begin + i] = np.array(r.result) > 0.5
    return out, time.perf_counter() - start


def run(name, circuit, p, shots, device, results):
    H, L, priors = dem_matrices(circuit)
    detectors, observables = circuit.compile_detector_sampler(seed=2026).sample(
        shots, separate_observables=True)
    detectors = detectors.astype(np.uint8)
    observables = observables.astype(np.uint8)
    for label, osd_method, osd_order in CONFIGS:
        ours = qldpc.Decoder(H, error_rate_vec=priors, bp_method="min_sum", scale_factor=SCALE,
                             max_iterations=MAX_ITERATIONS, use_osd=True, osd_method=osd_method,
                             osd_order=osd_order, device=device)
        start = time.perf_counter()
        r = ours.decode_batch(detectors)
        t_ours = time.perf_counter() - start
        f_ours = (((r.errors.astype(np.int32) @ L.T) % 2) != observables).any(axis=1)
        row = dict(code=name, p=p, decoder=label, shots=shots, detectors=int(H.shape[0]),
                   mechanisms=int(H.shape[1]), bp_converged=float(r.converged.mean()),
                   ours_failures=int(f_ours.sum()), ours_seconds=t_ours)
        results["rows"].append(row)
        text = (f"{name:22s} p={p:.4f} {label:16s} {H.shape[0]:5d}x{H.shape[1]:<6d} "
                f"BP conv {r.converged.mean():.3f}  ours {f_ours.mean():.2e} ({int(f_ours.sum())}) "
                f"{t_ours:6.1f}s")
        ref, t_ref = decode_reference(H, priors, detectors, osd_method, osd_order)
        if ref is not None:
            f_ref = (((ref.astype(np.int32) @ L.T) % 2) != observables).any(axis=1)
            row.update(reference_failures=int(f_ref.sum()), reference_seconds=t_ref,
                       only_ours=int((f_ours & ~f_ref).sum()),
                       only_reference=int((f_ref & ~f_ours).sum()))
            text += (f"  ref {f_ref.mean():.2e} ({int(f_ref.sum())}) {t_ref:6.1f}s  "
                     f"only-ours/only-ref {row['only_ours']}/{row['only_reference']}")
        print(text, flush=True)


def main():
    # Shots for the largest code; smaller codes get proportionally more.
    shots = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    device = "cuda" if qldpc.cuda_available() else "cpu"
    bb = dict(a=[("x", 3), ("y", 1), ("y", 2)], b=[("y", 3), ("x", 1), ("x", 2)])
    results = dict(max_iterations=MAX_ITERATIONS, scale_factor=SCALE, osd_order=OSD_ORDER,
                   device=device, rows=[])
    print(f"min-sum scale {SCALE}, {MAX_ITERATIONS} iterations, ours on {device}")
    for p in (0.0005, 0.001, 0.002, 0.003):
        for d in (3, 5, 7):
            run(f"surface d={d}", surface_memory_circuit(d, p), p, 10 * shots, device, results)
        run("BB [[72,12,6]]", bb_memory_circuit(6, 6, rounds=6, p=p, **bb), p, 4 * shots, device,
            results)
        run("BB [[144,12,12]]", bb_memory_circuit(12, 6, rounds=12, p=p, **bb), p, shots, device,
            results)
        if len(sys.argv) > 2:
            with open(sys.argv[2], "w") as f:
                json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
