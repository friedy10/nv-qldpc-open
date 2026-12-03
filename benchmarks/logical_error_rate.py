"""Logical error rate of the [[144,12,12]] bivariate bicycle code.

Code-capacity noise: independent Z errors with probability p, decoded from
the X-check syndrome. A shot fails when the decoder's answer does not
reproduce the syndrome or differs from the true error by a logical operator.

Run: python3 benchmarks/logical_error_rate.py [shots] [cpu|cuda] [results.json]
When cudaq-qec is installed, its nv-qldpc-decoder is run on the same shots.
"""

import json
import sys

import numpy as np

from common import gf2_rank, gross_code, logical_tests, reference_decoder
import qldpc

REF_OSD = {"osd0": 1, "exhaustive": 2, "combination_sweep": 3}
MAX_ITERATIONS = 50
SCALE = 0.625

CONFIGS = [
    ("BP only", dict(use_osd=False)),
    ("BP + OSD-0", dict(use_osd=True, osd_method="osd0", osd_order=0)),
    ("BP + OSD-CS(10)", dict(use_osd=True, osd_method="combination_sweep", osd_order=10)),
]


def failures(H, L, true_errors, syndromes, decoded):
    residual = true_errors ^ decoded
    bad_syndrome = (((decoded @ H.T) % 2) != syndromes).any(axis=1)
    logical = ((residual @ L.T) % 2).any(axis=1)
    return bad_syndrome | logical


def decode_reference(H, p, syndromes, osd):
    options = dict(error_rate=p, max_iterations=MAX_ITERATIONS, bp_method=1, scale_factor=SCALE,
                   use_osd=osd["use_osd"], bp_batch_size=1000)
    if osd["use_osd"]:
        options.update(osd_method=REF_OSD[osd["osd_method"]], osd_order=osd["osd_order"])
    dec = reference_decoder(H, **options)
    if dec is None:
        return None
    out = np.empty((len(syndromes), H.shape[1]), dtype=np.uint8)
    for start in range(0, len(syndromes), 10000):
        chunk = syndromes[start:start + 10000].astype(np.float64).tolist()
        for i, r in enumerate(dec.decode_batch(chunk)):
            out[start + i] = np.array(r.result) > 0.5
    return out


def rate(fail):
    n, k = len(fail), int(fail.sum())
    p = k / n
    return f"{p:.2e} +- {np.sqrt(max(p * (1 - p), 1 / n ** 2) / n):.1e} ({k})"


def main():
    shots = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
    device = sys.argv[2] if len(sys.argv) > 2 else ("cuda" if qldpc.cuda_available() else "cpu")
    HX, HZ = gross_code()
    L = logical_tests(HX, HZ)
    n = HX.shape[1]
    k = n - gf2_rank(HX) - gf2_rank(HZ)
    assert len(L) == k == 12
    print(f"[[{n},{k}]] bivariate bicycle code, {shots} shots per point, min-sum scale {SCALE}, "
          f"{MAX_ITERATIONS} iterations, ours on {device}")
    print(f"{'p':>5}  {'decoder':16s} {'ours: rate +- se (fails)':30s} "
          f"{'reference: rate +- se (fails)':32s} only-ours / only-ref failed")

    results = dict(code="[[144,12,12]] bivariate bicycle", shots=shots, scale_factor=SCALE,
                   max_iterations=MAX_ITERATIONS, device=device, points=[])
    rng = np.random.default_rng(2026)
    for p in (0.04, 0.06, 0.08, 0.10):
        errors = (rng.random((shots, n)) < p).astype(np.uint8)
        syndromes = (errors @ HX.T) % 2
        for label, osd in CONFIGS:
            ours = qldpc.Decoder(HX, error_rate=p, bp_method="min_sum", scale_factor=SCALE,
                                 max_iterations=MAX_ITERATIONS, device=device, **osd)
            f_ours = failures(HX, L, errors, syndromes, ours.decode_batch(syndromes).errors)
            ref = decode_reference(HX, p, syndromes, osd)
            point = dict(p=p, decoder=label, ours_failures=int(f_ours.sum()))
            results["points"].append(point)
            if ref is None:
                print(f"{p:5.2f}  {label:16s} {rate(f_ours):30s} (cudaq-qec not installed)")
                continue
            f_ref = failures(HX, L, errors, syndromes, ref)
            point.update(reference_failures=int(f_ref.sum()),
                         only_ours=int((f_ours & ~f_ref).sum()),
                         only_reference=int((f_ref & ~f_ours).sum()))
            print(f"{p:5.2f}  {label:16s} {rate(f_ours):30s} {rate(f_ref):32s} "
                  f"{int((f_ours & ~f_ref).sum())} / {int((f_ref & ~f_ours).sum())}")
    if len(sys.argv) > 3:
        with open(sys.argv[3], "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
