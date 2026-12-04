"""GPU cost per BP iteration, separated from fixed per-call overhead.

Each decoder runs a fixed number of iterations T (convergence is only tested
at the end), for several T. Time is linear in T: the slope is the GPU work
per iteration, the intercept is everything else (argument conversion,
launches, transfers, result objects). That makes the slope comparable
between libraries even though they are driven through different Python APIs.

Run: python3 benchmarks/speed.py [results.json]
When cudaq-qec is installed, its nv-qldpc-decoder is measured as well.
"""

import gc
import json
import sys
import time

import numpy as np

from common import gross_code, reference_decoder, surface_code_hx
import qldpc

ITERATIONS = (1, 10, 20, 40)
BATCH = 10000
SINGLE_SHOTS = 300


def best_of(fn, repeats=10):
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return min(times)


def median_single(fn, inputs):
    for x in inputs[:20]:
        fn(x)
    times = []
    for x in inputs:
        t = time.perf_counter()
        fn(x)
        times.append(time.perf_counter() - t)
    return float(np.median(times))


def fit(ts):
    slope, intercept = np.polyfit(ITERATIONS, ts, 1)
    return slope, intercept


def main():
    if not qldpc.cuda_available():
        raise SystemExit("this benchmark needs the CUDA backend")
    results = dict(batch=BATCH, iterations=list(ITERATIONS), rows=[])
    rng = np.random.default_rng(0)
    codes = [("bivariate bicycle [[144,12,12]]", gross_code()[0], 0.06),
             ("surface d=21", surface_code_hx(21), 0.03),
             ("surface d=31", surface_code_hx(31), 0.03)]
    for name, H, p in codes:
        errors = (rng.random((BATCH, H.shape[1])) < p).astype(np.uint8)
        s = (errors @ H.T) % 2
        s_list = s.astype(np.float64).tolist()
        print(f"--- {name}: {H.shape[0]}x{H.shape[1]}, p={p}")
        for method, ref_method in (("min_sum", 1), ("sum_product", 0)):
            rows = {"ours": ([], []), "reference": ([], [])}
            # Ours for every T first, with no reference decoder alive: objects
            # left from the reference's previous configuration were seen to
            # slow the next measurement by up to 6x.
            for T in ITERATIONS:
                ours = qldpc.Decoder(H, error_rate=p, bp_method=method, max_iterations=T,
                                     iter_per_check=T, device="cuda")
                ours.decode_batch(s)  # full-size warm-up
                rows["ours"][0].append(best_of(lambda: ours.decode_batch(s)))
                rows["ours"][1].append(median_single(ours.decode, s[:SINGLE_SHOTS]))
                del ours
            have_ref = True
            for T in ITERATIONS:
                opts = dict(error_rate=p, bp_method=ref_method, max_iterations=T, iter_per_check=T)
                if ref_method == 1:
                    opts["scale_factor"] = 1.0
                ref_batch = reference_decoder(H, bp_batch_size=BATCH, **opts)
                if ref_batch is None:
                    have_ref = False
                    break
                ref_single = reference_decoder(H, **opts)
                ref_batch.decode_batch(s_list)
                rows["reference"][0].append(best_of(lambda: ref_batch.decode_batch(s_list)))
                rows["reference"][1].append(median_single(ref_single.decode, s_list[:SINGLE_SHOTS]))
                del ref_batch, ref_single
                gc.collect()
            for who in ("ours", "reference"):
                if who == "reference" and not have_ref:
                    print("  reference: cudaq-qec not installed")
                    continue
                bs, bi = fit(rows[who][0])
                ss, si = fit(rows[who][1])
                results["rows"].append(dict(
                    code=name, checks=int(H.shape[0]), bits=int(H.shape[1]), method=method,
                    library=who, batch_seconds=rows[who][0], single_seconds=rows[who][1],
                    batch_per_iteration=bs, batch_fixed=bi, single_per_iteration=ss,
                    single_fixed=si))
                print(f"  {method:11s} {who:9s} batch {BATCH}: {bs * 1e3:7.3f} ms/iteration "
                      f"+ {bi * 1e3:7.1f} ms fixed | single: {ss * 1e6:6.1f} us/iteration "
                      f"+ {si * 1e6:6.0f} us fixed")
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
