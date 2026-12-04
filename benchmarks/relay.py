"""Relay-BP against nv-qldpc-decoder's (cudaq-qec 0.6) on circuit-level noise.

By default the reference's Relay-BP does not reproduce its own results from
run to run. Agreement is therefore measured against that baseline: how often
two reference runs disagree, and how often ours disagrees with one of them.

With --repeatable, the reference runs with repeatable=True, and both decoders
use clip_value=200 (repeatable needs clipping). Both decode the same shots of the
same detector error models; logical failures are counted for each.

Speed: one syndrome at a time (median and 99th-percentile latency) and
batches of 1,000 (best of three calls).

Run: python3 benchmarks/relay.py [--repeatable] [shots] [results.json]   (needs stim and cudaq-qec)
"""

import json
import sys
import time

import numpy as np

from circuit_level import bb_memory_circuit, dem_matrices
from common import bring_code, reference_decoder
from realtime import css_memory_circuit
import qldpc

GAMMA_DIST = [-0.24, 0.66]
REPEATABLE = "--repeatable" in sys.argv
if REPEATABLE:
    sys.argv.remove("--repeatable")
CLIP = dict(clip_value=200.0) if REPEATABLE else {}
SETTINGS = [  # name, Relay-BP settings (IBM's published style: many legs, stop after a few)
    ("pre 80, 100 legs, stop at 5", dict(gamma0=0.125, max_iterations=60,
                                         srelay_config={"pre_iter": 80, "num_sets": 100,
                                                        "stopping_criterion": "NConv",
                                                        "stop_nconv": 5})),
    ("pre 80, 20 legs, first", dict(gamma0=0.125, max_iterations=60,
                                    srelay_config={"pre_iter": 80, "num_sets": 20,
                                                   "stopping_criterion": "FirstConv"})),
]


def problems(p):
    HX, HZ = bring_code()
    c, _ = css_memory_circuit(HX, HZ, 3, p)
    yield "Bring [[30,8,3]], 3 rounds", c
    bb = dict(a=[("x", 3), ("y", 1), ("y", 2)], b=[("y", 3), ("x", 1), ("x", 2)])
    yield "BB [[72,12,6]], 6 rounds", bb_memory_circuit(6, 6, rounds=6, p=p, **bb)


def reference(H, priors, args, batch):
    kw = dict(error_rate_vec=np.asarray(priors), bp_method=3, composition=1,
              gamma_dist=GAMMA_DIST, scale_factor=0.0, **CLIP, **args)
    if REPEATABLE:
        kw["repeatable"] = True
    if batch > 1:
        kw["bp_batch_size"] = batch
    return reference_decoder(H, **kw)


def ref_decode(dec, det):
    out = [dec.decode(x.astype(np.float64).tolist()) for x in det]
    return np.array([o.result for o in out]) > 0.5


def best_of(fn, repeats=3):
    """Fastest of a warm-up plus `repeats` timed calls (the machine is shared)."""
    fn()
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return min(times)


def latency(fn, det):
    ts = []
    for x in det:
        t = time.perf_counter()
        fn(x)
        ts.append(time.perf_counter() - t)
    us = np.array(ts) * 1e6
    return float(np.median(us)), float(np.percentile(us, 99))


def main():
    shots = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    out = sys.argv[2] if len(sys.argv) > 2 else None
    p = 0.003
    results = dict(p=p, gamma_dist=GAMMA_DIST, reference_repeatable=REPEATABLE, **CLIP, rows=[])
    for name, circuit in problems(p):
        H, L, priors = dem_matrices(circuit)
        det, obs = circuit.compile_detector_sampler(seed=99).sample(shots, separate_observables=True)
        det = det.astype(np.uint8)
        print(f"--- {name}: {H.shape[0]} x {H.shape[1]}, p={p}, {shots} shots", flush=True)
        for label, args in SETTINGS:
            ours = qldpc.Decoder(H, error_rate_vec=priors, bp_method="min_sum_dmem", composition=1, **CLIP,
                                 gamma_dist=GAMMA_DIST, scale_factor=0.0, device="cuda", **args)
            ref1 = reference(H, priors, args, 1)
            a = ours.decode_batch(det)
            r1 = ref_decode(ref1, det)
            r2 = ref_decode(ref1, det)

            def fails(err):
                return ((err.astype(np.int64) @ L.T) % 2 != obs).any(axis=1)

            row = dict(code=name, setting=label, shots=shots, detectors=int(H.shape[0]),
                       mechanisms=int(H.shape[1]),
                       ours_failures=int(fails(a.errors).sum()),
                       ref_failures=[int(fails(r1).sum()), int(fails(r2).sum())],
                       ours_converged=float(a.converged.mean()),
                       ref_vs_ref=float((r1 != r2).any(axis=1).mean()),
                       ours_vs_ref=float((a.errors.astype(bool) != r1).any(axis=1).mean()))
            sub = det[:min(500, shots)]
            ours.decode(sub[0])
            row["ours_single_us"] = latency(ours.decode, sub)
            row["ref_single_us"] = latency(lambda x: ref1.decode(x.astype(np.float64).tolist()), sub)
            refb = reference(H, priors, args, 1000)
            lst = det[:1000].astype(np.float64).tolist()
            row["ref_batch_ms_per_shot"] = best_of(lambda: refb.decode_batch(lst)) / len(lst) * 1e3
            row["ours_batch_ms_per_shot"] = best_of(lambda: ours.decode_batch(det[:1000])) / 1000 * 1e3
            results["rows"].append(row)
            print(f"  {label:28s} failures ours {row['ours_failures']} ref {row['ref_failures']} | "
                  f"differ ref/ref {row['ref_vs_ref']:.3f} ours/ref {row['ours_vs_ref']:.3f} | "
                  f"single median/p99 us ours {row['ours_single_us'][0]:.0f}/{row['ours_single_us'][1]:.0f} "
                  f"ref {row['ref_single_us'][0]:.0f}/{row['ref_single_us'][1]:.0f} | batch ms/shot "
                  f"ours {row['ours_batch_ms_per_shot']:.3f} ref {row['ref_batch_ms_per_shot']:.3f}",
                  flush=True)
            if out:
                with open(out, "w") as f:
                    json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
