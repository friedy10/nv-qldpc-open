"""Differential check against the nv-qldpc-decoder plugin of cudaq-qec.

Needs cudaq-qec installed and a GPU. Run: python3 tests/compare_cudaq.py
Reports how often the two decoders return the same answer; it does not
assert, because tie-breaking and summation order legitimately differ.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import cudaq_qec as qec  # noqa: E402
import qldpc  # noqa: E402
from test_decoder import sample, surface_code_hx  # noqa: E402

OSD_NAMES = {"osd0": 1, "exhaustive": 2, "combination_sweep": 3}


def reference(H, s, p, bp_method, scale_factor, max_iterations, use_osd, osd_method, osd_order):
    opts = dict(use_sparsity=True, error_rate=p, max_iterations=max_iterations,
                bp_method=1 if bp_method == "min_sum" else 0, use_osd=use_osd,
                bp_batch_size=min(len(s), 1000))
    if bp_method == "min_sum":
        opts["scale_factor"] = scale_factor
    if use_osd:
        opts.update(osd_method=OSD_NAMES[osd_method], osd_order=osd_order)
    dec = qec.get_decoder("nv-qldpc-decoder", H, **opts)
    out = dec.decode_batch(s.astype(np.float64).tolist())
    errors = np.array([np.array(r.result) > 0.5 for r in out], dtype=np.uint8)
    converged = np.array([r.converged for r in out], dtype=bool)
    return errors, converged


def main():
    rng = np.random.default_rng(7)
    cases = [
        dict(bp_method="min_sum", scale_factor=1.0, max_iterations=30, use_osd=False),
        dict(bp_method="min_sum", scale_factor=0.0, max_iterations=30, use_osd=False),
        dict(bp_method="sum_product", scale_factor=1.0, max_iterations=30, use_osd=False),
        dict(bp_method="min_sum", scale_factor=1.0, max_iterations=10, use_osd=True,
             osd_method="osd0", osd_order=0),
        dict(bp_method="min_sum", scale_factor=1.0, max_iterations=10, use_osd=True,
             osd_method="combination_sweep", osd_order=6),
        dict(bp_method="min_sum", scale_factor=1.0, max_iterations=10, use_osd=True,
             osd_method="exhaustive", osd_order=6),
    ]
    for d, p in ((7, 0.03), (11, 0.05)):
        H = surface_code_hx(d)
        true_e, s = sample(H, p, 4000, rng)
        print(f"surface code d={d}, {H.shape[0]}x{H.shape[1]}, p={p}, {len(s)} shots")
        for c in cases:
            kw = dict(c)
            kw.setdefault("osd_method", "osd0")
            kw.setdefault("osd_order", 0)
            ref_e, ref_c = reference(H, s, p, **kw)
            ours = qldpc.Decoder(H, error_rate=p, device="cuda", **kw).decode_batch(s)
            same_e = (ours.errors == ref_e).all(axis=1)
            ours_ok = (((ours.errors @ H.T) % 2) == s).all(axis=1)
            ref_ok = (((ref_e @ H.T) % 2) == s).all(axis=1)
            label = f"{c['bp_method']} scale={c['scale_factor']}"
            if c["use_osd"]:
                label += f" + {c['osd_method']}({c['osd_order']})"
            print(f"  {label:44s} same errors {same_e.mean():7.4f}  "
                  f"same converged {(ours.converged == ref_c).mean():7.4f}  "
                  f"syndrome ok ours/ref {ours_ok.mean():.4f}/{ref_ok.mean():.4f}  "
                  f"mean weight ours/ref {ours.errors.sum(1).mean():.3f}/{ref_e.sum(1).mean():.3f}")


if __name__ == "__main__":
    main()
