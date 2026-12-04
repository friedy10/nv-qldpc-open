"""Streaming layer against CUDA-Q QEC's own (cudaq-qec 0.6 or later).

Both stacks load the same multi_decoder_config YAML text, written by CUDA-Q
QEC's own writer, and get the same measurement records, streamed round by
round. (That writer keeps 6 significant digits of each prior, so both must
read the YAML for the problems to be identical.)
With BP only, the corrections must be identical on every shot; with BP+OSD
they may differ where OSD picks a different (equally likely) error.

Run: python3 tests/compare_cudaq_stream.py   (needs cudaq-qec, stim and a GPU)
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, os.path.join(HERE, "..", "benchmarks"))

from circuit_level import dem_matrices  # noqa: E402
from common import bring_code  # noqa: E402
from qldpc import stream  # noqa: E402
from realtime import Ours, Reference, css_memory_circuit, measurement_maps, stream_shots  # noqa: E402

SHOTS = 2000


def main():
    HX, HZ = bring_code()
    for rounds, p in ((3, 0.004), (9, 0.002)):
        circuit, per_round = css_memory_circuit(HX, HZ, rounds, p)
        H, L, priors = dem_matrices(circuit)
        D, _ = measurement_maps(circuit)
        meas = circuit.compile_sampler(seed=31).sample(SHOTS).astype(np.uint8)
        pieces = [meas[:, r * per_round:(r + 1) * per_round] for r in range(rounds)]
        final = meas[:, rounds * per_round:]
        print(f"Bring's code, {rounds} rounds, p={p}: {SHOTS} shots")
        for name, args in (
                ("min-sum BP", dict(bp_method=1, scale_factor=0.5, max_iterations=49)),
                ("sum-product BP", dict(bp_method=0, max_iterations=100)),
                ("min-sum + OSD-CS 10", dict(bp_method=1, scale_factor=0.5, max_iterations=49,
                                             use_osd=True, osd_method=3, osd_order=10))):
            entry = stream.decoder_config(0, H, L, D, error_rate_vec=priors.tolist(), **args)
            ref = Reference([entry])
            got = {}
            got["reference"], _ = stream_shots(ref, pieces, final, L.shape[0])
            ref.close()
            for label, make in (("ours cuda", lambda: Ours(None, "cuda", False, ref.yaml)),
                                ("ours cpu", lambda: Ours(None, "cpu", False, ref.yaml))):
                impl = make()
                got[label], _ = stream_shots(impl, pieces, final, L.shape[0])
                impl.close()
            for label in ("ours cuda", "ours cpu"):
                same = (got[label] == got["reference"]).all(axis=1).mean()
                print(f"  {name:20s} {label:9s}: identical corrections on {same:.4f} of shots")
                if "OSD" not in name:
                    assert same == 1.0, (name, label)
    print("streaming BP matches CUDA-Q QEC on every shot")


if __name__ == "__main__":
    main()
