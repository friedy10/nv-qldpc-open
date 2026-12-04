"""Streaming decoding of a repetition-code memory experiment.

Measurements are fed one round at a time, as a control system would; the
decoder forms detectors, decodes when its window is complete, and
get_corrections returns the logical correction.

Run: PYTHONPATH=python python3 examples/streaming.py   (needs stim)
"""

import numpy as np
import stim

import qldpc
from qldpc import stream

DISTANCE, ROUNDS, P = 5, 5, 0.01

circuit = stim.Circuit.generated(
    "repetition_code:memory", distance=DISTANCE, rounds=ROUNDS,
    after_clifford_depolarization=P, before_measure_flip_probability=P,
    after_reset_flip_probability=P)


def measurement_maps(circuit):
    """D: detectors x measurements, and L: observables x measurements."""
    rows, obs, measured = [], {}, 0
    for inst in circuit.flattened():
        if inst.name in ("M", "MR"):
            measured += len(inst.targets_copy())
        elif inst.name == "DETECTOR":
            rows.append([measured + t.value for t in inst.targets_copy()])
        elif inst.name == "OBSERVABLE_INCLUDE":
            k = int(inst.gate_args_copy()[0])
            obs.setdefault(k, []).extend(measured + t.value for t in inst.targets_copy())
    D = np.zeros((len(rows), measured), dtype=np.uint8)
    for i, r in enumerate(rows):
        D[i, r] = 1
    L = np.zeros((len(obs), measured), dtype=np.uint8)
    for k, r in obs.items():
        L[k, r] = 1
    return D, L


def error_model(circuit):
    """H: detectors x error mechanisms, O: observables x mechanisms, priors."""
    dem = circuit.detector_error_model(decompose_errors=False).flattened()
    cols, priors = [], []
    for inst in dem:
        if inst.type == "error":
            cols.append(inst.targets_copy())
            priors.append(inst.args_copy()[0])
    H = np.zeros((dem.num_detectors, len(cols)), dtype=np.uint8)
    O = np.zeros((dem.num_observables, len(cols)), dtype=np.uint8)
    for j, targets in enumerate(cols):
        for t in targets:
            (H if t.is_relative_detector_id() else O)[t.val, j] ^= 1
    return H, O, np.array(priors)


D, L = measurement_maps(circuit)
H, O, priors = error_model(circuit)

# One decoder, id 0. Arguments use CUDA-Q QEC's nv-qldpc-decoder names.
config = stream.decoder_config(0, H, O, D, error_rate_vec=priors, bp_method=1,
                               scale_factor=0.5, max_iterations=50, use_osd=True,
                               osd_method=3, osd_order=10)
stream.configure_decoders([config], device="cuda" if qldpc.cuda_available() else "cpu")

per_round = DISTANCE - 1
shots, failures = 2000, 0
meas = circuit.compile_sampler(seed=1).sample(shots).astype(np.uint8)
for record in meas:
    stream.reset_decoder(0)
    for r in range(ROUNDS):                      # ancilla measurements, round by round
        stream.enqueue_syndromes(0, record[r * per_round:(r + 1) * per_round])
    stream.enqueue_syndromes(0, record[ROUNDS * per_round:])   # final data measurements
    correction = stream.get_corrections(0, O.shape[0])
    observed = (L.astype(np.int64) @ record) % 2
    failures += bool((observed ^ correction).any())

print(f"{failures} logical failures in {shots} shots")
print("last window:", stream.timing(0))
