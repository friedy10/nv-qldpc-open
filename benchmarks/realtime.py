"""Streaming decode latency and accuracy on Bring's code, at the BP+OSD
settings Quantinuum used on Helios (arXiv:2612.02257, Table VI).

The paper decodes its kirigami circuits on Bring's code [[30,8,3]] in real
time through CUDA-Q QEC's streaming API with the closed-source
nv-qldpc-decoder. Their circuits (surgery, magic-state teleportation) are
not reproduced here; this uses a Z-basis memory experiment on the same code
as a proxy, with the same decoder settings and the same API.

Each shot is streamed as it would be on hardware: one enqueue_syndromes call
per round of ancilla measurements, then one for the final data
measurements, then get_corrections. The latency is the time from the last
enqueue (the last measurement arriving) to get_corrections returning, which
covers forming detectors, BP+OSD and folding the result into the
observables: the same span the paper reports. Both stacks are called
in-process through ctypes with prepared buffers, so the Python cost is the
same few microseconds for each.

Run: python3 benchmarks/realtime.py [shots] [results.json]
Needs stim. The reference runs when cudaq-qec (0.6 or later) is installed.
"""

import ctypes
import json
import os
import sys
import time

import numpy as np
import stim

from common import bring_code, logical_tests
from circuit_level import dem_matrices
import qldpc
from qldpc import stream

CONFIGS = [  # name, nv-qldpc-decoder arguments (Table VI)
    ("sum-product, 100 it, OSD-CS 50", dict(bp_method=0, max_iterations=100, osd_order=50)),
    ("min-sum 0.2, 50 it, OSD-CS 50", dict(bp_method=1, scale_factor=0.2, max_iterations=50,
                                           osd_order=50)),
    ("min-sum 0.2, 25 it, OSD-CS 50", dict(bp_method=1, scale_factor=0.2, max_iterations=25,
                                           osd_order=50)),
    ("min-sum 0.5, 100 it, OSD-CS 10", dict(bp_method=1, scale_factor=0.5, max_iterations=100,
                                            osd_order=10)),
    ("min-sum 0.5, 49 it, OSD-CS 10", dict(bp_method=1, scale_factor=0.5, max_iterations=49,
                                           osd_order=10)),
    ("min-sum 0.5, 49 it, OSD-CS 300", dict(bp_method=1, scale_factor=0.5, max_iterations=49,
                                            osd_order=300)),
]
SETTINGS = [(3, 0.001), (3, 0.002), (3, 0.004), (9, 0.002)]  # (rounds, p)

U8P = ctypes.POINTER(ctypes.c_uint8)


def cnot_layers(H):
    """Splits the check-qubit edges of H into layers touching each qubit once."""
    layers = []
    for r, c in zip(*np.nonzero(H)):
        for layer in layers:
            if r not in layer["checks"] and c not in layer["qubits"]:
                break
        else:
            layer = {"checks": set(), "qubits": set(), "pairs": []}
            layers.append(layer)
        layer["checks"].add(r)
        layer["qubits"].add(c)
        layer["pairs"].append((r, c))
    return [layer["pairs"] for layer in layers]


def css_memory_circuit(HX, HZ, rounds, p):
    """Z-basis memory experiment with the noise of circuit_level.py.

    Each round measures every X check and then every Z check (all X-check
    CNOT layers first, then all Z-check layers). Returns the circuit and the
    number of ancilla measurements per round.
    """
    n, mx, mz = HX.shape[1], HX.shape[0], HZ.shape[0]
    data = np.arange(n)
    xanc, zanc = n + np.arange(mx), n + mx + np.arange(mz)
    anc = np.concatenate([xanc, zanc])
    c = stim.Circuit()
    c.append("R", data)
    c.append("X_ERROR", data, p)
    measured = 0
    prev = None
    for _ in range(rounds):
        c.append("R", anc)
        c.append("X_ERROR", anc, p)
        c.append("DEPOLARIZE1", data, p)
        c.append("H", xanc)
        c.append("DEPOLARIZE1", xanc, p)
        c.append("TICK")
        for layer in cnot_layers(HX):
            pairs = [q for r, d in layer for q in (xanc[r], data[d])]
            c.append("CX", pairs)
            c.append("DEPOLARIZE2", pairs, p)
            c.append("TICK")
        for layer in cnot_layers(HZ):
            pairs = [q for r, d in layer for q in (data[d], zanc[r])]
            c.append("CX", pairs)
            c.append("DEPOLARIZE2", pairs, p)
            c.append("TICK")
        c.append("H", xanc)
        c.append("DEPOLARIZE1", xanc, p)
        c.append("X_ERROR", anc, p)
        c.append("M", anc)
        this = measured + np.arange(mx + mz)
        measured += mx + mz

        def rec(i):
            return stim.target_rec(int(i) - measured)
        for i in range(mx):  # X checks are random in the first round
            if prev is not None:
                c.append("DETECTOR", [rec(this[i]), rec(prev[i])])
        for i in range(mz):
            c.append("DETECTOR", [rec(this[mx + i])]
                     + ([rec(prev[mx + i])] if prev is not None else []))
        prev = this
        c.append("TICK")
    c.append("X_ERROR", data, p)
    c.append("M", data)
    final = measured + data
    measured += n
    for i in range(mz):
        c.append("DETECTOR", [stim.target_rec(int(final[q]) - measured) for q in np.flatnonzero(HZ[i])]
                 + [stim.target_rec(int(prev[mx + i]) - measured)])
    for k, logical in enumerate(logical_tests(HZ, HX)):
        c.append("OBSERVABLE_INCLUDE",
                 [stim.target_rec(int(final[q]) - measured) for q in np.flatnonzero(logical)], k)
    return c, mx + mz


def measurement_maps(circuit):
    """D (detectors x measurements) and the observables' measurement sets."""
    D, L = [], {}
    measured = 0
    for inst in circuit.flattened():
        if inst.name in ("M", "MR", "MX", "MY", "MZ", "MRX", "MRY", "MRZ"):
            measured += len(inst.targets_copy())
        elif inst.name == "DETECTOR":
            D.append([measured + t.value for t in inst.targets_copy()])
        elif inst.name == "OBSERVABLE_INCLUDE":
            k = int(inst.gate_args_copy()[0])
            L.setdefault(k, []).extend(measured + t.value for t in inst.targets_copy())
    Dm = np.zeros((len(D), measured), dtype=np.uint8)
    for i, row in enumerate(D):
        for j in row:
            Dm[i, j] ^= 1
    Lm = np.zeros((len(L), measured), dtype=np.uint8)
    for k, row in L.items():
        for j in row:
            Lm[k, j] ^= 1
    return Dm, Lm


class Ours:
    def __init__(self, entries, device, async_decode, yaml_text=None):
        if yaml_text is not None:
            stream.configure_decoders_from_str(yaml_text, device=device, async_decode=async_decode)
        else:
            stream.configure_decoders(entries, device=device, async_decode=async_decode)
        lib = qldpc._lib
        self.enqueue = lambda i, buf, n: lib.qldpc_enqueue_syndromes(i, buf, n, 0)
        self.get = lambda i, buf, n: lib.qldpc_get_corrections(i, buf, n, 0)
        self.reset = lib.qldpc_reset_decoder

    def close(self):
        stream.finalize_decoders()


class Reference:
    """CUDA-Q QEC's host-side streaming functions, called directly."""

    def __init__(self, entries):
        import cudaq_qec as qec
        libdir = os.path.join(os.path.dirname(qec.__file__), "lib")
        ctypes.CDLL(os.path.join(libdir, "libcudaq-qec.so"), mode=ctypes.RTLD_GLOBAL)
        rt = ctypes.CDLL(os.path.join(libdir, "libcudaq-qec-realtime-decoding.so"),
                         mode=ctypes.RTLD_GLOBAL)
        configure = rt._ZN5cudaq3qec8decoding6config27configure_decoders_from_strEPKc
        configure.argtypes, configure.restype = [ctypes.c_char_p], ctypes.c_int
        self._finalize = rt._ZN5cudaq3qec8decoding6config17finalize_decodersEv
        enqueue = rt._ZN5cudaq3qec8decoding4host17enqueue_syndromesEmPhmm
        enqueue.argtypes = [ctypes.c_uint64, U8P, ctypes.c_uint64, ctypes.c_uint64]
        enqueue.restype = None
        get = rt._ZN5cudaq3qec8decoding4host15get_correctionsEmPhmb
        get.argtypes = [ctypes.c_uint64, U8P, ctypes.c_uint64, ctypes.c_bool]
        get.restype = None
        reset = rt._ZN5cudaq3qec8decoding4host13reset_decoderEm
        reset.argtypes, reset.restype = [ctypes.c_uint64], None
        self.enqueue = lambda i, buf, n: enqueue(i, buf, n, 0)
        self.get = lambda i, buf, n: get(i, buf, n, False)
        self.reset = reset

        decoders = []
        for e in entries:  # written with CUDA-Q QEC's own YAML writer
            c = qec.decoder_config()
            c.id, c.type = e["id"], e["type"]
            c.block_size, c.syndrome_size = e["block_size"], e["syndrome_size"]
            c.H_sparse, c.O_sparse, c.D_sparse = e["H_sparse"], e["O_sparse"], e["D_sparse"]
            nv = qec.nv_qldpc_decoder_config()
            for k, v in e["decoder_custom_args"].items():
                setattr(nv, k, v)
            c.set_decoder_custom_args(nv)
            decoders.append(c)
        mc = qec.multi_decoder_config()
        mc.decoders = decoders
        # Note: this writer keeps 6 significant digits of each prior.
        self.yaml = mc.to_yaml_str(200)
        if configure(self.yaml.encode()) != 0:
            raise RuntimeError("reference configure_decoders failed")

    def close(self):
        self._finalize()


def stream_shots(impl, rounds_bits, final_bits, nobs):
    """Streams every shot; returns corrections and last-measurement latencies."""
    shots = final_bits.shape[0]
    out = np.zeros((shots, nobs), dtype=np.uint8)
    latency = np.zeros(shots)
    pieces = [np.ascontiguousarray(r) for r in rounds_bits] + [np.ascontiguousarray(final_bits)]
    widths = [p.shape[1] for p in pieces]
    for s in range(shots):
        impl.reset(0)
        bufs = [p[s].ctypes.data_as(U8P) for p in pieces]
        for buf, w in zip(bufs[:-1], widths[:-1]):
            impl.enqueue(0, buf, w)
        o = out[s].ctypes.data_as(U8P)
        t0 = time.perf_counter()
        impl.enqueue(0, bufs[-1], widths[-1])
        impl.get(0, o, nobs)
        latency[s] = time.perf_counter() - t0
    return out, latency


def summary(lat):
    us = lat * 1e6
    return dict(median_us=float(np.median(us)), p95_us=float(np.percentile(us, 95)),
                p99_us=float(np.percentile(us, 99)), max_us=float(us.max()),
                mean_us=float(us.mean()))


def run(rounds, p, shots, results, have_ref, devices):
    HX, HZ = bring_code()
    circuit, per_round = css_memory_circuit(HX, HZ, rounds, p)
    H, L, priors = dem_matrices(circuit)
    Dm, Lm = measurement_maps(circuit)
    meas = circuit.compile_sampler(seed=2612).sample(shots).astype(np.uint8)
    det_check, obs = circuit.compile_m2d_converter().convert(measurements=meas.astype(bool),
                                                             separate_observables=True)
    assert np.array_equal((meas.astype(np.int64) @ Dm.T) % 2, det_check), "D does not match stim"
    assert np.array_equal((meas.astype(np.int64) @ Lm.T) % 2, obs), "L does not match stim"
    rounds_bits = [meas[:, r * per_round:(r + 1) * per_round] for r in range(rounds)]
    final_bits = meas[:, rounds * per_round:]
    print(f"--- Bring's code, {rounds} rounds, p={p}: {H.shape[0]} detectors x "
          f"{H.shape[1]} mechanisms, {Dm.shape[1]} measurements, {shots} shots", flush=True)

    for name, args in CONFIGS:
        custom = dict(args, use_osd=True, osd_method=3, error_rate_vec=priors.tolist())
        entry = stream.decoder_config(0, H, L, Dm, **custom)
        row = dict(rounds=rounds, p=p, config=name, shots=shots, detectors=int(H.shape[0]),
                   mechanisms=int(H.shape[1]), measurements=int(Dm.shape[1]), runs={})
        fails = {}
        impls = [(f"ours {d}", lambda d=d: Ours([entry], d, False)) for d in devices]
        async_device = devices[-1]
        impls.append((f"ours {async_device} async", lambda: Ours([entry], async_device, True)))
        if have_ref:
            impls.append(("reference", lambda: Reference([entry])))
        for label, make in impls:
            impl = make()
            corr, lat = stream_shots(impl, rounds_bits, final_bits, L.shape[0])
            impl.close()
            fail = (corr != obs).any(axis=1)
            fails[label] = fail
            row["runs"][label] = dict(failures=int(fail.sum()), **summary(lat))
        if "reference" in fails:
            mine = fails[f"ours {devices[-1]}"]
            row["only_ours"] = int((mine & ~fails["reference"]).sum())
            row["only_reference"] = int((fails["reference"] & ~mine).sum())
        results["rows"].append(row)
        text = f"  {name:32s}"
        for label, r in row["runs"].items():
            text += (f" | {label}: {r['failures']:4d} fail, median {r['median_us']:7.1f} us, "
                     f"p99 {r['p99_us']:7.1f} us")
        print(text, flush=True)


def main():
    shots = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    out = sys.argv[2] if len(sys.argv) > 2 else None
    try:
        import cudaq_qec  # noqa: F401
        have_ref = True
    except ImportError:
        have_ref = False
    devices = ["cpu"] + (["cuda"] if qldpc.cuda_available() else [])
    results = dict(paper="arXiv:2612.02257", code="Bring [[30,8,3]]", rows=[],
                   devices=devices, reference=have_ref)
    for rounds, p in SETTINGS:
        run(rounds, p, shots, results, have_ref, devices)
        if out:
            with open(out, "w") as f:
                json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
