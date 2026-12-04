"""Tests for streaming decoding. Run: python3 tests/test_stream.py"""

import ctypes
import os
import sys
import threading

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import qldpc  # noqa: E402
from qldpc import stream  # noqa: E402


def random_problem(rng, detectors=40, mechanisms=120, measurements=60, observables=3):
    """A random D (detector <- measurements), H and O, with H column weight 2-3."""
    H = np.zeros((detectors, mechanisms), dtype=np.uint8)
    for j in range(mechanisms):
        H[rng.choice(detectors, size=rng.integers(2, 4), replace=False), j] = 1
    O = (rng.random((observables, mechanisms)) < 0.1).astype(np.uint8)
    D = np.zeros((detectors, measurements), dtype=np.uint8)
    for i in range(detectors):
        D[i, rng.choice(measurements, size=rng.integers(1, 3), replace=False)] = 1
    D[0, measurements - 1] = 1  # the window needs every measurement
    return H, O, D


ARGS = dict(use_osd=True, osd_method=3, osd_order=6, bp_method=1, scale_factor=0.5,
            max_iterations=20, error_rate=0.02)


def expected(H, O, D, records, device):
    """Corrections from the batch decoder applied to each window by hand."""
    dec = qldpc.Decoder(H, error_rate=0.02, bp_method="min_sum", scale_factor=0.5,
                        max_iterations=20, use_osd=True, osd_method="combination_sweep",
                        osd_order=6, device=device)
    det = (records @ D.T) % 2
    err = dec.decode_batch(det).errors
    return (err.astype(np.int64) @ O.T) % 2


def chunks(record, sizes):
    out, start = [], 0
    for s in sizes:
        out.append(record[start:start + s])
        start += s
    return out


def test_matches_batch_decoder(device):
    rng = np.random.default_rng(3)
    H, O, D = random_problem(rng)
    records = (rng.random((200, D.shape[1])) < 0.15).astype(np.uint8)
    want = expected(H, O, D, records, device)
    for async_decode in (False, True):
        stream.configure_decoders([stream.decoder_config(0, H, O, D, **ARGS)], device=device,
                                  async_decode=async_decode)
        assert stream.shape(0) == (D.shape[1], O.shape[0])
        for shot, rec in enumerate(records):
            stream.reset_decoder(0)
            # Uneven pieces, like rounds of different sizes.
            parts = chunks(rec, [7, 13, 1, 20, 19])
            done = [stream.enqueue_syndromes(0, p) for p in parts]
            assert done == [False] * 4 + [True], done
            got = stream.get_corrections(0, O.shape[0])
            assert np.array_equal(got, want[shot].astype(bool)), (async_decode, shot)
    stream.finalize_decoders()


def test_corrections_accumulate_and_reset(device):
    rng = np.random.default_rng(4)
    H, O, D = random_problem(rng)
    records = (rng.random((5, D.shape[1])) < 0.15).astype(np.uint8)
    want = expected(H, O, D, records, device)
    stream.configure_decoders([stream.decoder_config(0, H, O, D, **ARGS)], device=device)
    for r in records:  # five windows without a reset: corrections XOR together
        stream.enqueue_syndromes(0, r)
    assert np.array_equal(stream.get_corrections(0, O.shape[0]),
                          (want.sum(axis=0) % 2).astype(bool))
    # reset=True clears the corrections after reading them.
    stream.get_corrections(0, O.shape[0], reset=True)
    assert not stream.get_corrections(0, O.shape[0]).any()
    # reset_decoder drops a half-filled window.
    stream.enqueue_syndromes(0, records[0][:10])
    stream.reset_decoder(0)
    assert stream.enqueue_syndromes(0, records[1])
    assert np.array_equal(stream.get_corrections(0, O.shape[0]), want[1].astype(bool))
    stream.finalize_decoders()


def test_several_decoders_and_errors(device):
    rng = np.random.default_rng(5)
    problems = [random_problem(rng, detectors=30 + 5 * i, observables=1 + i) for i in range(3)]
    cfgs = [stream.decoder_config(i, *p, **ARGS) for i, p in enumerate(problems)]
    stream.configure_decoders({"decoders": cfgs[::-1]}, device=device)  # order does not matter
    for i, (H, O, D) in enumerate(problems):
        rec = (rng.random(D.shape[1]) < 0.2).astype(np.uint8)
        stream.enqueue_syndromes(i, rec)
        want = expected(H, O, D, rec[None, :], device)[0]
        assert np.array_equal(stream.get_corrections(i, O.shape[0]), want.astype(bool))

    def raises(fn, *a):
        try:
            fn(*a)
        except (RuntimeError, ValueError):
            return
        raise AssertionError(f"{fn.__name__}{a} did not raise")

    raises(stream.get_corrections, 0, 5)          # wrong number of observables
    raises(stream.get_corrections, 7, 1)          # no such decoder
    raises(stream.enqueue_syndromes, 0, np.zeros(1000))  # longer than a window
    stream.enqueue_syndromes(0, np.zeros(50))
    raises(stream.enqueue_syndromes, 0, np.zeros(20))    # overflows the window: ignored
    assert not stream.enqueue_syndromes(0, np.zeros(9))
    assert stream.enqueue_syndromes(0, np.zeros(1))     # 50 + 9 + 1 = 60 completes it
    bad = dict(cfgs[0], id=5)
    raises(stream.configure_decoders, [bad])                      # id out of range
    raises(stream.configure_decoders, [cfgs[0], dict(cfgs[1], id=0)])  # duplicate id
    raises(stream.configure_decoders, [dict(cfgs[0], decoder_custom_args={"bp_method": 5})])
    raises(stream.configure_decoders, [dict(cfgs[0], decoder_custom_args={"bp_method": 3})])  # no gammas
    raises(stream.configure_decoders, [dict(cfgs[0], D_sparse=[])])
    stream.finalize_decoders()


def test_packed_entry_points(device):
    """enqueue_syndromes_ui64 / get_corrections_ui64, as CUDA-Q QEC exports them."""
    rng = np.random.default_rng(6)
    H, O, D = random_problem(rng, measurements=48)
    records = (rng.random((50, 48)) < 0.15).astype(np.uint8)
    want = expected(H, O, D, records, device)
    lib = qldpc._lib
    lib.enqueue_syndromes_ui64.argtypes = [ctypes.c_uint64] * 4
    lib.enqueue_syndromes_ui64.restype = None
    lib.get_corrections_ui64.argtypes = [ctypes.c_uint64] * 3
    lib.get_corrections_ui64.restype = ctypes.c_uint64
    lib.reset_decoder_ui64.argtypes = [ctypes.c_uint64]
    lib.reset_decoder_ui64.restype = None
    stream.configure_decoders([stream.decoder_config(0, H, O, D, **ARGS)], device=device)
    for rec, w in zip(records, want):
        lib.reset_decoder_ui64(0)
        for part in (rec[:16], rec[16:40], rec[40:]):
            word = sum(int(b) << i for i, b in enumerate(part))
            lib.enqueue_syndromes_ui64(0, len(part), word, 0)
        got = lib.get_corrections_ui64(0, O.shape[0], 1)
        assert got == sum(int(b) << i for i, b in enumerate(w)), (got, w)
    stream.finalize_decoders()


def test_yaml_round_trip(device):
    try:
        import yaml
    except ImportError:
        print("     (PyYAML not installed; skipped)")
        return
    rng = np.random.default_rng(7)
    H, O, D = random_problem(rng)
    text = yaml.safe_dump({"decoders": [stream.decoder_config(0, H, O, D, **ARGS)]})
    stream.configure_decoders_from_str(text, device=device)
    rec = (rng.random(D.shape[1]) < 0.2).astype(np.uint8)
    stream.enqueue_syndromes(0, rec)
    want = expected(H, O, D, rec[None, :], device)[0]
    assert np.array_equal(stream.get_corrections(0, O.shape[0]), want.astype(bool))
    stream.finalize_decoders()


def test_relay_streaming(device):
    """Relay-BP through the streaming layer equals the batch decoder."""
    rng = np.random.default_rng(9)
    H, O, D = random_problem(rng)
    args = dict(bp_method=3, composition=1, gamma0=0.1, gamma_dist=[-0.24, 0.66],
                max_iterations=30, error_rate=0.02, deterministic=True,
                srelay_config={"pre_iter": 20, "num_sets": 8, "stopping_criterion": "FirstConv"})
    records = (rng.random((100, D.shape[1])) < 0.15).astype(np.uint8)
    dec = qldpc.Decoder(H, error_rate=0.02, bp_method="min_sum_dmem", composition=1, gamma0=0.1,
                        gamma_dist=[-0.24, 0.66], max_iterations=30, device=device,
                        deterministic=True,
                        srelay_config=args["srelay_config"])
    want = (dec.decode_batch((records @ D.T) % 2).errors.astype(np.int64) @ O.T) % 2
    stream.configure_decoders([stream.decoder_config(0, H, O, D, **args)], device=device)
    for rec, w in zip(records, want):
        stream.reset_decoder(0)
        stream.enqueue_syndromes(0, rec)
        assert np.array_equal(stream.get_corrections(0, O.shape[0]), w.astype(bool))
    stream.finalize_decoders()


def test_concurrent_decoders(device):
    """Each decoder id is driven from its own thread."""
    rng = np.random.default_rng(8)
    problems = [random_problem(rng) for _ in range(4)]
    stream.configure_decoders([stream.decoder_config(i, *p, **ARGS)
                               for i, p in enumerate(problems)], device=device)
    records = [(rng.random((40, p[2].shape[1])) < 0.15).astype(np.uint8) for p in problems]
    wants = [expected(*p, r, device) for p, r in zip(problems, records)]
    failures = []

    def drive(i):
        for rec, w in zip(records[i], wants[i]):
            stream.reset_decoder(i)
            for part in chunks(rec, [30, 30]):
                stream.enqueue_syndromes(i, part)
            if not np.array_equal(stream.get_corrections(i, len(w)), w.astype(bool)):
                failures.append(i)

    threads = [threading.Thread(target=drive, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not failures, failures
    stream.finalize_decoders()


def main():
    devices = ["cpu"] + (["cuda"] if qldpc.cuda_available() else [])
    for name, t in sorted(globals().items()):
        if name.startswith("test_"):
            for device in devices:
                t(device)
                print(f"ok   {name} [{device}]")
    print("all stream tests passed on", ", ".join(devices))


if __name__ == "__main__":
    main()
