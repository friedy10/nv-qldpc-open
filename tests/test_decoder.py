"""Self-contained tests. Run: python3 tests/test_decoder.py"""

import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import qldpc  # noqa: E402


def repetition(d):
    H = np.zeros((d - 1, d), dtype=np.uint8)
    for i in range(d - 1):
        H[i, i] = H[i, i + 1] = 1
    return H


def surface_code_hx(d):
    """X checks of the hypergraph product of two repetition codes."""
    h = repetition(d)
    return np.hstack([np.kron(h, np.eye(d, dtype=np.uint8)),
                      np.kron(np.eye(d - 1, dtype=np.uint8), h.T)]).astype(np.uint8)


HAMMING = np.array([[1, 0, 1, 0, 1, 0, 1],
                    [0, 1, 1, 0, 0, 1, 1],
                    [0, 0, 0, 1, 1, 1, 1]], dtype=np.uint8)


def sample(H, p, shots, rng):
    p = np.broadcast_to(p, (H.shape[1],))
    e = (rng.random((shots, H.shape[1])) < p).astype(np.uint8)
    return e, (e @ H.T) % 2


def brute_force_min_cost(H, s, w):
    best = np.inf
    for bits in itertools.product([0, 1], repeat=H.shape[1]):
        e = np.array(bits, dtype=np.uint8)
        if np.array_equal((H @ e) % 2, s):
            best = min(best, float(w @ e))
    return best


def test_converged_means_syndrome_matches(device):
    rng = np.random.default_rng(1)
    H = surface_code_hx(7)
    _, s = sample(H, 0.03, 2000, rng)
    for method in ("sum_product", "min_sum"):
        r = qldpc.Decoder(H, error_rate=0.03, bp_method=method, device=device).decode_batch(s)
        got = (r.errors @ H.T) % 2
        ok = (got == s).all(axis=1)
        assert np.array_equal(ok, r.converged), method
        assert r.converged.mean() > 0.5, (method, r.converged.mean())
        assert (r.iterations[r.converged] <= 30).all() and (r.iterations[~r.converged] == 30).all()


def test_osd_always_satisfies_syndrome(device):
    rng = np.random.default_rng(2)
    H = surface_code_hx(7)
    _, s = sample(H, 0.08, 1500, rng)
    for osd_method, order in (("osd0", 0), ("combination_sweep", 6), ("exhaustive", 6)):
        dec = qldpc.Decoder(H, error_rate=0.08, bp_method="min_sum", max_iterations=10,
                            use_osd=True, osd_method=osd_method, osd_order=order, device=device)
        r = dec.decode_batch(s)
        assert not r.converged.all(), "test needs some BP failures"
        assert np.array_equal((r.errors @ H.T) % 2, s), osd_method


def test_exhaustive_osd_is_optimal(device):
    rng = np.random.default_rng(3)
    cases = [(HAMMING, np.full(7, 0.05))]
    H = (rng.random((5, 11)) < 0.35).astype(np.uint8)
    H[:, 0] |= (H.sum(axis=1) == 0).astype(np.uint8)
    cases.append((H, rng.uniform(0.01, 0.3, size=11)))
    for H, p in cases:
        w = np.log((1 - p) / p)
        _, s = sample(H, p, 40, rng)
        # One BP iteration, so almost everything falls through to OSD.
        dec = qldpc.Decoder(H, error_rate_vec=p, max_iterations=1, use_osd=True,
                            osd_method="exhaustive", osd_order=H.shape[1], device=device)
        r = dec.decode_batch(s)
        assert (~r.converged).sum() >= 5, "test needs BP failures to exercise OSD"
        for i in np.flatnonzero(~r.converged):
            assert np.array_equal((H @ r.errors[i]) % 2, s[i])
            assert abs(float(w @ r.errors[i]) - brute_force_min_cost(H, s[i], w)) < 1e-9


def test_higher_order_never_worse_than_osd0(device):
    rng = np.random.default_rng(4)
    H = surface_code_hx(5)
    p = 0.1
    _, s = sample(H, p, 400, rng)
    kw = dict(error_rate=p, max_iterations=3, use_osd=True, device=device)
    w0 = qldpc.Decoder(H, **kw).decode_batch(s).errors.sum(axis=1)
    for method in ("combination_sweep", "exhaustive"):
        w = qldpc.Decoder(H, osd_method=method, osd_order=8, **kw).decode_batch(s).errors.sum(axis=1)
        assert (w <= w0).all(), method


def test_trivial_and_single_errors(device):
    H = repetition(9)
    dec = qldpc.Decoder(H, error_rate=0.01, bp_method="min_sum", device=device)
    r = dec.decode(np.zeros(8, dtype=np.uint8))
    assert r.converged and not r.errors.any() and r.iterations == 1
    for i in range(9):
        e = np.zeros(9, dtype=np.uint8)
        e[i] = 1
        r = dec.decode((H @ e) % 2)
        assert r.converged and np.array_equal(r.errors, e), i


def test_options(device):
    rng = np.random.default_rng(5)
    H = surface_code_hx(5)
    _, s = sample(H, 0.03, 300, rng)
    base = qldpc.Decoder(H, error_rate=0.03, bp_method="min_sum", device=device).decode_batch(s)
    # Checking every 5 iterations can only report multiples of 5 (or the cap).
    r = qldpc.Decoder(H, error_rate=0.03, bp_method="min_sum", iter_per_check=5,
                      device=device).decode_batch(s)
    assert (r.iterations % 5 == 0).all()
    assert np.array_equal((((r.errors @ H.T) % 2) == s).all(axis=1), r.converged)
    # Adaptive scaling, clipping and per-bit rates all run and stay consistent.
    for kw in (dict(scale_factor=0.0), dict(clip_value=20.0),
               dict(error_rate_vec=np.full(H.shape[1], 0.03))):
        r = qldpc.Decoder(H, error_rate=0.03, bp_method="min_sum", device=device,
                          **kw).decode_batch(s)
        ok = (((r.errors @ H.T) % 2) == s).all(axis=1)
        assert np.array_equal(ok, r.converged), kw
    same = qldpc.Decoder(H, error_rate=0.5, error_rate_vec=np.full(H.shape[1], 0.03),
                         bp_method="min_sum", device=device).decode_batch(s)
    assert np.array_equal(same.errors, base.errors)


def test_bad_arguments(device):
    H = repetition(5)
    for kw in (dict(max_iterations=0), dict(iter_per_check=0), dict(clip_value=-1.0),
               dict(scale_factor=-1.0), dict(osd_order=-1), dict(bp_method="nope"),
               dict(error_rate_vec=[0.1, 0.1]),
               dict(use_osd=True, osd_method="exhaustive", osd_order=40)):
        try:
            qldpc.Decoder(H, device=device, **kw)
        except ValueError:
            continue
        raise AssertionError(f"accepted {kw}")
    dec = qldpc.Decoder(H, device=device)
    try:
        dec.decode(np.zeros(3))
    except ValueError:
        pass
    else:
        raise AssertionError("accepted a wrong-sized syndrome")


def test_cpu_matches_cuda():
    rng = np.random.default_rng(6)
    H = surface_code_hx(9)
    _, s = sample(H, 0.05, 3000, rng)
    for kw in (dict(bp_method="min_sum"), dict(bp_method="min_sum", scale_factor=0.0),
               dict(bp_method="sum_product"),
               dict(bp_method="min_sum", use_osd=True, osd_method="combination_sweep",
                    osd_order=5, max_iterations=8),
               dict(bp_method="min_sum", batch_size=7, iter_per_check=3)):
        a = qldpc.Decoder(H, error_rate=0.05, device="cpu", **kw).decode_batch(s)
        b = qldpc.Decoder(H, error_rate=0.05, device="cuda", **kw).decode_batch(s)
        if kw["bp_method"] == "min_sum":
            assert np.array_equal(a.errors, b.errors), kw
            assert np.array_equal(a.converged, b.converged), kw
            assert np.array_equal(a.iterations, b.iterations), kw
        else:
            # tanh/log differ in the last bits between libm and CUDA.
            assert (a.converged == b.converged).mean() > 0.995, kw
            assert (a.errors == b.errors).all(axis=1).mean() > 0.99, kw


def test_single_matches_batch(device):
    """One-at-a-time decodes (the latency paths) equal batched ones.

    The matrices have wide checks like detector error models; the larger one
    does not fit in shared memory, so on CUDA its single decodes take the
    cooperative multi-SM path.
    """
    rng = np.random.default_rng(11)
    for m, n in ((72, 1700), (300, 8000)):
        H = np.zeros((m, n), dtype=np.uint8)
        for j in range(n):
            H[rng.choice(m, size=3, replace=False), j] = 1
        e, s = sample(H, 0.004, 24, rng)
        for method in ("min_sum", "sum_product", "relay"):
            if method == "relay":
                dec = qldpc.Decoder(H, error_rate=0.004, device=device, **RELAY)
            else:
                dec = qldpc.Decoder(H, error_rate=0.004, bp_method=method, scale_factor=0.5,
                                    max_iterations=40, device=device)
            batch = dec.decode_batch(np.vstack([s] * 4))  # > 64 rows: the batched path
            for i in range(len(s)):
                one = dec.decode(s[i])
                assert np.array_equal(one.errors, batch.errors[i]), (m, method, i)
                assert one.converged == batch.converged[i] and one.iterations == batch.iterations[i]


# deterministic=True so results can be compared exactly (see test_relay_fast_mode).
RELAY = dict(bp_method="min_sum_dmem", composition=1, gamma0=0.1, gamma_dist=[-0.24, 0.66],
             deterministic=True,
             max_iterations=40, srelay_config={"pre_iter": 20, "num_sets": 12,
                                               "stopping_criterion": "NConv", "stop_nconv": 3})


def test_memory_bp_and_relay(device):
    """Converged answers satisfy the syndrome; results are deterministic; relay beats BP."""
    rng = np.random.default_rng(13)
    H = surface_code_hx(9)
    _, s = sample(H, 0.06, 400, rng)
    plain = qldpc.Decoder(H, error_rate=0.06, bp_method="min_sum", max_iterations=40,
                          device=device).decode_batch(s)
    for kw in (RELAY, dict(RELAY, srelay_config={"pre_iter": 0, "num_sets": 5}),
               dict(bp_method="min_sum_mem", gamma0=0.2, max_iterations=60, deterministic=True),
               dict(bp_method="min_sum_dmem", gamma_dist=[0.0, 0.3], max_iterations=60,
                    deterministic=True)):
        a = qldpc.Decoder(H, error_rate=0.06, device=device, **kw).decode_batch(s)
        b = qldpc.Decoder(H, error_rate=0.06, device=device, **kw).decode_batch(s)
        assert np.array_equal(a.errors, b.errors), kw
        ok = ((a.errors @ H.T) % 2 == s).all(axis=1)
        assert np.array_equal(ok, a.converged), kw
    relay = qldpc.Decoder(H, error_rate=0.06, device=device, **RELAY).decode_batch(s)
    assert relay.converged.mean() > plain.converged.mean(), (relay.converged.mean(),
                                                             plain.converged.mean())
    # With OSD every answer satisfies the syndrome.
    r = qldpc.Decoder(H, error_rate=0.06, device=device, use_osd=True,
                      osd_method="combination_sweep", osd_order=6, **RELAY).decode_batch(s)
    assert ((r.errors @ H.T) % 2 == s).all()


def test_relay_gammas_and_explicit(device):
    """explicit_gammas equal to the generated rows give the same decoder."""
    rng = np.random.default_rng(14)
    H = surface_code_hx(7)
    _, s = sample(H, 0.06, 200, rng)
    rows = qldpc.relay_gammas(42, [-0.24, 0.66], 12 * H.shape[1]).reshape(12, -1)
    a = qldpc.Decoder(H, error_rate=0.06, device=device, **RELAY).decode_batch(s)
    kw = dict(RELAY)
    kw.pop("gamma_dist")
    b = qldpc.Decoder(H, error_rate=0.06, device=device, explicit_gammas=rows, **kw).decode_batch(s)
    assert np.array_equal(a.errors, b.errors) and np.array_equal(a.iterations, b.iterations)


def test_relay_fast_mode(device):
    """The default GPU mode (atomic totals) converges as well; answers satisfy the syndrome."""
    rng = np.random.default_rng(16)
    H = surface_code_hx(9)
    _, s = sample(H, 0.06, 400, rng)
    kw = dict(RELAY, deterministic=False)
    fast = qldpc.Decoder(H, error_rate=0.06, device=device, **kw).decode_batch(s)
    exact = qldpc.Decoder(H, error_rate=0.06, device=device, **RELAY).decode_batch(s)
    ok = ((fast.errors @ H.T) % 2 == s).all(axis=1)
    assert np.array_equal(ok, fast.converged)
    assert abs(fast.converged.mean() - exact.converged.mean()) < 0.03
    # Only the last bits of the totals differ, so most answers are the same.
    assert (fast.errors == exact.errors).all(axis=1).mean() > 0.8


def test_relay_cpu_matches_cuda():
    rng = np.random.default_rng(15)
    for H in (surface_code_hx(9), np.vstack([surface_code_hx(5)] * 1)):
        _, s = sample(H, 0.07, 300, rng)
        a = qldpc.Decoder(H, error_rate=0.07, device="cpu", **RELAY).decode_batch(s)
        b = qldpc.Decoder(H, error_rate=0.07, device="cuda", **RELAY).decode_batch(s)
        assert np.array_equal(a.errors, b.errors)
        assert np.array_equal(a.converged, b.converged) and np.array_equal(a.iterations, b.iterations)


def main():
    devices = ["cpu"] + (["cuda"] if qldpc.cuda_available() else [])
    if "cuda" in devices:
        print("GPU path:", os.environ.get("QLDPC_GPU_PATH", "default"))
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        if t in (test_cpu_matches_cuda, test_relay_cpu_matches_cuda):
            if "cuda" not in devices:
                print(f"SKIP {t.__name__} (no CUDA)")
                continue
            t()
            print(f"ok   {t.__name__}")
            continue
        for device in devices:
            t(device)
            print(f"ok   {t.__name__} [{device}]")
    print("all tests passed on", ", ".join(devices))


if __name__ == "__main__":
    main()
