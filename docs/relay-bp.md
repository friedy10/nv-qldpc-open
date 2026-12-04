# Memory BP and Relay-BP

Relay-BP with the parameters and behaviour of `nv-qldpc-decoder` 0.6, but reproducible.

[← back to the README](../README.md)

`bp_method="min_sum_dmem", composition=1` is Relay-BP (Müller et al.,
[arXiv:2506.01779](https://arxiv.org/abs/2506.01779)), with the parameters of
CUDA-Q QEC's `nv-qldpc-decoder`: memory BP with a uniform `gamma0` for
`pre_iter` iterations, then up to `num_sets` legs that each start from the
previous leg's marginals with their own per-variable memory strengths, keeping
the lowest-weight converged solution.

```python
decoder = qldpc.Decoder(H, error_rate_vec=priors, bp_method="min_sum_dmem", composition=1,
                        gamma0=0.125, gamma_dist=[-0.24, 0.66], scale_factor=0.0,
                        max_iterations=60, device="cuda",
                        srelay_config={"pre_iter": 80, "num_sets": 100,
                                       "stopping_criterion": "NConv", "stop_nconv": 5})
```

`bp_method="min_sum_mem"` (uniform `gamma0`) and `"min_sum_dmem"` with
`composition=0` are plain memory BP. The per-variable strengths are drawn
from `gamma_dist` with `std::mt19937_64` seeded with `bp_seed` (default 42),
and the same seed gives the same strengths as `nv-qldpc-decoder`; `explicit_gammas` sets them directly and
`qldpc.relay_gammas(seed, gamma_dist, count)` returns the generated ones.

**It is deterministic; the reference is not.** Run twice on the same shots,
the reference's Relay-BP gives different answers: two runs on the same shots decode under 1% to about 45% of them
differently (mostly equally likely errors, so failure counts hardly move).
It can't be matched shot for shot, so it was compared against its own
variation instead: on the same shots, this library differs from a reference
run about as often as two reference runs differ from each other, at the same
logical error rate.

Here each variable's total is summed in a fixed order, so results are
reproducible and the CPU and GPU backends agree exactly. `deterministic=False`
accumulates the totals with floating-point atomics instead (not
reproducible); on the A30 it measured slower, so it is off by default.

![Relay-BP speed against NVIDIA's](figures/relay.png)

Circuit-level noise at p = 0.003, 2,000 shots, against `cudaq-qec` 0.6:

| Code (detectors × mechanisms) | Settings | Failures (open / ref, ref) | Shots differing: ref vs ref / ours vs ref | One syndrome, median µs (open / ref) | Batch of 1,000, ms per shot (open / ref) |
|---|---|---|---|---|---|
| Bring [[30,8,3]], 3 rounds (72 × 1680) | pre 80, 100 legs, stop at 5 | 81 / 80, 81 | 0.8% / 1.1% | 214 / 181 | 0.014 / 0.030 |
| Bring [[30,8,3]], 3 rounds (72 × 1680) | pre 80, 20 legs, first | 92 / 93, 92 | 0.4% / 0.7% | 82 / 88 | 0.005 / 0.012 |
| BB [[72,12,6]], 6 rounds (432 × 15840) | pre 80, 100 legs, stop at 5 | 10 / 9, 13 | 44.4% / 45.4% | 3121 / 3371 | 2.070 / 1.875 |
| BB [[72,12,6]], 6 rounds (432 × 15840) | pre 80, 20 legs, first | 20 / 21, 19 | 37.8% / 38.1% | 921 / 1075 | 0.624 / 0.672 |

Feeding the reference our generated strengths as `explicit_gammas` changes
its results no more than rerunning it does, while a different seed changes
about a fifth of them, which is how the generator was confirmed.
