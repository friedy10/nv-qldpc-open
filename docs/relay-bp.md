# Memory BP and Relay-BP

[← Back to the README](../README.md)

Relay-BP ([Müller et al., arXiv:2506.01779](https://arxiv.org/abs/2506.01779))
is a version of BP that converges much more often on hard problems. It works
in stages. First it runs memory BP, where each variable keeps part of its
previous belief, for `pre_iter` iterations. Then it runs up to `num_sets`
"legs". Each leg starts from where the last one ended, but with a different,
random memory strength for each variable. Out of all the legs that converge,
it keeps the most likely answer.

The options are the same as `nv-qldpc-decoder`'s.

## Example

```python
decoder = qldpc.Decoder(H, error_rate_vec=priors,
                        bp_method="min_sum_dmem", composition=1,
                        gamma0=0.125, gamma_dist=[-0.24, 0.66],
                        scale_factor=0.0, max_iterations=60, device="cuda",
                        srelay_config={"pre_iter": 80, "num_sets": 100,
                                       "stopping_criterion": "NConv", "stop_nconv": 5})
```

`stopping_criterion` can be `"FirstConv"` (stop at the first leg that
converges), `"NConv"` (stop after `stop_nconv` legs converge) or `"All"`.

For plain memory BP without the legs, use `bp_method="min_sum_mem"` (the same
memory strength `gamma0` everywhere) or `"min_sum_dmem"` with `composition=0`
(a different strength per variable).

## Memory strengths

The per-variable strengths are drawn at random from the range in
`gamma_dist`, using `std::mt19937_64` seeded with `bp_seed` (42 by default).
The same seed gives the same strengths as `nv-qldpc-decoder`. You can also set
them yourself with `explicit_gammas`, and `qldpc.relay_gammas(seed,
gamma_dist, count)` shows you the ones that would be drawn.

## Same answer every run

By default, NVIDIA's Relay-BP doesn't give the same result twice. Run it twice
on the same shots and it decodes anywhere from under 1% to about 45% of them
differently. Most of those are different but equally likely errors, so the
failure count barely changes, but you can't reproduce a result exactly.
NVIDIA's decoder has a `repeatable=True` option for this. It needs a non-zero
`clip_value`, and NVIDIA's documentation says it runs about 5–10% slower.

This library adds up each variable's messages in a fixed order, so you get the
same answer every time with no extra settings, and the CPU and GPU give
identical results. `repeatable` is accepted in configurations for
compatibility; it doesn't change anything here. `deterministic=False` sums with
floating-point atomics instead. It isn't reproducible, and on the A30 it was
also slower, so it's off by default.

The comparisons below were made against NVIDIA's default mode, so its results
vary from run to run and we can't compare shot by shot. Instead we checked
that ours disagrees with a NVIDIA run about as often as two NVIDIA runs
disagree with each other, and that the failure counts match.

## Results

Circuit-level noise at p = 0.003, 2,000 shots, against `cudaq-qec` 0.6.

![Relay-BP speed against NVIDIA's](figures/relay.png)

| Code (detectors × errors) | Settings | Failures: ours / NVIDIA (two runs) | Shots decoded differently: NVIDIA vs NVIDIA / ours vs NVIDIA | One syndrome, median µs: ours / NVIDIA | Batch of 1,000, ms per shot: ours / NVIDIA |
|---|---|---|---|---|---|
| Bring [[30,8,3]], 3 rounds (72 × 1680) | pre 80, 100 legs, stop at 5 | 81 / 80, 81 | 0.8% / 1.1% | 214 / 181 | 0.014 / 0.030 |
| Bring [[30,8,3]], 3 rounds (72 × 1680) | pre 80, 20 legs, first | 92 / 93, 92 | 0.4% / 0.7% | 82 / 88 | 0.005 / 0.012 |
| BB [[72,12,6]], 6 rounds (432 × 15840) | pre 80, 100 legs, stop at 5 | 10 / 9, 13 | 44.4% / 45.4% | 3121 / 3371 | 2.070 / 1.875 |
| BB [[72,12,6]], 6 rounds (432 × 15840) | pre 80, 20 legs, first | 20 / 21, 19 | 37.8% / 38.1% | 921 / 1075 | 0.624 / 0.672 |

To check the random strengths, we passed ours to NVIDIA's decoder as
`explicit_gammas`. Its results changed no more than they do between ordinary
reruns. A different seed, by contrast, changes about a fifth of them.
