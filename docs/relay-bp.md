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

## Results

Circuit-level noise at p = 0.003, 2,000 shots per row, `cudaq-qec` 0.6 on an
A30X. The codes are Bring's [[30,8,3]] code over 3 rounds (72 detectors, 1,680
error mechanisms) and the [[72,12,6]] bicycle code over 6 rounds (432
detectors, 15,840 mechanisms). Every setting runs 80 iterations of memory BP
before the first leg.

We ran it twice: once against NVIDIA's default mode, and once against its
`repeatable=True` mode, which is the fair comparison for reproducible results.
`repeatable` needs clipping, so in that run both decoders used
`clip_value=200`.

![Relay-BP speed against NVIDIA's](figures/relay.png)

### Speed against NVIDIA's default mode

Decoding one syndrome at a time (median latency):

| Code | Relay-BP setting | Ours | NVIDIA | Ours is |
|---|---|---|---|---|
| Bring [[30,8,3]] | 100 legs, stop after 5 | 214 µs | 181 µs | 1.19× slower |
| Bring [[30,8,3]] | 20 legs, stop after 1 | 82 µs | 88 µs | 1.08× faster |
| [[72,12,6]] | 100 legs, stop after 5 | 3,121 µs | 3,371 µs | 1.08× faster |
| [[72,12,6]] | 20 legs, stop after 1 | 921 µs | 1,075 µs | 1.17× faster |

Decoding a batch of 1,000 (time per syndrome):

| Code | Relay-BP setting | Ours | NVIDIA | Ours is |
|---|---|---|---|---|
| Bring [[30,8,3]] | 100 legs, stop after 5 | 14 µs | 30 µs | 2.09× faster |
| Bring [[30,8,3]] | 20 legs, stop after 1 | 5 µs | 12 µs | 2.47× faster |
| [[72,12,6]] | 100 legs, stop after 5 | 2,070 µs | 1,875 µs | 1.10× slower |
| [[72,12,6]] | 20 legs, stop after 1 | 624 µs | 672 µs | 1.08× faster |

### Speed against NVIDIA's repeatable mode

One syndrome at a time (median latency):

| Code | Relay-BP setting | Ours | NVIDIA | Ours is |
|---|---|---|---|---|
| Bring [[30,8,3]] | 100 legs, stop after 5 | 224 µs | 188 µs | 1.19× slower |
| Bring [[30,8,3]] | 20 legs, stop after 1 | 82 µs | 84 µs | 1.02× faster |
| [[72,12,6]] | 100 legs, stop after 5 | 3,199 µs | 3,570 µs | 1.12× faster |
| [[72,12,6]] | 20 legs, stop after 1 | 944 µs | 1,168 µs | 1.24× faster |

A batch of 1,000 (time per syndrome):

| Code | Relay-BP setting | Ours | NVIDIA | Ours is |
|---|---|---|---|---|
| Bring [[30,8,3]] | 100 legs, stop after 5 | 16 µs | 31 µs | 2.00× faster |
| Bring [[30,8,3]] | 20 legs, stop after 1 | 5 µs | 13 µs | 2.39× faster |
| [[72,12,6]] | 100 legs, stop after 5 | 2,183 µs | 1,961 µs | 1.11× slower |
| [[72,12,6]] | 20 legs, stop after 1 | 615 µs | 821 µs | 1.33× faster |

### Accuracy

Logical failures out of 2,000 shots, and the share of shots where two results
picked different corrections. Against NVIDIA's default mode:

| Code | Relay-BP setting | Our failures | NVIDIA failures (two runs) | NVIDIA run 1 vs run 2 | Ours vs NVIDIA |
|---|---|---|---|---|---|
| Bring [[30,8,3]] | 100 legs, stop after 5 | 81 | 80 and 81 | 0.8% | 1.1% |
| Bring [[30,8,3]] | 20 legs, stop after 1 | 92 | 93 and 92 | 0.4% | 0.7% |
| [[72,12,6]] | 100 legs, stop after 5 | 10 | 9 and 13 | 44.4% | 45.4% |
| [[72,12,6]] | 20 legs, stop after 1 | 20 | 21 and 19 | 37.8% | 38.1% |

Against NVIDIA's repeatable mode:

| Code | Relay-BP setting | Our failures | NVIDIA failures (two runs) | NVIDIA run 1 vs run 2 | Ours vs NVIDIA |
|---|---|---|---|---|---|
| Bring [[30,8,3]] | 100 legs, stop after 5 | 81 | 81 | 0.0% | 1.2% |
| Bring [[30,8,3]] | 20 legs, stop after 1 | 93 | 95 | 0.0% | 0.9% |
| [[72,12,6]] | 100 legs, stop after 5 | 6 | 9 | 0.0% | 45.6% |
| [[72,12,6]] | 20 legs, stop after 1 | 19 | 23 | 0.0% | 38.1% |

In its default mode NVIDIA's decoder disagrees with itself between runs, and
ours disagrees with it about as often. In repeatable mode NVIDIA agrees with
itself every time, but ours still differs on about the same share of shots.
Both are reproducible, but they add numbers in a different order, and memory
BP turns those tiny rounding differences into different (equally valid)
corrections. The failure counts are what matter, and they match.

To check the random strengths, we passed ours to NVIDIA's decoder as
`explicit_gammas`. Its results changed no more than they do between ordinary
reruns. A different seed, by contrast, changes about a fifth of them.
