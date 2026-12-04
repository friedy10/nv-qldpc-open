# Results

[← Back to the README](../README.md)

Everything here compares this library with NVIDIA's `nv-qldpc-decoder` from
`cudaq-qec` 0.6.0, on one NVIDIA A30X. Both decoders always get the same shots.
NVIDIA's decoder ran in its default mode (`repeatable` off), which is its
faster mode; with `repeatable=True` its documentation says it runs about
5–10% slower.
The raw numbers behind every table and chart are in
[`benchmarks/results/`](../benchmarks/results/), and the commands to rerun
them are at the [end of this page](#reproducing).

## Real-time decoding

![Real-time decoding latency on Bring's code, times faster than NVIDIA's stack](figures/realtime_latency.png)

This test uses Bring's code [[30,8,3]], the code from Quantinuum's Helios
experiment. We simulate a memory experiment in Stim and stream each shot the
way real hardware would: one `enqueue_syndromes` call per round of 24 ancilla
measurements, one for the 30 data qubits, then `get_corrections`. Latency is
the time from the last measurement arriving to the correction coming back.

Both libraries run in the same process, read the same config file and get the
same shots. Each row is one of the decoder settings Quantinuum used (Table VI
of their paper), with 5,000 shots each.

Times in milliseconds at p = 0.002, ours / NVIDIA's:

| Rounds (detectors × mechanisms) | BP+OSD settings | Median | 99th percentile | Failures |
|---|---|---|---|---|
| 3 (72 × 1680) | sum-product, 100 it, OSD-CS 50 | 0.0569 / 0.112 | 2.06 / 5 | 86 / 87 |
| 3 (72 × 1680) | min-sum 0.2, 50 it, OSD-CS 50 | 0.787 / 2.45 | 0.832 / 2.59 | 74 / 75 |
| 3 (72 × 1680) | min-sum 0.2, 25 it, OSD-CS 50 | 0.517 / 1.42 | 0.56 / 1.56 | 74 / 75 |
| 3 (72 × 1680) | min-sum 0.5, 100 it, OSD-CS 10 | 0.0561 / 0.145 | 1.34 / 4.59 | 72 / 72 |
| 3 (72 × 1680) | min-sum 0.5, 49 it, OSD-CS 10 | 0.0564 / 0.145 | 0.809 / 2.47 | 64 / 64 |
| 3 (72 × 1680) | min-sum 0.5, 49 it, OSD-CS 300 | 0.0562 / 0.152 | 1.4 / 5.69 | 62 / 62 |
| 9 (216 × 6234) | sum-product, 100 it, OSD-CS 50 | 0.11 / 0.554 | 3.25 / 17.6 | 205 / 205 |
| 9 (216 × 6234) | min-sum 0.2, 50 it, OSD-CS 50 | 1.94 / 9.02 | 2 / 9.58 | 168 / 169 |
| 9 (216 × 6234) | min-sum 0.2, 25 it, OSD-CS 50 | 1.57 / 5.35 | 1.69 / 5.92 | 168 / 170 |
| 9 (216 × 6234) | min-sum 0.5, 100 it, OSD-CS 10 | 2.78 / 16.3 | 2.89 / 17 | 179 / 180 |
| 9 (216 × 6234) | min-sum 0.5, 49 it, OSD-CS 10 | 1.91 / 8.85 | 2.02 / 9.32 | 155 / 154 |
| 9 (216 × 6234) | min-sum 0.5, 49 it, OSD-CS 300 | 2.32 / 10.9 | 2.67 / 13.7 | 149 / 147 |

At p = 0.001 and 0.004 we're also faster in every row: 1.85–3.7× at the
median and 2.4–4.3× at the 99th percentile. Across all 24 rows (120,000 shots)
there were 3,398 logical failures with this library and 3,411 with NVIDIA's.

The async mode is within a few microseconds of the normal mode in most rows,
and at most 56 µs (5%) slower. Our CPU results are in
`benchmarks/results/realtime.json` too.

One thing to know if you use CUDA-Q QEC's config files: its YAML writer only
keeps 6 significant digits of each error probability. In these tests both
libraries read the same file, so they decode the same (rounded) problem.

## Accuracy

### Circuit-level noise

We simulated memory experiments in [Stim](https://github.com/quantumlib/Stim)
and decoded their detector error models: rotated surface codes at distance 3,
5 and 7 (with d rounds), and the [[72,12,6]] and [[144,12,12]] bicycle codes
(6 and 12 rounds). The noise is the same for all of them: depolarizing noise
after every gate and on the data qubits at the start of each round, and bit
flips after resets and before measurements. The
decoder is min-sum BP (scale 0.625, 50 iterations) followed by OSD.

![Logical error rate under circuit-level noise for both decoders](figures/circuit_level.png)

Logical failures, ours / NVIDIA's:

| Code | Shots | OSD | p = 0.0005 | p = 0.001 | p = 0.002 | p = 0.003 |
|---|---|---|---|---|---|---|
| surface d=3 | 50,000 | OSD-0 | 47 / 47 | 130 / 130 | 200 / 200 | 341 / 341 |
| surface d=3 | 50,000 | CS(10) | 30 / 30 | 103 / 103 | 148 / 147 | 249 / 248 |
| surface d=5 | 50,000 | OSD-0 | 2 / 2 | 14 / 14 | 67 / 67 | 234 / 233 |
| surface d=5 | 50,000 | CS(10) | 0 / 0 | 6 / 6 | 25 / 25 | 114 / 114 |
| surface d=7 | 50,000 | OSD-0 | 1 / 1 | 1 / 1 | 27 / 27 | 105 / 104 |
| surface d=7 | 50,000 | CS(10) | 0 / 0 | 0 / 0 | 11 / 11 | 45 / 45 |
| [[72,12,6]] | 20,000 | OSD-0 | 54 / 54 | 269 / 269 | 1691 / 1691 | 4539 / 4539 |
| [[72,12,6]] | 20,000 | CS(10) | 17 / 17 | 115 / 117 | 928 / 931 | 3015 / 3015 |
| [[144,12,12]] | 5,000 | OSD-0 | 0 / 0 | 10 / 10 | 152 / 152 | 1060 / 1060 |
| [[144,12,12]] | 5,000 | CS(10) | 0 / 0 | 2 / 2 | 57 / 57 | 647 / 648 |

When the two OSD steps pick different errors, those errors almost always have
the same weight, and neither decoder comes out ahead overall.

The bicycle-code circuits use a simple measurement schedule, not the
optimised one from the literature, so their error rates are worse than
published numbers. That doesn't matter for comparing two decoders on the same
circuits.

### Code-capacity noise

The [[144,12,12]] code with independent Z errors, 200,000 shots per point.

![Logical error rate of the [[144,12,12]] code for both decoders](figures/logical_error_rate.png)

| p | Decoder | nv-qldpc-open | Reference | Shots only one failed (open / reference) |
|---|---|---|---|---|
| 0.04 | BP only | 6.62% | 6.62% | 0 / 0 |
| 0.04 | BP + OSD-0 | 2.73% | 2.73% | 0 / 0 |
| 0.04 | BP + OSD-CS(10) | 1.07% | 1.07% | 2 / 3 |
| 0.06 | BP only | 25.61% | 25.61% | 0 / 0 |
| 0.06 | BP + OSD-0 | 12.97% | 12.97% | 0 / 0 |
| 0.06 | BP + OSD-CS(10) | 8.13% | 8.13% | 3 / 3 |
| 0.08 | BP only | 55.53% | 55.53% | 0 / 0 |
| 0.08 | BP + OSD-0 | 37.10% | 37.10% | 0 / 0 |
| 0.08 | BP + OSD-CS(10) | 28.56% | 28.55% | 6 / 2 |
| 0.10 | BP only | 80.37% | 80.37% | 0 / 0 |
| 0.10 | BP + OSD-0 | 65.40% | 65.40% | 0 / 0 |
| 0.10 | BP + OSD-CS(10) | 56.92% | 56.92% | 5 / 13 |

NVIDIA's OSD results themselves vary by a few shots between runs, so
differences this small are within its own run-to-run variation.

## GPU speed

To measure the GPU work alone, we run each decoder for a fixed number of BP
iterations (1, 10, 20 and 40), and fit a line through the times. The slope is
the cost of one iteration; the intercept is the fixed overhead of each call.
Comparing slopes means the two libraries' different Python overheads don't
affect the result.

![GPU time per BP iteration for a batch of 10,000 syndromes](figures/speed_batch.png)

![GPU time per BP iteration when decoding one syndrome at a time](figures/speed_single.png)

| Code (checks × bits) | BP | Batch of 10,000: ms/iteration (open / ref) | One syndrome: µs/iteration (open / ref) | One syndrome: fixed µs/call (open / ref) |
|---|---|---|---|---|
| [[144,12,12]] (72 × 144) | min-sum | 0.09 / 1.96 | 1.9 / 6.3 | 46 / 42 |
| [[144,12,12]] (72 × 144) | sum-product | 0.23 / 2.10 | 7.2 / 6.4 | 52 / 41 |
| surface d=21 (420 × 841) | min-sum | 0.60 / 9.10 | 3.4 / 14.3 | 47 / 55 |
| surface d=21 (420 × 841) | sum-product | 1.96 / 9.82 | 10.9 / 13.6 | 46 / 56 |
| surface d=31 (930 × 1861) | min-sum | 1.12 / 19.54 | 6.3 / 24.6 | 51 / 75 |
| surface d=31 (930 × 1861) | sum-product | 3.47 / 20.95 | 19.3 / 22.6 | 50 / 76 |

## End-to-end speed

These are whole `decode_batch` calls on the circuit-level problems at
p = 0.001, including BP on the GPU, OSD on the CPU and the Python overhead.

These numbers are a bit out of date. They were measured before the latest GPU
changes, which made batched min-sum on the [[72,12,6]] problem about 40%
faster. Other work on the shared machine also overlapped the last
[[144,12,12]] rows and may have slowed NVIDIA's decoder there. A clean rerun is
still to do. The failure counts above aren't affected.

![Decode time per shot under circuit-level noise](figures/circuit_level_time.png)

| Code | OSD | ms per shot (open / ref) | Speed-up |
|---|---|---|---|
| surface d=3 | OSD-0 | 0.00219 / 0.0229 | 10.5× |
| surface d=3 | CS(10) | 0.00211 / 0.024 | 11.4× |
| surface d=5 | OSD-0 | 0.0315 / 0.172 | 5.5× |
| surface d=5 | CS(10) | 0.0349 / 0.173 | 5.0× |
| surface d=7 | OSD-0 | 0.118 / 0.6 | 5.1× |
| surface d=7 | CS(10) | 0.134 / 0.61 | 4.5× |
| [[72,12,6]] | OSD-0 | 0.793 / 2.06 | 2.6× |
| [[72,12,6]] | CS(10) | 0.787 / 1.97 | 2.5× |
| [[144,12,12]] | OSD-0 | 7.43 / 11.2 | 1.5× |
| [[144,12,12]] | CS(10) | 7.91 / 13.7 | 1.7× |

## Relay-BP

See [relay-bp.md](relay-bp.md).

## What was and wasn't tested

Tested:

- Sum-product and min-sum BP, OSD-0 and combination-sweep OSD (orders 10 to
  300), memory BP and Relay-BP.
- Bring's code, surface codes from distance 3 to 31, and the [[72,12,6]] and
  [[144,12,12]] bicycle codes, under both code-capacity and circuit-level
  noise. Over 4 million decodes in total.
- Exhaustive OSD, but only on small surface codes.
- The streaming interface against CUDA-Q QEC's own. With plain BP, the
  corrections match on every shot.
- A cross-check against Joschka Roffe's
  [`ldpc`](https://github.com/quantumgizmos/ldpc) library: on 300 circuit-level
  shots, both failed on exactly the same shots.

Not tested:

- Quantinuum's actual circuits, their Grace Hopper hardware, or their
  low-latency link.
- Any GPU other than the A30X.
- Codes larger than 1,728 × 67,104.
- Memory use.

Not implemented: NVIDIA's LLR-history output and OSD early-exit option,
single-precision mode, the other streaming decoder types (lookup table,
sliding window, TensorRT), and use as a `cudaq-qec` plugin.

## Reproducing

```sh
python3 tests/test_decoder.py            # NumPy only; tests CPU and GPU
python3 tests/test_stream.py
python3 tests/compare_cudaq.py           # needs cudaq-qec and a GPU
python3 tests/compare_cudaq_stream.py    # also needs stim

python3 benchmarks/realtime.py 5000 benchmarks/results/realtime.json
python3 benchmarks/relay.py 2000 benchmarks/results/relay.json
python3 benchmarks/relay.py --repeatable 2000 benchmarks/results/relay_repeatable.json
python3 benchmarks/circuit_level.py 5000 benchmarks/results/circuit_level.json
python3 benchmarks/logical_error_rate.py 200000 cuda benchmarks/results/logical_error_rate.json
python3 benchmarks/speed.py benchmarks/results/speed.json
python3 benchmarks/plot.py               # redraws the charts from the JSON files
```

Most benchmarks need Stim. When `cudaq-qec` is installed they print NVIDIA's
results next to ours; otherwise just ours.

The test machine was shared, so `speed.py` measures our decoder first and
NVIDIA's second for each setting. Leftover objects from NVIDIA's decoder were
seen to slow down whatever ran next.
