# Results and methodology

All comparisons are against `cudaq-qec` 0.6.0 on one NVIDIA A30X GPU, with both decoders given the same shots. The raw numbers behind every table and figure are in [`benchmarks/results/`](../benchmarks/results/).

[← back to the README](../README.md)

## What was tested, and what was not

- **Tested:** both BP methods, OSD-0 and combination-sweep OSD (orders 10 to
  300), on Bring's code [[30,8,3]], surface codes from d = 3 to 31 and the
  [[72,12,6]] and [[144,12,12]] bivariate bicycle codes, under code-capacity
  and circuit-level noise; over 4 million decodes in total, 120,000 shots of
  them streamed through each stack. Exhaustive OSD was compared only on small surface codes.
- **Streaming:** checked against CUDA-Q QEC's own streaming layer, called in
  the same process with the same configuration file. With BP only, the
  corrections agree on every shot.
- **Cross-checked:** on 300 circuit-level shots, Roffe's open-source
  [`ldpc`](https://github.com/quantumgizmos/ldpc) BP+OSD failed on exactly the
  same shots as this library.
- **Not tested:** Quantinuum's circuits themselves (the streaming benchmark
  is a memory experiment on the same code with the same decoder settings),
  their Grace Hopper machine and low-latency link, GPUs other than the A30X,
  codes larger than 1,728 × 67,104, and memory use.
- **Bicycle-code circuits are not the optimised ones.** They use a simple
  sequential schedule, so their absolute error rates are worse than published
  results. They are a fair test of the two decoders, not of the codes.
- **Missing features:** the reference's LLR-history output and OSD
  early-exit option, single-precision (`proc_float="fp32"`) processing, the
  other streaming decoder types (look-up tables, sliding window, TensorRT),
  and use as a `cudaq-qec` plugin.

## Check it yourself

```sh
cmake -S . -B build && cmake --build build -j
python3 tests/test_decoder.py && python3 tests/test_stream.py   # NumPy only; both backends
python3 tests/compare_cudaq.py          # BP/OSD against the reference; needs cudaq-qec and a GPU
python3 tests/compare_cudaq_stream.py   # streaming against CUDA-Q QEC's; also needs stim
python3 benchmarks/realtime.py 500      # quick streaming latency run; needs stim
```

The benchmarks print the reference's results next to ours when `cudaq-qec`
is installed, and ours alone otherwise. [Reproducing](#reproducing) lists the
full commands.

## Streaming latency

![Real-time decoding latency on Bring's code, times faster than NVIDIA's stack](figures/realtime_latency.png)

Bring's code [[30,8,3]] (the {5,5} tiling of a genus-4 surface, built as the
great dodecahedron) in a Z-basis memory experiment simulated with Stim, with
the noise model of the circuit-level runs below. Each shot is streamed as on
hardware: one `enqueue_syndromes` call per round of 24 ancilla measurements,
one for the 30 data measurements, then `get_corrections`. Latency runs from
the last `enqueue_syndromes` call to `get_corrections` returning: forming
detectors, BP+OSD and folding the result into the observables. Both stacks
are driven in-process through `ctypes` with the same buffers, from the same
CUDA-Q QEC configuration file. The rows are the settings in Table VI of the
paper; 5,000 shots each.

Milliseconds, nv-qldpc-open (GPU) / CUDA-Q QEC 0.6, at p = 0.002:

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

At p = 0.001 and 0.004 (3 rounds) every row is also faster, by 1.85–3.7× at
the median and 2.4–4.3× at the 99th percentile; over all 24 rows (120,000
shots) there are 3,398 failures with this library and 3,411 with the
reference. Our CPU backend, async mode and the full results are in
`benchmarks/results/realtime.json`; async mode is within a few
microseconds of the synchronous call on most rows and at most 56 µs (5%)
slower.

Configuration files written by CUDA-Q QEC's `to_yaml_str()` keep only 6
significant digits of each prior. Both stacks read the same file here, so
both decode the same, rounded problem.

## Accuracy

**Circuit-level noise.** Memory experiments simulated with
[Stim](https://github.com/quantumlib/Stim) and decoded on their detector error
models: rotated surface codes at d = 3, 5, 7 (d rounds, Stim's built-in
circuits) and the [[72,12,6]] and [[144,12,12]] bicycle codes (6 and 12
rounds). Both families use the same noise at strength p: depolarizing after
every gate, flips after reset and before measurement, and depolarizing on data
qubits each round. Min-sum BP (scale 0.625, 50 iterations) with OSD.

![Logical error rate under circuit-level noise for both decoders](figures/circuit_level.png)

Failures over the whole run, nv-qldpc-open / reference:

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

Where the two OSDs return different errors, they almost always cost the
same; when they don't, ours is cheaper under the exact weight
`log((1-p)/p)` and the reference's under `-log p`, the score it ranks by.
Neither is consistently luckier.

**Code-capacity noise.** The [[144,12,12]] code under independent Z errors,
200,000 shots per point.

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

The reference's own OSD results vary by a few shots between runs, so
differences of this size are within its run-to-run variation.

## GPU speed

Each decoder runs a fixed number of BP iterations (1, 10, 20, 40) and a line
is fitted to decode time. The slope is GPU work per iteration; the intercept
is fixed per-call cost. Comparing slopes keeps the two Python APIs' different
overheads out of the result.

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

Whole `decode_batch` calls on the circuit-level problems at p = 0.001,
including BP on the GPU, OSD on the CPU and Python conversion.

These timings are from a run made before the latest GPU changes (wider
check groups made batched min-sum on [[72,12,6]]'s error model about 40%
faster since), and other work on the shared machine overlapped its last
[[144,12,12]] rows, which may have slowed the reference there. A clean
re-run is pending; the failure counts above are unaffected.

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

Accuracy, speed and the determinism comparison are in [relay-bp.md](relay-bp.md).

## Reproducing

```sh
python3 benchmarks/realtime.py 5000 benchmarks/results/realtime.json             # needs stim
python3 benchmarks/relay.py 2000 benchmarks/results/relay.json                   # needs stim, cudaq-qec
python3 benchmarks/circuit_level.py 5000 benchmarks/results/circuit_level.json   # needs stim
python3 benchmarks/logical_error_rate.py 200000 cuda benchmarks/results/logical_error_rate.json
python3 benchmarks/speed.py benchmarks/results/speed.json
python3 benchmarks/plot.py      # needs matplotlib; redraws docs/figures/ from the JSON
```

The raw results behind every table and figure are in `benchmarks/results/`.
The machine used is shared; `speed.py` measures our decoder before the
reference's for each setting, because the reference's objects were seen to
slow the next measurement.
