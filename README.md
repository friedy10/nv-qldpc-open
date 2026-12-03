# nv-qldpc-open

An open-source BP+OSD decoder for quantum LDPC codes, with a CPU backend and
a batched CUDA backend. It is an independent implementation, containing no
NVIDIA code, of the behaviour of the closed-source `nv-qldpc-decoder` plugin
in NVIDIA's `cudaq-qec`. C++17 core, C API, and a NumPy Python wrapper.

## Results at a glance

All comparisons are against `nv-qldpc-decoder` from `cudaq-qec` 0.4.0.post1,
on one NVIDIA A30X GPU, with both decoders given the same shots.

| Question | Answer | Evidence |
|---|---|---|
| Same answers? | **BP: yes, shot for shot.** BP+OSD: same failure counts to within a few shots; in the circuit-level runs 23 of 1.4 million decodes differ, 12 against us and 11 against the reference. | [Accuracy](#accuracy) |
| Faster on the GPU? | **Batched: 3.2–5.5× less GPU time per BP iteration.** One syndrome at a time: min-sum 2.2–2.4× less, sum-product 1.2–1.3× *more*. | [GPU speed](#gpu-speed) |
| Faster end to end? | **1.2–16× on circuit-level problems at p = 0.001**, including OSD and Python overhead. | [End-to-end speed](#end-to-end-speed) |
| Where is it worse? | Single-syndrome sum-product (above), and up to 18% slower on the largest code with combination-sweep OSD at high noise, because OSD runs on the CPU. | [End-to-end speed](#end-to-end-speed) |

![Logical error rate under circuit-level noise for both decoders](docs/figures/circuit_level.png)

### What was tested, and what was not

- **Tested:** two BP methods, OSD-0 and combination-sweep OSD, on surface
  codes from d = 3 to 31 and the [[72,12,6]] and [[144,12,12]] bivariate
  bicycle codes, under code-capacity and circuit-level noise, about 3.8
  million decodes in total. Exhaustive OSD was compared only on small
  surface codes.
- **Cross-checked:** on 300 circuit-level shots, Roffe's open-source
  [`ldpc`](https://github.com/quantumgizmos/ldpc) BP+OSD failed on exactly the
  same shots as this library.
- **Not tested:** GPUs other than the A30X, codes larger than
  1,728 × 67,104, memory use, and comparison with newer decoders (BP+LSD,
  Relay-BP).
- **Bicycle-code circuits are not the optimised ones.** They use a simple
  sequential schedule, so their absolute error rates are worse than published
  results. They are a fair test of the two decoders, not of the codes.
- **Missing features:** the reference's LLR-history output, its OSD early-exit
  option, async decoding, and use as a `cudaq-qec` plugin.

### Check it yourself

```sh
cmake -S . -B build && cmake --build build -j && python3 tests/test_decoder.py
python3 tests/compare_cudaq.py                 # agreement with the reference; needs cudaq-qec and a GPU
python3 benchmarks/circuit_level.py 500        # quick circuit-level run; needs stim
```

`tests/test_decoder.py` needs only NumPy and covers both backends, including
exhaustive OSD against brute force. `compare_cudaq.py` needs `cudaq-qec`;
`circuit_level.py` prints the reference's results next to ours when
`cudaq-qec` is installed, and ours alone otherwise.
[Reproducing](#reproducing) lists the full benchmark commands.

## Quick start

Requirements: CMake 3.18+, a C++17 compiler, Python 3 with NumPy, and
optionally the CUDA toolkit (picked up when `nvcc` is on `PATH`).

```sh
cmake -S . -B build            # -DQLDPC_CUDA=ON to require CUDA, OFF to skip it
cmake --build build -j
```

The library is written to `python/qldpc/`. Add `python/` to `PYTHONPATH`, then:

```python
import numpy as np
import qldpc

# Parity-check matrix of the 5-bit repetition code.
H = np.array([[1, 1, 0, 0, 0],
              [0, 1, 1, 0, 0],
              [0, 0, 1, 1, 0],
              [0, 0, 0, 1, 1]], dtype=np.uint8)

decoder = qldpc.Decoder(H, error_rate=0.05, bp_method="min_sum", use_osd=True,
                        device="cuda" if qldpc.cuda_available() else "cpu")

syndrome = (H @ np.array([0, 0, 1, 0, 0])) % 2
result = decoder.decode(syndrome)
print(result.errors)      # [0 0 1 0 0]
print(result.converged)   # True: BP alone reproduced the syndrome
```

`decode` takes one syndrome; `decode_batch` takes a `(batch, m)` array. Both
return `DecodeResult(errors, converged, iterations)`. More in
[Examples](#examples).

## Evidence

### Accuracy

**Circuit-level noise.** Memory experiments simulated with
[Stim](https://github.com/quantumlib/Stim) and decoded on their detector error
models: rotated surface codes at d = 3, 5, 7 (d rounds, Stim's built-in
circuits) and the [[72,12,6]] and [[144,12,12]] bicycle codes (6 and 12
rounds). Both families use the same noise at strength p: depolarizing after
every gate, flips after reset and before measurement, and depolarizing on data
qubits each round. Min-sum BP (scale 0.625, 50 iterations) with OSD.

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
| [[72,12,6]] | 20,000 | CS(10) | 17 / 17 | 115 / 116 | 928 / 931 | 3015 / 3014 |
| [[144,12,12]] | 5,000 | OSD-0 | 0 / 0 | 10 / 10 | 152 / 152 | 1060 / 1060 |
| [[144,12,12]] | 5,000 | CS(10) | 0 / 0 | 2 / 2 | 57 / 57 | 647 / 647 |

On the surface codes, all 4 one-sided failures are ours. A likely cause, not
yet tested, is OSD scoring: this library ranks candidates by log((1-p)/p) and
the reference by -log p, which can break near-ties differently when priors
are uneven, as they are in circuit-level error models.

**Code-capacity noise.** The [[144,12,12]] code under independent Z errors,
200,000 shots per point.

![Logical error rate of the [[144,12,12]] code for both decoders](docs/figures/logical_error_rate.png)

| p | Decoder | nv-qldpc-open | Reference | Shots only one failed (open / reference) |
|---|---|---|---|---|
| 0.04 | BP only | 6.62% | 6.62% | 0 / 0 |
| 0.04 | BP + OSD-0 | 2.73% | 2.73% | 0 / 1 |
| 0.04 | BP + OSD-CS(10) | 1.07% | 1.07% | 3 / 3 |
| 0.06 | BP only | 25.61% | 25.61% | 0 / 0 |
| 0.06 | BP + OSD-0 | 12.97% | 12.97% | 0 / 0 |
| 0.06 | BP + OSD-CS(10) | 8.13% | 8.13% | 3 / 2 |
| 0.08 | BP only | 55.53% | 55.53% | 0 / 0 |
| 0.08 | BP + OSD-0 | 37.10% | 37.10% | 0 / 0 |
| 0.08 | BP + OSD-CS(10) | 28.56% | 28.55% | 7 / 2 |
| 0.10 | BP only | 80.37% | 80.37% | 0 / 0 |
| 0.10 | BP + OSD-0 | 65.40% | 65.40% | 0 / 0 |
| 0.10 | BP + OSD-CS(10) | 56.92% | 56.92% | 6 / 13 |

The reference's own OSD results vary by a few shots between runs, so
differences of this size are within its run-to-run variation.

### GPU speed

Each decoder runs a fixed number of BP iterations (1, 10, 20, 40) and a line
is fitted to decode time. The slope is GPU work per iteration; the intercept
is fixed per-call cost. Comparing slopes keeps the two Python APIs' different
overheads out of the result.

![GPU time per BP iteration for a batch of 10,000 syndromes](docs/figures/speed_batch.png)

![GPU time per BP iteration when decoding one syndrome at a time](docs/figures/speed_single.png)

| Code (checks × bits) | BP | Batch of 10,000: ms/iteration (open / ref) | One syndrome: µs/iteration (open / ref) | One syndrome: fixed µs/call (open / ref) |
|---|---|---|---|---|
| [[144,12,12]] (72 × 144) | min-sum | 0.38 / 1.68 | 2.4 / 5.4 | 51 / 50 |
| [[144,12,12]] (72 × 144) | sum-product | 0.58 / 1.83 | 6.8 / 5.2 | 62 / 50 |
| surface d=21 (420 × 841) | min-sum | 1.42 / 7.84 | 4.6 / 11.2 | 51 / 65 |
| surface d=21 (420 × 841) | sum-product | 2.13 / 9.00 | 11.5 / 9.5 | 53 / 65 |
| surface d=31 (930 × 1861) | min-sum | 3.29 / 16.29 | 9.6 / 20.8 | 56 / 85 |
| surface d=31 (930 × 1861) | sum-product | 4.81 / 19.44 | 21.3 / 16.7 | 55 / 86 |

### End-to-end speed

Whole `decode_batch` calls on the circuit-level problems at p = 0.001,
including BP on the GPU, OSD on the CPU and Python conversion.

![Decode time per shot under circuit-level noise](docs/figures/circuit_level_time.png)

| Code | OSD | ms per shot (open / ref) | Speed-up |
|---|---|---|---|
| surface d=3 | OSD-0 | 0.00207 / 0.0217 | 10.5× |
| surface d=3 | CS(10) | 0.00136 / 0.0216 | 15.9× |
| surface d=5 | OSD-0 | 0.016 / 0.138 | 8.6× |
| surface d=5 | CS(10) | 0.0261 / 0.137 | 5.3× |
| surface d=7 | OSD-0 | 0.118 / 0.508 | 4.3× |
| surface d=7 | CS(10) | 0.156 / 0.534 | 3.4× |
| [[72,12,6]] | OSD-0 | 0.924 / 1.84 | 2.0× |
| [[72,12,6]] | CS(10) | 1.02 / 1.88 | 1.8× |
| [[144,12,12]] | OSD-0 | 7.68 / 16 | 2.1× |
| [[144,12,12]] | CS(10) | 15.1 / 18.3 | 1.2× |

At p = 0.002 and 0.003, [[144,12,12]] with combination sweep is 8% and 18%
slower than the reference: nearly every shot goes to OSD, which runs on the
CPU here. Every other configuration at every noise level is faster.

### Reproducing

```sh
python3 benchmarks/circuit_level.py 5000 benchmarks/results/circuit_level.json   # needs stim
python3 benchmarks/logical_error_rate.py 200000 cuda benchmarks/results/logical_error_rate.json
python3 benchmarks/speed.py benchmarks/results/speed.json
python3 benchmarks/plot.py      # needs matplotlib; redraws docs/figures/ from the JSON
```

The raw results behind every table and figure are in `benchmarks/results/`.

## Examples

### Batches on the GPU

```python
import numpy as np
import qldpc

def repetition(d):
    H = np.zeros((d - 1, d), dtype=np.uint8)
    for i in range(d - 1):
        H[i, i] = H[i, i + 1] = 1
    return H

def surface_code_hx(d):
    """X checks of the distance-d surface code (hypergraph product)."""
    h = repetition(d)
    return np.hstack([np.kron(h, np.eye(d, dtype=np.uint8)),
                      np.kron(np.eye(d - 1, dtype=np.uint8), h.T)])

H = surface_code_hx(11)                       # 110 checks, 221 bits
p = 0.03
rng = np.random.default_rng(0)
errors = (rng.random((10_000, H.shape[1])) < p).astype(np.uint8)
syndromes = (errors @ H.T) % 2

device = "cuda" if qldpc.cuda_available() else "cpu"
decoder = qldpc.Decoder(H, error_rate=p, bp_method="min_sum", device=device)

result = decoder.decode_batch(syndromes)
print(result.errors.shape)                    # (10000, 221)
print("BP converged:", result.converged.mean())
print("mean iterations:", result.iterations.mean())
```

### BP with OSD post-processing

BP does not always converge. With `use_osd=True`, every syndrome BP fails on
is handed to OSD, which always returns an error consistent with the syndrome.

```python
decoder = qldpc.Decoder(H, error_rate=p, bp_method="min_sum", max_iterations=20,
                        use_osd=True, osd_method="combination_sweep", osd_order=10,
                        device=device)
result = decoder.decode_batch(syndromes)

assert ((result.errors @ H.T) % 2 == syndromes).all()
print("decoded by BP alone:", result.converged.mean())
```

`osd_method` is `"osd0"`, `"exhaustive"` or `"combination_sweep"`.

### Per-bit error rates

```python
rates = np.full(H.shape[1], 0.01)
rates[:20] = 0.10                             # some bits are much noisier
decoder = qldpc.Decoder(H, error_rate_vec=rates, use_osd=True)
```

### Other BP settings

```python
# Sum-product BP with message clipping.
qldpc.Decoder(H, error_rate=p, bp_method="sum_product", clip_value=20.0)

# Min-sum with the adaptive scale 1 - 2^-(iteration+1).
qldpc.Decoder(H, error_rate=p, bp_method="min_sum", scale_factor=0.0)

# Test for convergence every 5 iterations instead of every iteration.
qldpc.Decoder(H, error_rate=p, bp_method="min_sum", max_iterations=50, iter_per_check=5)
```

### C++

```cpp
#include <qldpc/decoder.hpp>
#include <cstdio>
#include <vector>

int main() {
  const int m = 4, n = 5;
  const uint8_t H[m * n] = {1, 1, 0, 0, 0,
                            0, 1, 1, 0, 0,
                            0, 0, 1, 1, 0,
                            0, 0, 0, 1, 1};

  qldpc::Config config;
  config.error_rate = 0.05;
  config.bp_method = qldpc::BpMethod::MinSum;
  config.use_osd = true;
  if (qldpc::cuda_available())
    config.device = qldpc::Device::Cuda;

  qldpc::Decoder decoder(H, m, n, config);

  const uint8_t syndromes[2 * m] = {0, 1, 1, 0,   // error on bit 2
                                    1, 0, 0, 0};  // error on bit 0
  std::vector<uint8_t> errors(2 * n), converged(2);
  std::vector<int32_t> iterations(2);
  decoder.decode_batch(syndromes, 2, errors.data(), converged.data(), iterations.data());

  for (int b = 0; b < 2; ++b) {
    for (int v = 0; v < n; ++v)
      std::printf("%d", errors[b * n + v]);
    std::printf("  converged=%d iterations=%d\n", converged[b], iterations[b]);
  }
}
```

```sh
g++ -std=c++17 example.cpp -Iinclude -Lpython/qldpc -lqldpc -Wl,-rpath,$PWD/python/qldpc -o example
```

Invalid options throw `std::invalid_argument`. A `Decoder` can be shared
between threads when it runs on the GPU; calls are serialised internally.

### C

```c
#include <qldpc/qldpc.h>
#include <stdio.h>

int main(void) {
  const uint8_t H[4 * 5] = {1, 1, 0, 0, 0,  0, 1, 1, 0, 0,  0, 0, 1, 1, 0,  0, 0, 0, 1, 1};
  qldpc_config config;
  qldpc_default_config(&config);
  config.error_rate = 0.05;
  config.bp_method = 1; /* min-sum */

  qldpc_decoder *decoder = qldpc_create(H, 4, 5, &config);
  if (!decoder) {
    fprintf(stderr, "%s\n", qldpc_last_error());
    return 1;
  }
  const uint8_t syndrome[4] = {0, 1, 1, 0};
  uint8_t errors[5], converged;
  if (qldpc_decode_batch(decoder, syndrome, 1, errors, &converged, NULL) != 0)
    fprintf(stderr, "%s\n", qldpc_last_error());
  qldpc_destroy(decoder);
  return 0;
}
```

## Options

| Option | Default | Meaning |
|---|---|---|
| `error_rate` | 0.001 | prior error probability of every bit |
| `error_rate_vec` | none | per-bit priors, overriding `error_rate` |
| `max_iterations` | 30 | BP iteration cap |
| `iter_per_check` | 1 | test for convergence every this many iterations |
| `bp_method` | `sum_product` | or `min_sum` |
| `scale_factor` | 1.0 | min-sum scale; 0 uses `1 - 2^-(iteration+1)` |
| `clip_value` | 0 | clip messages to `[-c, c]`; 0 disables |
| `use_osd` | false | run OSD when BP does not converge |
| `osd_method` | `osd0` | or `exhaustive`, `combination_sweep` |
| `osd_order` | 0 | columns searched by the higher-order methods (exhaustive: at most 24) |
| `device` | `cpu` | or `cuda` |
| `batch_size` | 0 | syndromes per GPU launch; 0 picks from a 1 GB message budget |
| `num_threads` | 0 | CPU threads for BP and OSD; 0 uses all cores |

## Algorithm

- Flooding BP on the Tanner graph in double precision. LLRs are positive for
  "no error"; a bit is 1 when its posterior is `<= 0`.
- Sum-product uses a leave-one-out product (no division); min-sum uses the
  two smallest magnitudes and the sign parity.
- BP keeps iterating until a convergence test passes, so with
  `iter_per_check > 1` a syndrome that was briefly satisfied can be missed.
- OSD sorts columns by ascending posterior LLR (ties by column index), runs
  Gauss-Jordan elimination over GF(2) on bit-packed rows, and takes the pivot
  solution (OSD-0). `exhaustive` tries every subset of the first `osd_order`
  free columns; `combination_sweep` tries every single free column and every
  pair among the first `osd_order`. Candidates are ranked by the sum of
  `log((1-p)/p)` over their set bits.
- The CPU and CUDA backends share the per-check and per-variable update code
  (`src/bp_core.h`). OSD always runs on the CPU, in parallel over syndromes.
- On the GPU the whole BP loop for a syndrome runs in one kernel launch, one
  block per syndrome. Codes with more than 16,384 checks or variables use one
  launch per iteration instead.

## Tests

- `tests/test_decoder.py`: self-contained checks on both backends, including
  exhaustive OSD against brute force and CPU/CUDA agreement.
  `QLDPC_GPU_PATH=block|launch` forces one of the two GPU code paths.
- `tests/compare_cudaq.py`: differential run of BP and OSD against the
  reference on surface codes (needs `cudaq-qec` and a GPU).
