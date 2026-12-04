# Usage

[← Back to the README](../README.md)

Examples in Python, C++ and C, followed by a list of every option.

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

BP doesn't always find an answer. With `use_osd=True`, any syndrome BP can't
solve is passed to OSD, which always returns an error that matches the
syndrome.

```python
decoder = qldpc.Decoder(H, error_rate=p, bp_method="min_sum", max_iterations=20,
                        use_osd=True, osd_method="combination_sweep", osd_order=10,
                        device=device)
result = decoder.decode_batch(syndromes)

assert ((result.errors @ H.T) % 2 == syndromes).all()
print("decoded by BP alone:", result.converged.mean())
```

`osd_method` can be `"osd0"`, `"exhaustive"` or `"combination_sweep"`.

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

### Streaming from a Stim circuit

`examples/streaming.py` builds `H`, `O` and `D` from a Stim repetition-code
memory circuit, streams 2,000 shots round by round and counts logical
failures:

```sh
PYTHONPATH=python python3 examples/streaming.py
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

### C++ streaming

```cpp
#include <qldpc/stream.hpp>
#include <cstdio>

int main() {
  // Three-qubit repetition code with checks Z0Z1 and Z1Z2, measured twice,
  // then the data qubits: measurements 0-1, 2-3, then 4-6.
  qldpc::StreamConfig c;
  c.id = 0;
  c.syndrome_size = 6; // detectors
  // Detectors from measurements (each row ends with -1): both checks in
  // round 1, round 2 against round 1, the data against round 2.
  c.D_sparse = {0, -1, 1, -1, 0, 2, -1, 1, 3, -1, 2, 4, 5, -1, 3, 5, 6, -1};
  // 13 error mechanisms: an X flip on each qubit before round 1 (0-2),
  // between the rounds (3-5) and before the final readout (6-8), and a flip
  // of each check measurement (9-12). H says which detectors each one fires.
  c.block_size = 13;
  c.H_sparse = {0, 1, 9, -1,  1, 2, 10, -1,  3, 4, 9, 11, -1,
                4, 5, 10, 12, -1,  6, 7, 11, -1,  7, 8, 12, -1};
  c.O_sparse = {0, 3, 6, -1}; // the logical Z0 is flipped by any X on qubit 0
  c.decoder.error_rate = 0.01;
  c.decoder.bp_method = qldpc::BpMethod::MinSum;
  c.decoder.use_osd = true;

  qldpc::configure_decoders({c}, /*async=*/true);

  // An X error on qubit 0 before round 1: check Z0Z1 reads 1 in both rounds
  // and qubit 0 reads 1.
  const uint8_t round1[2] = {1, 0}, round2[2] = {1, 0}, data[3] = {1, 0, 0};
  qldpc::enqueue_syndromes(0, round1, 2);
  qldpc::enqueue_syndromes(0, round2, 2);
  qldpc::enqueue_syndromes(0, data, 3); // completes the window: decoding starts
  uint8_t flip;
  qldpc::get_corrections(0, &flip, 1, /*reset=*/true);
  std::printf("flip logical Z0: %d\n", flip); // 1
  qldpc::finalize_decoders();
}
```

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

The streaming functions are `qldpc_configure_decoders`,
`qldpc_enqueue_syndromes`, `qldpc_get_corrections` and
`qldpc_reset_decoder` (see `include/qldpc/qldpc.h`), plus the packed
`enqueue_syndromes_ui64`, `get_corrections_ui64` and `reset_decoder_ui64`.

## Options

| Option | Default | What it does |
|---|---|---|
| `error_rate` | 0.001 | The chance that each bit has an error. |
| `error_rate_vec` | none | A separate error chance for each bit. Overrides `error_rate`. |
| `max_iterations` | 30 | The most BP iterations to run. |
| `iter_per_check` | 1 | How often (in iterations) to check whether BP has found an answer. |
| `bp_method` | `sum_product` | Also `min_sum`, `min_sum_mem` or `min_sum_dmem` (memory BP). |
| `scale_factor` | 1.0 | Scaling for min-sum. 0 means it changes each iteration: `1 - 2^-(iteration+1)`. |
| `clip_value` | 0 | Limits messages to `[-c, c]`. 0 turns this off. |
| `use_osd` | false | Run OSD when BP doesn't find an answer. |
| `osd_method` | `osd0` | Also `exhaustive` or `combination_sweep`. |
| `osd_order` | 0 | How many extra columns the higher-order OSD methods search. At most 24 for `exhaustive`. |
| `device` | `cpu` | Or `cuda`. |
| `batch_size` | 0 | Syndromes per GPU launch. 0 picks a size automatically. |
| `num_threads` | 0 | CPU threads to use. 0 uses all cores. |
| `gamma0`, `gamma_dist`, `explicit_gammas` | none | Memory strengths for memory BP and Relay-BP. See [relay-bp.md](relay-bp.md). |
| `composition` | 0 | Set to 1 for Relay-BP. |
| `srelay_config` | none | Relay-BP settings: `pre_iter`, `num_sets`, `stopping_criterion` (`All`, `FirstConv` or `NConv`) and `stop_nconv`. |
| `bp_seed` | 42 | Seed for the random memory strengths. |
| `deterministic` | true | Memory BP and Relay-BP on the GPU: give the same answer every run. `false` uses floating-point atomics, which aren't reproducible. |
| `repeatable` | — | Accepted for compatibility with `nv-qldpc-decoder` configurations. Results here are always reproducible unless `deterministic=False`. |

For streaming decoders, use the same settings with CUDA-Q QEC's names and
values inside `decoder_custom_args`. For example, `bp_method` is a number
there (0 to 3), and `osd_method` is 1, 2 or 3 for OSD-0, exhaustive and
combination sweep. `configure_decoders` also takes `device`, `async_decode`
(default true) and `spin_us` (default 200).
