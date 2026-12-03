# nv-qldpc-open

An open BP+OSD decoder for (quantum) LDPC codes with a CPU backend and a
batched CUDA backend. C++17 core, C API, and a NumPy/ctypes Python wrapper
(`qldpc`).

Option names and BP behaviour follow the `nv-qldpc-decoder` plugin of
`cudaq-qec`. On the surface codes covered by `tests/compare_cudaq.py`, BP
returns the same errors and convergence flags as that plugin; OSD returns a
valid solution that can differ from the plugin's (see [Algorithm](#algorithm)).

## Build

Requirements: CMake 3.18+, a C++17 compiler, Python 3 with NumPy for the
wrapper and tests, and optionally the CUDA toolkit.

```sh
cmake -S . -B build            # add -DQLDPC_CUDA=ON to require CUDA, OFF to skip it
cmake --build build -j
python3 tests/test_decoder.py
```

CUDA is picked up automatically when `nvcc` is on `PATH`. The shared library
is written to `python/qldpc/`, where the Python package loads it from. Set
`QLDPC_LIB` to load a library from somewhere else.

## Usage

Add `python/` to `PYTHONPATH` (or `sys.path`), then:

```python
import numpy as np
import qldpc

# Parity-check matrix of the 5-bit repetition code.
H = np.array([[1, 1, 0, 0, 0],
              [0, 1, 1, 0, 0],
              [0, 0, 1, 1, 0],
              [0, 0, 0, 1, 1]], dtype=np.uint8)

decoder = qldpc.Decoder(H, error_rate=0.05, bp_method="min_sum")

error = np.array([0, 0, 1, 0, 0], dtype=np.uint8)
syndrome = (H @ error) % 2

result = decoder.decode(syndrome)
print(result.errors)      # [0 0 1 0 0]
print(result.converged)   # True  -> BP alone reproduced the syndrome
print(result.iterations)  # 1
```

`decode` takes one syndrome of length `m`; `decode_batch` takes a `(batch, m)`
array. Both return a `DecodeResult(errors, converged, iterations)`.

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
- `tests/compare_cudaq.py`: optional differential run against the
  `nv-qldpc-decoder` plugin of `cudaq-qec` (needs that package and a GPU).
