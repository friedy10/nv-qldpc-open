# nv-qldpc-open

An open-source, GPU-accelerated BP+OSD and Relay-BP decoder for quantum LDPC
codes, with a real-time streaming interface. It reimplements the behaviour of
NVIDIA's closed-source `nv-qldpc-decoder` (from `cudaq-qec`) without any
NVIDIA code: same inputs, same options, same answers, faster.

NVIDIA's decoder is what Quantinuum used to decode Bring's code in real time
on its Helios trapped-ion computer
([arXiv:2612.02257](https://arxiv.org/abs/2612.02257)).

## Results

Measured against `cudaq-qec` 0.6.0 on one NVIDIA A30X GPU, with both decoders
given the same shots.

| | |
|---|---|
| **Accuracy** | The same. BP matches NVIDIA's bit for bit; with OSD and Relay-BP the logical failure counts agree within noise in all 80 configurations compared. |
| **Speed** | **3× lower real-time latency** on Quantinuum's settings, **11× faster batched BP**, 4× faster end to end on circuit-level problems. Relay-BP is level to 2.5× faster. |
| **Where it is slower** | Three cases: one-syndrome sum-product BP on [[144,12,12]] (0.89×), one-syndrome Relay-BP on a small code (0.84×), and batched Relay-BP on [[72,12,6]] with many legs (0.91×). |
| **Reproducibility** | Every mode gives the same answer every run, on CPU and GPU. NVIDIA's Relay-BP does not reproduce its own results. |

![Speed compared with NVIDIA's decoder](docs/figures/headline_speed.png)

![Accuracy compared with NVIDIA's decoder](docs/figures/headline_accuracy.png)

Details, tables and methodology: [docs/results.md](docs/results.md).

## Quick start

```sh
pip install git+https://github.com/friedy10/nv-qldpc-open
```

This builds from source, so it needs CMake 3.18+ and a C++17 compiler. The
GPU backend is built when the CUDA toolkit's `nvcc` is on `PATH` (or named by
`CUDACXX`); `QLDPC_CUDA=ON pip install ...` makes a missing toolkit an error,
`QLDPC_CUDA=OFF` skips it. To load CUDA-Q QEC configuration files, install
with the YAML extra: `pip install "nv-qldpc-open[yaml] @ git+https://github.com/friedy10/nv-qldpc-open"`. For development, `cmake -S . -B build && cmake --build build` builds
the library into `python/qldpc/`; add `python/` to `PYTHONPATH`.

```python
import numpy as np
import qldpc

H = np.array([[1, 1, 0, 0, 0],      # parity checks of a 5-bit repetition code
              [0, 1, 1, 0, 0],
              [0, 0, 1, 1, 0],
              [0, 0, 0, 1, 1]], dtype=np.uint8)

decoder = qldpc.Decoder(H, error_rate=0.05, bp_method="min_sum", use_osd=True,
                        device="cuda" if qldpc.cuda_available() else "cpu")
result = decoder.decode((H @ [0, 0, 1, 0, 0]) % 2)
print(result.errors)                 # [0 0 1 0 0]
```

`decode_batch` takes many syndromes at once. Option names follow
`nv-qldpc-decoder`'s, and the streaming interface reads its configuration
files unchanged.

## What's included

- **BP+OSD** decoding: sum-product and min-sum BP; OSD-0, exhaustive and
  combination-sweep OSD. CPU and CUDA. → [docs/usage.md](docs/usage.md)
- **Real-time streaming**: feed measurements round by round, get logical
  corrections back; same interface and config files as CUDA-Q QEC.
  → [docs/streaming.md](docs/streaming.md)
- **Memory BP and Relay-BP**, the decoder IBM and Quantinuum point to for
  scaling up, with nv-qldpc-decoder's options and reproducible results.
  → [docs/relay-bp.md](docs/relay-bp.md)
- Python, C++ and C interfaces. → [docs/usage.md](docs/usage.md)
- How it works and how it is tested → [docs/internals.md](docs/internals.md)

## Check it yourself

```sh
python3 tests/test_decoder.py && python3 tests/test_stream.py   # NumPy only
python3 tests/compare_cudaq.py          # against NVIDIA's decoder (needs cudaq-qec and a GPU)
```

The benchmark scripts and their raw results are in `benchmarks/`;
[docs/results.md](docs/results.md#reproducing) has the commands.

## Limitations

- Tested on one GPU model (A30X). Quantinuum's own circuits and hardware
  link were not reproduced; the real-time benchmark uses the same code and
  decoder settings in a memory experiment.
- The end-to-end circuit-level timings predate the latest GPU changes; a
  clean re-run is pending.
- Not available as a `cudaq-qec` plugin; no single-precision mode or
  LLR-history output. No prebuilt wheels yet: `pip` builds from source.

## License

MIT. See [LICENSE](LICENSE).
