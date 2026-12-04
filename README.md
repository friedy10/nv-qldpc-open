# nv-qldpc-open

A GPU decoder for quantum LDPC codes: BP+OSD, Relay-BP, and a real-time
streaming interface. It's an open-source drop-in for NVIDIA's closed
`nv-qldpc-decoder` (part of `cudaq-qec`). It takes the same options, gives the
same answers, and is faster. It contains no NVIDIA code.

NVIDIA's decoder is the one Quantinuum used to decode Bring's code in real time
on its Helios computer ([arXiv:2612.02257](https://arxiv.org/abs/2612.02257)).

## How it compares

All numbers are against `cudaq-qec` 0.6.0 on an NVIDIA A30X, with both
decoders run on the same shots.

- Accuracy is the same. Sum-product BP matches NVIDIA's output bit for bit,
  and so does min-sum whenever BP converges. With OSD or Relay-BP, the number
  of logical failures agrees within noise in all 80 configurations we tried.
- It's faster. Real-time latency is about 3× lower on Quantinuum's settings,
  batched BP is about 11× faster, and full circuit-level decoding is about 4×
  faster. Relay-BP ranges from level to 2.5× faster.
- It's slower in three cases: single-syndrome sum-product BP on [[144,12,12]]
  (0.89×), single-syndrome Relay-BP on a small code (0.84×), and batched
  Relay-BP on [[72,12,6]] with many legs (0.91×).
- It's reproducible by default: the same answer every run, on CPU or GPU.
  NVIDIA's decoder isn't, unless you set `repeatable=True`, which needs
  clipping and (per NVIDIA's docs) runs 5–10% slower. Our comparisons use
  NVIDIA's default mode.

![Speed compared with NVIDIA's decoder](docs/figures/headline_speed.png)

![Accuracy compared with NVIDIA's decoder](docs/figures/headline_accuracy.png)

The full tables and how they were measured are in
[docs/results.md](docs/results.md).

## Install

```sh
pip install git+https://github.com/friedy10/nv-qldpc-open
```

You need CMake 3.18 or newer and a C++17 compiler. If the CUDA toolkit is
installed (`nvcc` on your `PATH`), the GPU backend is built too. Set
`QLDPC_CUDA=OFF` to skip it, or `QLDPC_CUDA=ON` to fail if CUDA is missing.

To read CUDA-Q QEC config files, add the YAML extra:

```sh
pip install "nv-qldpc-open[yaml] @ git+https://github.com/friedy10/nv-qldpc-open"
```

## Example

```python
import numpy as np
import qldpc

# Parity checks of a 5-bit repetition code.
H = np.array([[1, 1, 0, 0, 0],
              [0, 1, 1, 0, 0],
              [0, 0, 1, 1, 0],
              [0, 0, 0, 1, 1]], dtype=np.uint8)

decoder = qldpc.Decoder(H, error_rate=0.05, bp_method="min_sum", use_osd=True,
                        device="cuda" if qldpc.cuda_available() else "cpu")
result = decoder.decode((H @ [0, 0, 1, 0, 0]) % 2)
print(result.errors)  # [0 0 1 0 0]
```

Use `decode_batch` to decode many syndromes at once. Option names match
`nv-qldpc-decoder`, so existing settings carry over.

## Documentation

- [Usage](docs/usage.md): Python, C++ and C examples, and every option.
- [Streaming](docs/streaming.md): feeding in measurements round by round and
  getting logical corrections back. Works with CUDA-Q QEC's config files.
- [Relay-BP](docs/relay-bp.md): memory BP and Relay-BP.
- [Results](docs/results.md): every benchmark, and how to rerun them.
- [Internals](docs/internals.md): how the decoder works and how it's tested.

## Running the tests

```sh
python3 tests/test_decoder.py
python3 tests/test_stream.py
python3 tests/compare_cudaq.py   # needs cudaq-qec and a GPU
```

The first two only need NumPy. The last one checks the results against
NVIDIA's decoder.

## Limitations

- Only tested on one GPU (an A30X).
- The real-time benchmark uses Bring's code with Quantinuum's decoder
  settings, but in a simple memory experiment, not their actual circuits.
- The end-to-end circuit-level timings were measured before the latest GPU
  changes and still need a clean rerun.
- It isn't a `cudaq-qec` plugin, and it has no single-precision mode or
  LLR-history output.
- There are no prebuilt wheels yet, so `pip` builds from source.

## License

MIT. See [LICENSE](LICENSE).
