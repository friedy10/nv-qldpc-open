# How it works

[← Back to the README](../README.md)

## Belief propagation

The decoder runs standard flooding BP on the Tanner graph, in double
precision. Messages are log-likelihood ratios (LLRs). A positive LLR means
"probably no error", and a bit is decided as 1 when its final LLR is zero or
negative.

- Sum-product combines incoming messages with a leave-one-out product, so it
  never divides.
- Min-sum only needs the two smallest incoming magnitudes and the parity of
  the signs.

BP keeps going until the current guess satisfies the syndrome. If
`iter_per_check` is more than 1, it only checks every few iterations, so it can
miss a guess that was briefly correct.

The CPU and GPU versions share the same update code (`src/bp_core.h`), so they
give identical results.

## OSD

When BP doesn't find an answer, OSD takes over:

1. Sort the columns by BP's final LLRs, least reliable first (ties go to the
   lower column index).
2. Run Gauss-Jordan elimination over GF(2), using bit-packed rows.
3. Read off a solution from the pivot columns. That's OSD-0.

The higher-order methods then try flipping some of the remaining columns.
`exhaustive` tries every combination of the first `osd_order` of them.
`combination_sweep` tries each one alone, and every pair among the first
`osd_order`. The candidate with the lowest total weight wins, where each bit
counts `log((1-p)/p)`. When two candidates tie, this can pick a different (but
equally likely) error than NVIDIA's decoder.

Scoring every candidate is the slow part. So each candidate's weight is first
estimated in one quick pass, and only the ones that could actually win are
scored exactly. The answer is the same as scoring them all.

OSD always runs on the CPU, with syndromes split across threads.

## Memory BP and Relay-BP

These use min-sum. Each variable's prior is mixed with its previous belief:
`(1 - gamma) * prior + gamma * previous`. Relay-BP runs this in stages, as
described in [relay-bp.md](relay-bp.md).

Each variable's incoming messages are added up in a fixed order, so results
are the same every run and match between CPU and GPU. To score a converged
answer, the prior weights are added in chunks of 256 variables, then the
chunks are added together. This happens in the same order on the CPU and the
GPU.

## On the GPU

The whole BP loop runs inside one kernel launch, so there's no back-and-forth
with the CPU during a decode.

- **Batches:** each syndrome gets its own thread block. When the messages fit
  in shared memory, they're kept there.
- **Wide checks:** circuit-level problems have checks with 80 to 220 edges.
  Each such check gets a group of up to 16 threads working together, and
  loads are issued 8 at a time. That keeps neighbouring threads reading
  neighbouring memory, which made batched decoding up to 40% faster on large
  problems.
- **One syndrome at a time:** a single syndrome can be spread over several
  blocks with a cooperative launch. This happens when it's too big for one
  block's shared memory, and for sum-product on wide checks, where it's
  faster.
- **Very large codes:** above 16,384 checks or variables, the decoder launches
  one kernel per iteration instead.

Sum-product keeps its multiplications in the same order as the CPU code, even
when the work is split across threads. Every GPU path gives bit-for-bit the
same messages as the CPU.

## Tests

- `tests/test_decoder.py` needs only NumPy and runs on both CPU and GPU. It
  checks exhaustive OSD against brute force, that the CPU and GPU agree,
  that single decodes match batched ones, and that memory BP and Relay-BP are
  reproducible. Set `QLDPC_GPU_PATH=block` or `launch` to force one GPU code
  path.
- `tests/test_stream.py` checks the streaming interface against the batch
  decoder, in normal and async mode, with several decoders, several threads,
  the packed C functions, and YAML configs.
- `tests/compare_cudaq.py` compares BP and OSD with NVIDIA's decoder on
  surface codes. It needs `cudaq-qec` and a GPU.
- `tests/compare_cudaq_stream.py` compares the streaming interface with
  CUDA-Q QEC's on Bring's code. It needs `cudaq-qec` 0.6 or newer, Stim and a
  GPU.
