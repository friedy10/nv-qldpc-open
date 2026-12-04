# How it works

The algorithm, the GPU implementation and the tests.

[← back to the README](../README.md)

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
  `log((1-p)/p)` over their set bits, so on ties it can pick a different,
  equally likely error than the reference does.
  Every candidate's cost is first estimated in one pass over the reduced
  rows, and only candidates that could win are scored exactly, so the result
  is the same as scoring them all.
- The CPU and CUDA backends share the per-check and per-variable update code
  (`src/bp_core.h`). OSD always runs on the CPU, in parallel over syndromes.
- On the GPU the whole BP loop runs in one kernel launch:
  - one block per syndrome, with the messages in shared memory when they
    fit;
  - wide checks (detector error models have checks with 80 or more edges)
    are split over a group of lanes; min-sum combines minima with warp
    shuffles, sum-product keeps its multiply chains serial so the result is
    unchanged;
  - a single syndrome with sum-product on wide checks, or with messages too
    large for shared memory, is spread over several SMs with a cooperative
    launch, each block owning a contiguous range of checks;
  - codes with more than 16,384 checks or variables use one launch per
    iteration instead.

  All of these give bit-identical messages to the CPU code and to the
  reference.

## Tests

- `tests/test_decoder.py`: self-contained checks on both backends, including
  exhaustive OSD against brute force, CPU/CUDA agreement, single decodes (the
  latency paths) against batched ones, and memory BP / Relay-BP (CPU and GPU
  identical, explicit gammas equal to generated ones, the atomic mode).
  `QLDPC_GPU_PATH=block|launch` forces one of the two GPU code paths.
- `tests/test_stream.py`: the streaming layer against the batch decoder, in
  synchronous and async mode, with uneven pieces, several decoders, threads,
  the packed entry points and YAML.
- `tests/compare_cudaq.py`: differential run of BP and OSD against the
  reference on surface codes (needs `cudaq-qec` and a GPU).
- `tests/compare_cudaq_stream.py`: the streaming layer against CUDA-Q QEC's,
  on Bring's code (needs `cudaq-qec` 0.6+, `stim` and a GPU).
