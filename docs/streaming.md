# Streaming (real-time) decoding

Measurements arrive a round at a time; the decoder returns logical corrections.

[← back to the README](../README.md)

For real-time use, measurements arrive a round at a time and the program
needs a logical correction back as soon as the last one is in. `qldpc.stream`
does this with the same model and the same function names as CUDA-Q QEC's
real-time decoding API, the one Quantinuum called from Helios:

- each decoder id owns a window of measurements; `D` maps them to detectors,
  `H` maps error mechanisms to detectors, `O` maps mechanisms to observables;
- `enqueue_syndromes(id, bits)` appends measurements; the call that completes
  the window starts BP+OSD on its detectors;
- `get_corrections(id, n)` returns the observable flips accumulated since the
  last reset, waiting for a pending decode if there is one;
- `reset_decoder(id)` clears everything for the next shot.

Configurations use CUDA-Q QEC's `multi_decoder_config` schema; YAML written
by its own `to_yaml_str()` loads unchanged. The packed C entry points
`enqueue_syndromes_ui64`, `get_corrections_ui64` and `reset_decoder_ui64`
have the signatures CUDA-Q QEC exports for Quantinuum targets.

```python
from qldpc import stream

# H: detectors x mechanisms, O: observables x mechanisms, D: detectors x measurements,
# for example from a Stim circuit (see examples/streaming.py).
config = stream.decoder_config(0, H, O, D, error_rate_vec=priors, bp_method=1,
                               scale_factor=0.5, max_iterations=49, use_osd=True,
                               osd_method=3, osd_order=10)
stream.configure_decoders([config], device="cuda")   # or configure_decoders_from_file("config.yaml")

stream.reset_decoder(0)
for bits in rounds:                                 # ancilla measurements, one round at a time
    stream.enqueue_syndromes(0, bits)
stream.enqueue_syndromes(0, data_bits)               # completes the window: decoding starts
flips = stream.get_corrections(0, O.shape[0])        # waits for the decode if needed
```

Differences from CUDA-Q QEC's host implementation, none of which change the
corrections:

- Detectors are updated as each measurement arrives, so the completing call
  goes straight to decoding.
- With `async_decode=True` (the default) each decoder has a worker thread:
  `enqueue_syndromes` returns as soon as the window is complete, and the
  program can keep working until it calls `get_corrections`. Both sides spin
  for up to `spin_us` (200 µs) instead of sleeping, so the hand-off costs no
  thread wake-up.
- An enqueue that would overflow the window raises an error (CUDA-Q QEC prints
  a warning and drops it). A row of `O_sparse` or `D_sparse` with no entries
  is kept as an always-zero observable or detector; CUDA-Q QEC drops it,
  shifting the rows after it.
- Only the `nv-qldpc-decoder` type, with BP methods 0 and 1, is supported.
  The look-up-table, sliding-window and TensorRT types, and memory/relay BP,
  are not.
