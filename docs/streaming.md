# Streaming (real-time) decoding

[← Back to the README](../README.md)

On real hardware, measurements come in one round at a time, and the program
needs a logical correction as soon as the last measurement arrives.
`qldpc.stream` handles this. It uses the same functions and config format as
CUDA-Q QEC's real-time decoding API, the one Quantinuum used on Helios.

## How it works

You set up one or more decoders, each with an id. Each decoder is described by
three matrices:

- `D` turns measurements into detectors.
- `H` says which detectors each possible error fires.
- `O` says which logical observables each error flips.

For each shot:

1. Call `enqueue_syndromes(id, bits)` as measurements come in. The call that
   completes the set of measurements starts the decoder.
2. Call `get_corrections(id, n)` to get the logical flips. If the decode is
   still running, it waits.
3. Call `reset_decoder(id)` before the next shot.

## Example

```python
from qldpc import stream

# H, O and D can come from a Stim circuit; see examples/streaming.py.
config = stream.decoder_config(0, H, O, D, error_rate_vec=priors, bp_method=1,
                               scale_factor=0.5, max_iterations=49, use_osd=True,
                               osd_method=3, osd_order=10)
stream.configure_decoders([config], device="cuda")

stream.reset_decoder(0)
for bits in rounds:                    # one round of ancilla measurements at a time
    stream.enqueue_syndromes(0, bits)
stream.enqueue_syndromes(0, data_bits)  # the last measurements: decoding starts here
flips = stream.get_corrections(0, O.shape[0])
```

To load a CUDA-Q QEC config file instead, use
`stream.configure_decoders_from_file("config.yaml")`. Files written by CUDA-Q
QEC's own `to_yaml_str()` load as they are.

From C, the packed functions `enqueue_syndromes_ui64`, `get_corrections_ui64`
and `reset_decoder_ui64` have the same signatures as the ones CUDA-Q QEC
provides for Quantinuum targets.

## Differences from CUDA-Q QEC

None of these change the corrections you get back.

- Detectors are updated as each measurement arrives, so the last call goes
  straight to decoding.
- By default (`async_decode=True`), each decoder runs on its own thread.
  `enqueue_syndromes` returns right away, and your program can do other work
  until it calls `get_corrections`. To avoid thread wake-up delays, both sides
  briefly busy-wait (up to `spin_us`, 200 µs by default) instead of sleeping.
- Sending more measurements than a decoder expects raises an error. CUDA-Q QEC
  prints a warning and drops them.
- An empty row in `O_sparse` or `D_sparse` is kept as an observable or
  detector that's always zero. CUDA-Q QEC drops it, which shifts the rows
  after it.
- Only the `nv-qldpc-decoder` type is supported. That includes BP+OSD, memory
  BP and Relay-BP, but not the lookup-table, sliding-window or TensorRT
  decoders.
