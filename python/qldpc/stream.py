"""Streaming (real-time) decoding.

Measurements arrive in pieces through `enqueue_syndromes`. When a decoder's
window of measurements is complete, its detectors are formed (D), decoded
with BP+OSD (H), and the decoded errors are folded into the observable
corrections (O), which `get_corrections` returns.

The functions and the configuration schema follow CUDA-Q QEC's real-time
decoding API, so a `multi_decoder_config` YAML written for its
"nv-qldpc-decoder" loads here unchanged:

    decoders:
      - id: 0
        type: nv-qldpc-decoder
        block_size: 120          # error mechanisms (columns of H)
        syndrome_size: 48        # detectors (rows of H and D)
        H_sparse: [0, 5, -1, ...]   # rows terminated by -1
        O_sparse: [...]
        D_sparse: [...]          # detector -> measurements
        decoder_custom_args:
          use_osd: true
          osd_method: 3          # 1 OSD-0, 2 exhaustive, 3 combination sweep
          osd_order: 10
          bp_method: 1
          scale_factor: 0.5
          max_iterations: 49
          error_rate_vec: [...]
"""

import ctypes
import warnings

import numpy as np

from . import _Config, _choice, _DEVICES, _lib, _memory_settings

__all__ = [
    "configure_decoders", "configure_decoders_from_str", "configure_decoders_from_file",
    "finalize_decoders", "enqueue_syndromes", "get_corrections", "reset_decoder",
    "timing", "shape", "decoder_config", "sparse_vec",
]

_i64p = ctypes.POINTER(ctypes.c_int64)
_u8p = ctypes.POINTER(ctypes.c_uint8)


class _StreamConfig(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_int64),
        ("block_size", ctypes.c_int),
        ("syndrome_size", ctypes.c_int),
        ("H_sparse", _i64p), ("H_len", ctypes.c_size_t),
        ("O_sparse", _i64p), ("O_len", ctypes.c_size_t),
        ("D_sparse", _i64p), ("D_len", ctypes.c_size_t),
        ("decoder", _Config),
    ]


_lib.qldpc_configure_decoders.argtypes = [ctypes.POINTER(_StreamConfig), ctypes.c_size_t,
                                          ctypes.c_int, ctypes.c_int]
_lib.qldpc_configure_decoders.restype = ctypes.c_int
_lib.qldpc_finalize_decoders.restype = None
_lib.qldpc_enqueue_syndromes.argtypes = [ctypes.c_uint64, _u8p, ctypes.c_size_t, ctypes.c_uint64]
_lib.qldpc_enqueue_syndromes.restype = ctypes.c_int
_lib.qldpc_get_corrections.argtypes = [ctypes.c_uint64, _u8p, ctypes.c_size_t, ctypes.c_int]
_lib.qldpc_get_corrections.restype = ctypes.c_int
_lib.qldpc_reset_decoder.argtypes = [ctypes.c_uint64]
_lib.qldpc_reset_decoder.restype = ctypes.c_int
_lib.qldpc_stream_shape.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_size_t),
                                    ctypes.POINTER(ctypes.c_size_t)]
_lib.qldpc_stream_shape.restype = ctypes.c_int
_lib.qldpc_stream_timing.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_double)]
_lib.qldpc_stream_timing.restype = ctypes.c_int

# CUDA-Q QEC's osd_method numbering -> ours.
_REF_OSD = {1: 0, 2: 1, 3: 2}
# Options of nv-qldpc-decoder that do not change the result here.
_IGNORED = {"use_sparsity", "n_threads", "bp_batch_size", "osd_batch_size", "bp_seed",
            "repeatable"}  # results here are always reproducible
_SUPPORTED = {"error_rate", "error_rate_vec", "max_iterations", "iter_per_check", "bp_method",
              "scale_factor", "clip_value", "use_osd", "osd_method", "osd_order", "proc_float",
              "composition", "gamma0", "gamma_dist", "explicit_gammas", "srelay_config",
              "device", "num_threads", "deterministic"} | _IGNORED


def _check(status):
    if status < 0:
        raise RuntimeError(_lib.qldpc_last_error().decode())
    return status


def sparse_vec(M):
    """Flattens a 0/1 matrix row by row, ending each row with -1."""
    out = []
    for row in np.asarray(M):
        out.extend(int(c) for c in np.flatnonzero(row))
        out.append(-1)
    return out


def decoder_config(decoder_id, H, O, D, **custom_args):
    """Builds one decoder entry from dense matrices.

    H: detectors x mechanisms, O: observables x mechanisms,
    D: detectors x measurements. custom_args use CUDA-Q QEC's names.
    """
    H = np.asarray(H)
    for k, v in list(custom_args.items()):
        if isinstance(v, np.ndarray):
            custom_args[k] = v.tolist()
    return dict(id=int(decoder_id), type="nv-qldpc-decoder", block_size=int(H.shape[1]),
                syndrome_size=int(H.shape[0]), H_sparse=sparse_vec(H), O_sparse=sparse_vec(O),
                D_sparse=sparse_vec(D), decoder_custom_args=custom_args)


def _decoder_settings(args, device, n):
    unknown = set(args) - _SUPPORTED
    if unknown:
        raise ValueError(f"unknown decoder_custom_args: {sorted(unknown)}")
    if args.get("bp_method", 0) not in (0, 1, 2, 3):
        raise ValueError("bp_method must be 0 (sum-product), 1 (min-sum), 2 (min-sum with "
                         "memory) or 3 (min-sum with disordered memory)")
    if args.get("proc_float", "fp64") != "fp64":
        warnings.warn("proc_float is ignored: this decoder always computes in double precision")
    osd_method = args.get("osd_method", 1)
    if osd_method not in _REF_OSD:
        raise ValueError("osd_method must be 1 (OSD-0), 2 (exhaustive) or 3 (combination sweep)")

    cfg = _Config()
    _lib.qldpc_default_config(ctypes.byref(cfg))
    cfg.error_rate = float(args.get("error_rate", cfg.error_rate))
    cfg.max_iterations = int(args.get("max_iterations", cfg.max_iterations))
    cfg.iter_per_check = int(args.get("iter_per_check", cfg.iter_per_check))
    cfg.bp_method = int(args.get("bp_method", 0))
    cfg.scale_factor = float(args.get("scale_factor", cfg.scale_factor))
    cfg.clip_value = float(args.get("clip_value", cfg.clip_value))
    cfg.use_osd = int(bool(args.get("use_osd", False)))
    cfg.osd_method = _REF_OSD[osd_method]
    cfg.osd_order = int(args.get("osd_order", 0))
    cfg.device = _choice(_DEVICES, args.get("device", device), "device")
    cfg.num_threads = int(args.get("num_threads", 1))
    cfg.deterministic = int(bool(args.get("deterministic", True)))
    rates = None
    if args.get("error_rate_vec") is not None:
        rates = np.ascontiguousarray(args["error_rate_vec"], dtype=np.float64)
        cfg.error_rate_vec = rates.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    gammas = _memory_settings(cfg, n, args.get("gamma0"), args.get("gamma_dist"),
                              args.get("explicit_gammas"), args.get("composition", 0),
                              args.get("srelay_config"), args.get("bp_seed", 42))
    return cfg, (rates, gammas)


def configure_decoders(config, *, device="cpu", async_decode=True, spin_us=200):
    """Replaces every configured decoder.

    config: a multi_decoder_config as a dict ({"decoders": [...]}) or a list
    of decoder entries. device: "cpu" or "cuda" for entries that do not set
    it. async_decode: decode completed windows on a worker thread per decoder,
    so enqueue_syndromes returns immediately and get_corrections waits.
    spin_us: with async_decode, how long the worker busy-waits for a started
    window to complete, and get_corrections for a pending decode, before
    sleeping. 0 never spins; each decode then pays for thread wake-ups,
    typically 10-50 us.
    """
    decoders = config["decoders"] if isinstance(config, dict) else list(config)
    keep = []
    structs = (_StreamConfig * max(1, len(decoders)))()
    for i, d in enumerate(decoders):
        if d.get("type", "nv-qldpc-decoder") != "nv-qldpc-decoder":
            raise ValueError(f"decoder {d.get('id')}: type {d.get('type')!r} is not supported; "
                             "only nv-qldpc-decoder (BP+OSD) is")
        s = structs[i]
        s.id = int(d["id"])
        s.block_size = int(d["block_size"])
        s.syndrome_size = int(d["syndrome_size"])
        for name in ("H_sparse", "O_sparse", "D_sparse"):
            a = np.ascontiguousarray(d.get(name, []), dtype=np.int64)
            keep.append(a)
            setattr(s, name, a.ctypes.data_as(_i64p))
            setattr(s, name[0] + "_len", a.size)
        s.decoder, (rates, gammas) = _decoder_settings(dict(d.get("decoder_custom_args") or {}),
                                                       device, s.block_size)
        keep.extend([rates, gammas])
        if rates is not None and rates.shape != (s.block_size,):
            raise ValueError(f"decoder {s.id}: error_rate_vec must have block_size entries")
    _check(_lib.qldpc_configure_decoders(structs, len(decoders), int(bool(async_decode)),
                                         int(spin_us)))


def configure_decoders_from_str(text, **kwargs):
    """Loads a multi_decoder_config YAML string (needs PyYAML)."""
    import yaml
    configure_decoders(yaml.safe_load(text), **kwargs)


def configure_decoders_from_file(path, **kwargs):
    """Loads a multi_decoder_config YAML file (needs PyYAML)."""
    with open(path) as f:
        configure_decoders_from_str(f.read(), **kwargs)


def finalize_decoders():
    """Destroys every configured decoder."""
    _lib.qldpc_finalize_decoders()


def enqueue_syndromes(decoder_id, syndromes, tag=0):
    """Appends measurement bits; returns True when they completed a window."""
    s = np.ascontiguousarray(np.asarray(syndromes).ravel() != 0, dtype=np.uint8)
    return bool(_check(_lib.qldpc_enqueue_syndromes(decoder_id, s.ctypes.data_as(_u8p), s.size,
                                                    tag)))


def get_corrections(decoder_id, return_size, reset=False):
    """Accumulated observable corrections, after any pending decode finishes."""
    out = np.zeros(return_size, dtype=np.uint8)
    _check(_lib.qldpc_get_corrections(decoder_id, out.ctypes.data_as(_u8p), return_size,
                                      int(bool(reset))))
    return out.astype(bool)


def reset_decoder(decoder_id):
    """Drops buffered measurements, pending windows and corrections."""
    _check(_lib.qldpc_reset_decoder(decoder_id))


def shape(decoder_id):
    """(measurements per window, number of observables)."""
    m, o = ctypes.c_size_t(), ctypes.c_size_t()
    _check(_lib.qldpc_stream_shape(decoder_id, ctypes.byref(m), ctypes.byref(o)))
    return m.value, o.value


def timing(decoder_id):
    """Microseconds spent on the last completed window."""
    t = (ctypes.c_double * 4)()
    _check(_lib.qldpc_stream_timing(decoder_id, t))
    return dict(detectors=t[0], decode=t[1], corrections=t[2], queued=t[3])
