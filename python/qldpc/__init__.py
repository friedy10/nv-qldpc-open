"""BP+OSD decoder for (quantum) LDPC codes, CPU and CUDA."""

import ctypes
import os
import sys
from collections import namedtuple

import numpy as np

__all__ = ["Decoder", "DecodeResult", "cuda_available"]

DecodeResult = namedtuple("DecodeResult", ["errors", "converged", "iterations"])

_BP_METHODS = {"sum_product": 0, "min_sum": 1}
_OSD_METHODS = {"osd0": 0, "exhaustive": 1, "combination_sweep": 2}
_DEVICES = {"cpu": 0, "cuda": 1}


class _Config(ctypes.Structure):
    _fields_ = [
        ("error_rate", ctypes.c_double),
        ("error_rate_vec", ctypes.POINTER(ctypes.c_double)),
        ("max_iterations", ctypes.c_int),
        ("iter_per_check", ctypes.c_int),
        ("bp_method", ctypes.c_int),
        ("scale_factor", ctypes.c_double),
        ("clip_value", ctypes.c_double),
        ("use_osd", ctypes.c_int),
        ("osd_method", ctypes.c_int),
        ("osd_order", ctypes.c_int),
        ("device", ctypes.c_int),
        ("batch_size", ctypes.c_int),
        ("num_threads", ctypes.c_int),
    ]


def _load():
    name = "libqldpc.dylib" if sys.platform == "darwin" else "libqldpc.so"
    path = os.environ.get("QLDPC_LIB") or os.path.join(os.path.dirname(__file__), name)
    lib = ctypes.CDLL(path)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    lib.qldpc_default_config.argtypes = [ctypes.POINTER(_Config)]
    lib.qldpc_default_config.restype = None
    lib.qldpc_create.argtypes = [u8p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(_Config)]
    lib.qldpc_create.restype = ctypes.c_void_p
    lib.qldpc_destroy.argtypes = [ctypes.c_void_p]
    lib.qldpc_destroy.restype = None
    lib.qldpc_decode_batch.argtypes = [
        ctypes.c_void_p, u8p, ctypes.c_size_t, u8p, u8p, ctypes.POINTER(ctypes.c_int32)]
    lib.qldpc_decode_batch.restype = ctypes.c_int
    lib.qldpc_cuda_available.restype = ctypes.c_int
    lib.qldpc_last_error.restype = ctypes.c_char_p
    return lib


_lib = _load()


def _u8(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


def _choice(table, value, what):
    try:
        return table[value]
    except KeyError:
        raise ValueError(f"{what} must be one of {sorted(table)}, got {value!r}") from None


def cuda_available():
    """True when the library was built with CUDA and a device is visible."""
    return bool(_lib.qldpc_cuda_available())


class Decoder:
    """BP decoder with optional OSD post-processing.

    H is an (m, n) parity-check matrix. Syndromes and errors are 0/1 arrays.
    """

    def __init__(self, H, *, error_rate=0.001, error_rate_vec=None, max_iterations=30,
                 iter_per_check=1, bp_method="sum_product", scale_factor=1.0, clip_value=0.0,
                 use_osd=False, osd_method="osd0", osd_order=0, device="cpu", batch_size=0,
                 num_threads=0):
        H = np.ascontiguousarray(np.asarray(H) != 0, dtype=np.uint8)
        if H.ndim != 2:
            raise ValueError("H must be a 2-D array")
        self._handle = None
        self.num_checks, self.num_bits = H.shape

        cfg = _Config()
        _lib.qldpc_default_config(ctypes.byref(cfg))
        cfg.error_rate = error_rate
        rates = None
        if error_rate_vec is not None:
            rates = np.ascontiguousarray(error_rate_vec, dtype=np.float64)
            if rates.shape != (self.num_bits,):
                raise ValueError("error_rate_vec must have one entry per column of H")
            cfg.error_rate_vec = rates.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        cfg.max_iterations = max_iterations
        cfg.iter_per_check = iter_per_check
        cfg.bp_method = _choice(_BP_METHODS, bp_method, "bp_method")
        cfg.scale_factor = scale_factor
        cfg.clip_value = clip_value
        cfg.use_osd = int(bool(use_osd))
        cfg.osd_method = _choice(_OSD_METHODS, osd_method, "osd_method")
        cfg.osd_order = osd_order
        cfg.device = _choice(_DEVICES, device, "device")
        cfg.batch_size = batch_size
        cfg.num_threads = num_threads

        self._handle = _lib.qldpc_create(_u8(H), self.num_checks, self.num_bits,
                                         ctypes.byref(cfg))
        if not self._handle:
            raise ValueError(_lib.qldpc_last_error().decode())

    def __del__(self):
        if getattr(self, "_handle", None):
            _lib.qldpc_destroy(self._handle)
            self._handle = None

    def decode_batch(self, syndromes):
        """Decode a (batch, m) array of syndromes."""
        s = np.ascontiguousarray(np.asarray(syndromes) != 0, dtype=np.uint8)
        if s.ndim != 2 or s.shape[1] != self.num_checks:
            raise ValueError(f"syndromes must have shape (batch, {self.num_checks})")
        batch = s.shape[0]
        errors = np.zeros((batch, self.num_bits), dtype=np.uint8)
        converged = np.zeros(batch, dtype=np.uint8)
        iterations = np.zeros(batch, dtype=np.int32)
        status = _lib.qldpc_decode_batch(
            self._handle, _u8(s), batch, _u8(errors), _u8(converged),
            iterations.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
        if status != 0:
            raise RuntimeError(_lib.qldpc_last_error().decode())
        return DecodeResult(errors, converged.astype(bool), iterations)

    def decode(self, syndrome):
        """Decode one syndrome of length m."""
        r = self.decode_batch(np.asarray(syndrome)[None, :])
        return DecodeResult(r.errors[0], bool(r.converged[0]), int(r.iterations[0]))
