"""Bulk row gather from checkpoint files (PLE disk offload).

The n-gram table is ~19 GiB of 128-byte rows spread over the checkpoint
shards.  Reading rows through Python/Numpy is dominated by per-row
interpreter overhead, and serial ``pread`` misses on random pages cost ~0.1 ms
per row.  This module compiles a tiny OpenMP C helper with gcc on first use
(cached under ``~/.cache/kavor``) that issues the ``pread`` calls in parallel
from a thread pool, and falls back to a Python loop when no compiler is
available.
"""

import ctypes
import fcntl
import hashlib
import os
import subprocess
import tempfile

import numpy as np
import torch

_SOURCE = r"""
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdint.h>
#include <unistd.h>

int64_t kavor_ple_pread(uint8_t *dst,
                        const int32_t *fds,
                        const int64_t *file_bases,
                        const int32_t *shard,
                        const int64_t *local,
                        int64_t n,
                        int64_t row_bytes,
                        int32_t nthreads) {
    int64_t error = -1;
    if (nthreads <= 1) {
        // Decode lookups read only a handful of short rows; avoid waking the
        // OpenMP thread team (which burns CPU/spins under host contention).
        for (int64_t i = 0; i < n; ++i) {
            int32_t fd = fds[shard[i]];
            int64_t off = file_bases[shard[i]] + local[i] * (int64_t)row_bytes;
            ssize_t got = pread(fd, dst + i * (int64_t)row_bytes,
                                (size_t)row_bytes, off);
            if (got != (ssize_t)row_bytes && error < 0) error = i;
        }
        return error;
    }
    #ifdef _OPENMP
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    #endif
    for (int64_t i = 0; i < n; ++i) {
        int32_t fd = fds[shard[i]];
        int64_t off = file_bases[shard[i]] + local[i] * (int64_t)row_bytes;
        ssize_t got = pread(fd, dst + i * (int64_t)row_bytes,
                            (size_t)row_bytes, off);
        if (got != (ssize_t)row_bytes) {
            #ifdef _OPENMP
            #pragma omp critical
            #endif
            {
                if (error < 0) error = i;
            }
        }
    }
    return error;
}
"""

_LIB = None
_TRIED = False


def _cache_dir() -> str:
    base = os.environ.get("KAVOR_CACHE_DIR")
    if not base:
        base = os.path.join(os.path.expanduser("~"), ".cache", "kavor")
    path = os.path.join(base, "fast_gather")
    os.makedirs(path, exist_ok=True)
    return path


def _build_library():
    directory = _cache_dir()
    digest = hashlib.sha1(_SOURCE.encode()).hexdigest()[:12]
    so_path = os.path.join(directory, f"fast_gather_{digest}.so")
    if os.path.isfile(so_path):
        return ctypes.CDLL(so_path)
    lock_path = so_path + ".lock"
    with open(lock_path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if os.path.isfile(so_path):
            return ctypes.CDLL(so_path)
        src_path = os.path.join(directory, f"fast_gather_{digest}.c")
        with open(src_path, "w") as f:
            f.write(_SOURCE)
        fd, tmp_so = tempfile.mkstemp(
            prefix="fast_gather_", suffix=".so", dir=directory)
        os.close(fd)
        try:
            subprocess.run(
                ["gcc", "-O3", "-shared", "-fPIC", "-fopenmp", "-o", tmp_so, src_path],
                check=True, capture_output=True)
            os.replace(tmp_so, so_path)
        finally:
            if os.path.exists(tmp_so):
                os.unlink(tmp_so)
    return ctypes.CDLL(so_path)


def _lib():
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    try:
        lib = _build_library()
        lib.kavor_ple_pread.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int32]
        lib.kavor_ple_pread.restype = ctypes.c_int64
        _LIB = lib
    except Exception:
        _LIB = None
    return _LIB


def read_rows(
    dst: torch.Tensor,
    fds: np.ndarray,
    file_bases: np.ndarray,
    shard: np.ndarray,
    local: np.ndarray,
    row_bytes: int,
    nthreads: int | None = None,
) -> None:
    """Fill ``dst`` [n, row_bytes] uint8 with ``n`` rows from shard files.

    ``fds``/``file_bases`` are per-shard file descriptors and byte offsets of
    the shard data in those files; ``shard``/``local`` select each output row.
    """
    n = int(shard.shape[0])
    if n == 0:
        return
    if nthreads is None:
        # Random row reads are latency bound: enough threads to keep NVMe busy
        # without oversubscribing the cores (decode lookups run on rank 0 only;
        # 1024 cold rows: 16 threads 8 ms -> 64 threads 2.4 ms).
        cpus = os.cpu_count() or 16
        if n <= 64:
            nthreads = 1
        elif n <= 256:
            nthreads = min(16, max(2, n // 16))
        elif n <= 4096:
            nthreads = min(64, max(16, cpus * 4))
        else:
            nthreads = min(96, max(16, cpus * 6))
    lib = _lib()
    if lib is not None:
        err = lib.kavor_ple_pread(
            dst.data_ptr(), fds.ctypes.data, file_bases.ctypes.data,
            shard.ctypes.data, local.ctypes.data, n, row_bytes, nthreads)
        if err >= 0:
            s = int(shard[err])
            off = int(file_bases[s]) + int(local[err]) * row_bytes
            raise ValueError(
                f"n-gram 码表分片文件 {os.readlink(f'/proc/self/fd/{int(fds[s])}')} "
                f"在偏移 {off} 处被截断")
        return
    # Fallback: serial pread through Python.
    out = dst.numpy()
    fd_list = fds.tolist()
    base_list = file_bases.tolist()
    shard_list = shard.tolist()
    local_list = local.tolist()
    for i in range(n):
        s = shard_list[i]
        off = base_list[s] + local_list[i] * row_bytes
        got = os.preadv(fd_list[s], [memoryview(out[i])], off)
        if got != row_bytes:
            raise ValueError(f"PLE shard read returned {got} bytes at offset {off}")
