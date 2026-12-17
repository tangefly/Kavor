"""Fast Triton launch path for FLA kernels.

FLA wraps every Triton kernel in ``Heuristics`` -> ``CachedAutotuner`` ->
``Autotuner``.  Triggered by ``kernel[grid](**kwargs)`` that chain rebuilds
argument dictionaries and the autotune key on every launch (~50-90 us of
Python per kernel, versus ~9 us for a plain Triton launch).  GDN prefill runs
5-7 such kernels per layer, so this overhead alone costs ~0.5 ms/layer.

Once the original path has selected a config for a kernel's
``(key_values, tensor dtypes)`` signature, we cache the resolved launch
keyword arguments and jump straight to ``JITFunction.run`` while the signature
matches.  Shape/dtype changes fall back to the stock autotuner path.
"""

_installed = False


def install() -> None:
    global _installed
    if _installed:
        return
    try:
        from fla.ops.utils.cache import CachedAutotuner
    except Exception:
        return
    if getattr(CachedAutotuner, "_kavor_fast_installed", False):
        _installed = True
        return
    CachedAutotuner._kavor_fast_installed = True

    orig_run = CachedAutotuner.run

    def _signature(self, kwargs):
        try:
            key = tuple(kwargs[k] for k in self.keys)
        except KeyError:
            return None
        dtypes = tuple(
            v.dtype for v in kwargs.values() if hasattr(v, "dtype"))
        return (key, dtypes)

    def fast_run(self, *args, **kwargs):
        if not args:
            fast = getattr(self, "_kavor_fast", None)
            if fast is not None:
                sig = _signature(self, kwargs)
                if sig is not None and sig == fast[0]:
                    return self.fn.run(*args, **kwargs, **fast[1])
        ret = orig_run(self, *args, **kwargs)
        if not args:
            cfg = getattr(self, "best_config", None)
            if cfg is not None and cfg.pre_hook is None:
                sig = _signature(self, kwargs)
                if sig is not None:
                    self._kavor_fast = (sig, cfg.all_kwargs())
        return ret

    CachedAutotuner.run = fast_run
    _installed = True
