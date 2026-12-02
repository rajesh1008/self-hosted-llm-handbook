"""A toy of lazy evaluation (Chapter 13): what MLX's deferred graph means for timing and memory.

MLX records operations and computes nothing until mx.eval() (or printing, .item(), conversion to NumPy, saving)
asks for a result (MLX documentation, "Lazy evaluation", S-0181). This toy does the same with NumPy underneath:
LazyArray records an op; evaluate() runs the graph; a counter records how many buffers were materialised and the
peak bytes alive. It exists to show two consequences that catch people new to MLX:

1. A timer around an un-evaluated operation measures graph building, not arithmetic.
2. Parameters that are created lazily and then replaced by loaded weights never occupy memory, so loading
   16-bit weights into a lazily built model peaks near the 16-bit size, where an eager float32 initialisation
   followed by loading would peak near the float32 size (the documentation says "about half").
"""
from __future__ import annotations
import numpy as np


class Tracker:
    def __init__(self):
        self.alive = 0; self.peak = 0; self.materialised = 0; self.ops_run = 0

    def alloc(self, nbytes):
        self.alive += nbytes; self.materialised += 1; self.peak = max(self.peak, self.alive)

    def free(self, nbytes):
        self.alive -= nbytes


class LazyArray:
    def __init__(self, tracker, fn=None, inputs=(), value=None, nbytes=0):
        self.t, self.fn, self.inputs, self.value, self.nbytes = tracker, fn, inputs, value, nbytes

    @staticmethod
    def leaf(tracker, value):
        tracker.alloc(value.nbytes)
        return LazyArray(tracker, value=value, nbytes=value.nbytes)

    def _op(self, fn, *others):
        return LazyArray(self.t, fn=fn, inputs=(self, *others))

    def __matmul__(self, o):
        return self._op(np.matmul, o)

    def __add__(self, o):
        return self._op(np.add, o)

    def tanh(self):
        return self._op(np.tanh)

    def evaluate(self):
        if self.value is None:
            args = [x.evaluate() for x in self.inputs]
            self.value = self.fn(*args); self.nbytes = self.value.nbytes
            self.t.alloc(self.nbytes); self.t.ops_run += 1
        return self.value


def graph_size(a, seen=None):
    seen = seen if seen is not None else set()
    if id(a) in seen:
        return 0
    seen.add(id(a))
    return 1 + sum(graph_size(x, seen) for x in a.inputs)


def init_then_load_peak(param_counts, eager_dtype_bytes=4, load_dtype_bytes=2, lazy=False):
    """Peak bytes when a model's parameters are initialised and then replaced, one tensor at a time, by loaded
    weights. Eager: every parameter exists at eager_dtype_bytes before loading starts; each load allocates the new
    tensor before the old one is freed. Lazy: initial values are never materialised."""
    t = Tracker()
    if not lazy:
        for n in param_counts:
            t.alloc(n * eager_dtype_bytes)
    for n in param_counts:
        t.alloc(n * load_dtype_bytes)
        if not lazy:
            t.free(n * eager_dtype_bytes)
    return t.peak
