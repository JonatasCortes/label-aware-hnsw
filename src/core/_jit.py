"""Typed entry points to numba, so the compiled kernels keep their signatures.

Compiled kernels are cached in one folder, ``results/.cache/compiled``,
whichever program imports them first (``run.py``, ``plot.py``, the tests or
a worker process), so no program compiles what another already compiled.
The folder is set before numba is imported, since numba reads it once.
"""

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar, cast

COMPILED_CACHE = Path(__file__).resolve().parents[2] / "results" / ".cache" / "compiled"
os.environ.setdefault("NUMBA_CACHE_DIR", str(COMPILED_CACHE))

from numba import njit, prange  # noqa: E402

__all__ = ["kernel", "parallel_kernel", "prange"]

KernelFunction = TypeVar("KernelFunction", bound=Callable[..., Any])


def kernel(function: KernelFunction) -> KernelFunction:
    """Compile a function to machine code with numba.

    The function must work only on numbers and NumPy arrays. The compiled
    code is cached on disk, so each process after the first one loads it
    instead of compiling it again. Floating point sums may be reordered
    (``fastmath``), which lets the compiler use vector instructions in the
    distance loops. Results can differ from plain Python in the last digits.

    Parameters
    ----------
    function : KernelFunction
        Python function to compile.

    Returns
    -------
    KernelFunction
        The compiled function, typed as the original one.
    """
    compiled = njit(cache=True, nogil=True, fastmath=True)(function)
    return cast(KernelFunction, compiled)


def parallel_kernel(function: KernelFunction) -> KernelFunction:
    """Compile a function whose ``prange`` loops run on several threads.

    The number of threads is the number of cores, unless the environment
    variable ``NUMBA_NUM_THREADS`` says otherwise. Unlike ``kernel`` it keeps
    strict floating point rules, so comparisons with very large sentinel
    values stay well defined.

    Parameters
    ----------
    function : KernelFunction
        Python function to compile.

    Returns
    -------
    KernelFunction
        The compiled function, typed as the original one.
    """
    compiled = njit(cache=True, nogil=True, parallel=True)(function)
    return cast(KernelFunction, compiled)
