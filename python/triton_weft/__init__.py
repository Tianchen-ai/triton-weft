"""isort:skip_file"""
try:
    from importlib.metadata import version as _pkg_version

    __version__ = _pkg_version("triton-weft")
except Exception:
    __version__ = "0.2.1"
from ._weft_version import __version__ as __weft_version__

# ---------------------------------------
# Note: import order is significant here.

# submodules
from .runtime import (
    autotune,
    Config,
    heuristics,
    JITFunction,
    KernelInterface,
    reinterpret,
    TensorWrapper,
    OutOfResources,
    InterpreterError,
    MockTensor,
)
from .runtime.jit import constexpr_function, jit
from .runtime._async_compile import AsyncCompileMode, FutureKernel
from .compiler import compile, CompilationError
from .errors import TritonError
from .runtime._allocation import set_allocator

from . import language
from .language.weft.declarations import encoding, derive, overloads
from .runtime.weft.artifact import load
from .runtime.package import Package
from . import testing
from . import tools
from . import cpu

must_use_result = language.core.must_use_result
aggregate = language.core._aggregate

__all__ = [
    "AsyncCompileMode",
    "aggregate",
    "autotune",
    "cdiv",
    "CompilationError",
    "compile",
    "cpu",
    "encoding",
    "derive",
    "overloads",
    "Config",
    "constexpr_function",
    "FutureKernel",
    "heuristics",
    "InterpreterError",
    "jit",
    "JITFunction",
    "KernelInterface",
    "language",
    "load",
    "MockTensor",
    "must_use_result",
    "next_power_of_2",
    "OutOfResources",
    "Package",
    "reinterpret",
    "runtime",
    "set_allocator",
    "TensorWrapper",
    "TritonError",
    "testing",
    "tools",
]

# -------------------------------------
# misc. utilities that  don't fit well
# into any specific module
# -------------------------------------


@constexpr_function
def cdiv(x: int, y: int):
    return (x + y - 1) // y


@constexpr_function
def next_power_of_2(n: int):
    """Return the smallest power of 2 greater than or equal to n"""
    n -= 1
    n |= n >> 1
    n |= n >> 2
    n |= n >> 4
    n |= n >> 8
    n |= n >> 16
    n |= n >> 32
    n += 1
    return n
