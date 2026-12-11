"""Shared Canonical compiler and native execution support for embedded DSLs.

This package deliberately provides no Python parser, JIT decorator or tuner.
The embedding language owns those services.
"""

try:
    from importlib.metadata import version as _pkg_version

    __version__ = _pkg_version("weft-core")
except Exception:
    __version__ = "0.2.1"


def sdk_path():
    from pathlib import Path
    return Path(__file__).resolve().parent


from .compile_ir import compile_weftir

__all__ = ["__version__", "compile_weftir", "sdk_path"]
