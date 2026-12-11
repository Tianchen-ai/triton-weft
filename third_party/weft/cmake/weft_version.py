"""PEP 440 release / +git<sha> version provider for weft-core."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
from typing import Any, Mapping

__all__ = ["dynamic_metadata"]


def dynamic_metadata(
    field: str,
    settings: Mapping[str, Any],
    _project: Mapping[str, Any] | None = None,
) -> str:
    if field != "version":
        raise ValueError(f"Unsupported dynamic metadata field: {field!r}")
    base = str((settings or {}).get("version", "0.2.1")).strip()
    for key in ("CI_RELEASE_BUILD", "RELEASE_BUILD", "WEFT_RELEASE_BUILD"):
        if os.environ.get(key, "").strip() in ("1", "true", "TRUE", "yes", "ON"):
            return base
    root = Path(__file__).resolve().parents[1]
    pkg_info = root / "PKG-INFO"
    if not (root / ".git").exists() and not (root.parents[1] / ".git").exists() and pkg_info.is_file():
        m = re.search(r"(?m)^Version:\s*(\S+)\s*$", pkg_info.read_text(encoding="utf-8", errors="replace"))
        if m:
            return m.group(1)
        return base
    try:
        branch = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if branch.startswith("release"):
            return base
        sha = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--short=8", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if sha:
            return f"{base}+git{sha}"
    except Exception:
        pass
    return base
