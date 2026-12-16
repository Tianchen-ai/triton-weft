import os
import re
import subprocess
from pathlib import Path
from setuptools import find_packages, setup


def _version(base: str = "0.2.1") -> str:
    env_sfx = os.environ.get("TRITON_WHEEL_VERSION_SUFFIX")
    if env_sfx is not None:
        return f"{base}{env_sfx}"
    for key in ("CI_RELEASE_BUILD", "RELEASE_BUILD", "WEFT_RELEASE_BUILD"):
        if os.environ.get(key, "").strip() in ("1", "true", "TRUE", "yes", "ON"):
            return base
    here = Path(__file__).resolve().parent
    pkg_info = here / "PKG-INFO"
    if not (here / ".git").exists() and pkg_info.is_file():
        m = re.search(r"(?m)^Version:\s*(\S+)\s*$", pkg_info.read_text(encoding="utf-8", errors="replace"))
        if m:
            return m.group(1)
        return base
    try:
        branch = subprocess.check_output(
            ["git", "-C", str(here), "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if branch.startswith("release"):
            return base
        sha = subprocess.check_output(
            ["git", "-C", str(here), "rev-parse", "--short=8", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if sha:
            return f"{base}+git{sha}"
    except Exception:
        pass
    return base


setup(
    name="triton-weft",
    version=_version(),
    packages=find_packages(where="python", include=["triton_weft*"]),
    package_dir={"": "python"},
    include_package_data=True,
    exclude_package_data={
        "": ["__pycache__", "__pycache__/*", "*.py[cod]"],
    },
    install_requires=["weft-core>=0.2.1,<0.3"],
    entry_points={
        "triton_weft.backends": ["weft = triton_weft.backends.weft"],
    },
    python_requires=">=3.10",
    zip_safe=False,
)
