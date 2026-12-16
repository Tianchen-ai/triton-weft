"""Target-native compilation: RISC-V intrinsic C or x86 LLVM IR."""
from dataclasses import asdict, dataclass, field
from pathlib import Path
import os
import json
import platform
import re
import shutil
import subprocess
import tempfile

from .openmp import (
    ensure_isolated_openmp,
    find_isolated_bundle,
    inspect_elf_openmp,
    is_elf_file,
)


def _resolve_tool(name):
    wrappers = {"ccache", "distcc", "sccache"}
    if os.sep not in name and (os.altsep is None or os.altsep not in name):
        for entry in os.environ.get("PATH", "").split(os.pathsep):
            if not entry:
                continue
            candidate = shutil.which(name, path=entry)
            if candidate is None:
                continue
            resolved = Path(candidate).resolve(strict=True)
            if resolved.name not in wrappers:
                return str(resolved)
    found = shutil.which(name)
    if found is None:
        return None
    resolved = Path(found).resolve(strict=True)
    return str(found if resolved.name in wrappers else resolved)


def native_gcc_runtime(abi):
    """Describe the installed C runtime inputs; Clang remains the compiler."""
    gcc = _resolve_tool("gcc")
    if gcc is None:
        return ()  # Clang can also discover runtime-only installations.
    triple = subprocess.run([gcc, "-dumpmachine"], check=True, capture_output=True, text=True).stdout.strip()
    if not triple.startswith("riscv64"):
        raise ValueError(f"native GCC runtime provider targets {triple}, expected riscv64; configure toolchain explicitly")
    def locate(name):
        spelling = subprocess.run([gcc, f"-mabi={abi}", f"-print-file-name={name}"],
                                  check=True, capture_output=True, text=True).stdout.strip()
        if spelling == name or not Path(spelling).is_absolute():
            raise FileNotFoundError(f"native GCC cannot locate {name}; configure the target runtime in toolchain.cflags")
        return Path(spelling).resolve(strict=True)
    library = locate("libgcc.a")
    startup = locate("crtbeginS.o")
    if library.parent != startup.parent:
        raise ValueError("GCC runtime and shared startup files use different installations; configure toolchain explicitly")
    return ("--gcc-install-dir=" + str(library.parent),)


def gcc_runtime_identity(flags, abi):
    installation = None
    for position, flag in enumerate(flags):
        if flag.startswith("--gcc-install-dir="):
            installation = flag.partition("=")[2]
        elif flag == "--gcc-install-dir":
            if position + 1 == len(flags):
                raise ValueError("--gcc-install-dir needs an installation directory")
            installation = flags[position + 1]
    if installation is None:
        return None
    root = Path(installation).resolve(strict=True)
    inputs = {}
    for name in ("libgcc.a", "crtbeginS.o", "crtendS.o"):
        path = root / name
        if path.is_file():
            stat = path.stat()
            inputs[name] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        else:
            inputs[name] = None
    return {"installation": str(root), "abi": abi, "inputs": inputs}


def _has_explicit_openmp(cflags, ldflags, runtime_files):
    for flag in (*cflags, *ldflags):
        if flag.startswith(("-fopenmp=", "-lomp", "-liomp", "-lgomp", "-lwmp")):
            return True
        name = Path(flag).name
        if name.startswith(("libomp.", "libwmp.", "libiomp", "libgomp.")):
            return True
    return any(
        Path(entry).name.startswith(("libomp", "libwmp", "libiomp", "libgomp"))
        for entry in runtime_files
    )


def _discover_external_openmp(cc, version_text, target_triple, target, sysroot):
    match = re.search(r"clang version (\d+)\.", version_text, re.IGNORECASE)
    major = int(match.group(1)) if match else 0
    needs_deinit = major >= 19

    cc_path = Path(cc).resolve()
    cc_prefix = cc_path.parent.parent
    cmd_base = [cc, f"--target={target_triple}"]
    if target.arch != "x86_64":
        cmd_base.append(f"-mabi={target.abi}")
    if sysroot:
        cmd_base.append(f"--sysroot={sysroot}")

    res = subprocess.run([*cmd_base, "-print-resource-dir"], capture_output=True, text=True)
    resource_dir = Path(res.stdout.strip()) if res.returncode == 0 and res.stdout.strip() else None

    sibling_omp = cc_prefix.parent / "openmp"
    bundled_prefix = Path(__file__).resolve().parent
    allow_bundled_fallback = not sysroot and platform.machine() == target.arch

    inc_candidates = []
    if resource_dir and resource_dir.is_dir():
        inc_candidates.append(resource_dir / "include")
    inc_candidates.append(cc_prefix / "include")
    if (cc_prefix / "lib" / "clang").is_dir():
        inc_candidates.extend(sorted((cc_prefix / "lib" / "clang").glob("*/include"), reverse=True))
    if sibling_omp.is_dir():
        inc_candidates.append(sibling_omp / "include")
        inc_candidates.extend(p.parent for p in sorted(sibling_omp.rglob("omp.h")))
    if sysroot:
        inc_candidates.append(Path(sysroot) / "usr" / "include")
    if allow_bundled_fallback:
        inc_candidates.append(bundled_prefix / "include")

    omp_inc = next((d.resolve() for d in inc_candidates if (d / "omp.h").is_file()), None)

    expected_machine = 62 if target.arch == "x86_64" else 243
    dir_candidates = []
    if resource_dir and resource_dir.is_dir():
        dir_candidates.extend([
            resource_dir / "lib" / target_triple,
            resource_dir / "lib" / f"{target.arch}-unknown-linux-gnu",
            resource_dir / "lib" / "linux",
            resource_dir / "lib",
        ])
    dir_candidates.extend([
        cc_prefix / "lib" / target_triple,
        cc_prefix / "lib" / f"{target.arch}-unknown-linux-gnu",
        cc_prefix / "lib",
        cc_prefix / "lib64",
    ])
    if sibling_omp.is_dir():
        dir_candidates.extend([
            sibling_omp / "lib" / target_triple,
            sibling_omp / "lib",
            sibling_omp / "lib64",
        ])

    file_candidates = []
    seen_files = set()

    def add_candidate(path: Path, tier: int):
        try:
            if not path.is_file():
                return
            bundle_dso = find_isolated_bundle(path.parent, target.arch)
            if bundle_dso is not None:
                real = bundle_dso.resolve()
                is_bundle = True
            else:
                if not is_elf_file(path):
                    return
                real = path.resolve()
                is_bundle = False
        except OSError:
            return
        if real in seen_files:
            return
        info = inspect_elf_openmp(real)
        if not info or info["machine"] != expected_machine:
            return
        defined = info["defined"]
        has_fork = "__kmpc_fork_call" in defined or "__wmpc_fork_call" in defined
        if not has_fork:
            return
        has_deinit = "__kmpc_dispatch_deinit" in defined or "__wmpc_dispatch_deinit" in defined
        meets_abi = (not needs_deinit) or has_deinit
        seen_files.add(real)
        file_candidates.append(((0 if meets_abi else 1, tier), real, is_bundle))

    for directory in dir_candidates:
        if directory.is_dir():
            bundle = find_isolated_bundle(directory, target.arch)
            if bundle is not None:
                add_candidate(bundle, 0)
            for pattern in ("libomp.so", "libomp.so.*", "libomp-*.so*"):
                for match_path in sorted(directory.glob(pattern)):
                    add_candidate(match_path, 0)

    for query in ("libomp.so", "libomp.so.5"):
        printed = subprocess.run([*cmd_base, f"-print-file-name={query}"], capture_output=True, text=True)
        if printed.returncode == 0:
            spelling = printed.stdout.strip()
            if spelling and spelling != query and Path(spelling).is_absolute():
                add_candidate(Path(spelling), 1)

    if allow_bundled_fallback and (bundled_prefix / "lib").is_dir():
        bundle = find_isolated_bundle(bundled_prefix / "lib", target.arch)
        if bundle is not None:
            add_candidate(bundle, 2)
        for match_path in sorted((bundled_prefix / "lib").glob("libomp*.so*")):
            add_candidate(match_path, 2)

    if not file_candidates:
        return omp_inc, None, None

    file_candidates.sort(key=lambda item: item[0])
    _score, selected_dso, already_bundle = file_candidates[0]
    if already_bundle:
        return omp_inc, selected_dso.parent, selected_dso

    isolated_dir, isolated_dso = ensure_isolated_openmp(
        selected_dso,
        cc,
        target.arch,
        target_triple=target_triple,
        target_abi=target.abi,
        sysroot=sysroot,
    )
    return omp_inc, isolated_dir, isolated_dso


@dataclass(frozen=True)
class Toolchain:
    cc: str
    target: str
    sysroot: str
    cflags: tuple = ()
    ldflags: tuple = ()
    sysroot_identity: str = ""
    runtime_files: dict = field(default_factory=dict)
    identity: dict = field(default_factory=dict)

    @classmethod
    def resolve(cls, configuration, target):
        values = dict(configuration)
        x86 = target.arch == "x86_64"
        bundled_compiler = False
        omp_header_path = None
        allowed = cls.__dataclass_fields__.keys()
        if values.keys() - allowed:
            raise ValueError(f"unknown toolchain fields: {sorted(values.keys() - allowed)}")
        for name in ("cflags", "ldflags"):
            flags = values.get(name, ())
            if isinstance(flags, str) or any(not isinstance(flag, str) for flag in flags):
                raise TypeError(f"toolchain.{name} must be a sequence of arguments")
            values[name] = tuple(flags)
        if "cc" not in values:
            configured = os.environ.get("WEFT_CORE_CC", os.environ.get("TRITON_WEFT_CC"))
            bundled = Path(__file__).with_name("bin") / "clang"
            if configured:
                values["cc"] = configured
            elif bundled.is_file():
                bundled_compiler = True
                values["cc"] = str(bundled)
                prefix = bundled.parent.parent
                if (prefix / "include" / "omp.h").is_file():
                    omp_header_path = (prefix / "include" / "omp.h").resolve()
                values["cflags"] += ("-I" + str(prefix / "include"),)
                values["ldflags"] += ("-L" + str(prefix / "lib"), "-Wl,-rpath,$ORIGIN/lib", "-Wl,--gc-sections")
                libraries = sorted((prefix / "lib").glob("lib*mp*.so*"))
                bundled_libraries = {
                    "lib/" + path.name: str(path)
                    for path in libraries
                    if path.name.startswith(("libwmp.so", "libwmp-", "libomp.so", "libomp-"))
                    and is_elf_file(path)
                }
                values["runtime_files"] = {**bundled_libraries, **values.get("runtime_files", {})}
            else:
                raise RuntimeError("native toolchain is not configured; set toolchain.cc or WEFT_CORE_CC")
        cc = _resolve_tool(values["cc"])
        if cc is None:
            raise FileNotFoundError(f"compiler is not executable: {values['cc']}")
        values["cc"] = cc
        values.setdefault("target", "x86_64-linux-gnu" if x86 else "riscv64-linux-gnu")
        values.setdefault("sysroot", "")
        if not values["target"].startswith(target.arch + "-"):
            raise ValueError(f"the {target.arch} backend requires a matching toolchain target")
        if platform.machine() != target.arch and not values["sysroot"]:
            raise ValueError("cross compilation requires an explicit target sysroot")
        explicit_runtime = any(flag.startswith(("--gcc-", "--sysroot", "-rtlib=", "--rtlib="))
                               for flag in (*values["cflags"], *values["ldflags"]))
        if bundled_compiler and platform.machine() == "riscv64" and not values["sysroot"] and not explicit_runtime:
            values["cflags"] += native_gcc_runtime(target.abi)
        for flag in (*values["cflags"], *values["ldflags"]):
            if x86 and flag.startswith("-m") and flag != "-mllvm" and not flag.startswith(("-march=", "-mtune=")):
                raise ValueError("x86 ISA features must come from CPUTarget.march, not toolchain feature flags")
            if x86 and flag.startswith(("--target", "-target")):
                raise ValueError("select the x86 target with toolchain.target, not toolchain.cflags")
            if flag.startswith("-march=") and flag != f"-march={target.march}":
                raise ValueError("toolchain ISA flags disagree with the compiler target")
            if flag.startswith("-mabi=") and flag != f"-mabi={target.abi}":
                raise ValueError("toolchain ABI flags disagree with the compiler target")
            if flag.startswith("-mrvv-vector-bits=") and flag != f"-mrvv-vector-bits={target.vlen_bits}":
                raise ValueError("toolchain vector length disagrees with the compiler target")
        vector_bits = f"-mrvv-vector-bits={target.vlen_bits}"
        if not x86 and not any(flag in ("-fslp-vectorize", "-fno-slp-vectorize") for flag in values["cflags"]):
            # RVV intrinsics already implement the selected physical packets.
            # Repacking unrelated scalar replicas through SLP adds unplanned
            # broadcasts, inserts and VTYPE changes at the terminal C boundary.
            values["cflags"] = ("-fno-slp-vectorize", *values["cflags"])
        if not x86 and vector_bits not in values["cflags"]:
            # Physical layouts and runtime checks already require this VLEN.
            # Carry the same fact into native codegen instead of discarding it
            # at the intrinsic C boundary.
            values["cflags"] += (vector_bits,)
        if values["sysroot"]:
            root = Path(values["sysroot"]).resolve(strict=True)
            if not root.is_dir():
                raise ValueError("toolchain.sysroot must be a directory")
            if not values.get("sysroot_identity"):
                raise ValueError("a cross sysroot needs its explicit SDK identity")
            values["sysroot"] = str(root)
        version = subprocess.run([values["cc"], "--version"], check=True, capture_output=True, text=True).stdout
        if "clang" not in version.lower():
            raise ValueError("this backend requires a Clang toolchain")
        targets = subprocess.run([values["cc"], "--print-targets"], check=True, capture_output=True, text=True).stdout
        if ("x86-64" if x86 else "riscv64") not in targets:
            raise ValueError(f"the selected Clang has no {target.arch} code generator: {values['cc']}")
        if not bundled_compiler and platform.machine() == "riscv64" and not values["sysroot"] and not explicit_runtime:
            probe = subprocess.run(
                [values["cc"], f"--target={values['target']}", f"-mabi={target.abi}", "-print-file-name=crtbeginS.o"],
                capture_output=True, text=True,
            )
            if probe.returncode != 0 or not Path(probe.stdout.strip()).is_absolute():
                values["cflags"] += native_gcc_runtime(target.abi)
        if not bundled_compiler and not _has_explicit_openmp(
            values["cflags"], values["ldflags"], values.get("runtime_files", {})
        ):
            omp_inc, omp_libdir, omp_dso = _discover_external_openmp(
                values["cc"], version, values["target"], target, values["sysroot"]
            )
            if omp_inc is not None:
                inc_flag = f"-I{omp_inc}"
                if inc_flag not in values["cflags"]:
                    values["cflags"] += (inc_flag,)
                if (omp_inc / "omp.h").is_file():
                    omp_header_path = (omp_inc / "omp.h").resolve()
            if omp_libdir is not None and omp_dso is not None:
                values["ldflags"] += (
                    f"-L{omp_libdir}",
                    f"-Wl,-rpath,$ORIGIN/lib:{omp_libdir}",
                    "-Wl,--gc-sections",
                )
                values["runtime_files"] = {
                    f"lib/{omp_dso.name}": str(omp_dso),
                    **values.get("runtime_files", {}),
                }
        stat = Path(cc).stat()
        omp_header_id = None
        if omp_header_path is not None and omp_header_path.is_file():
            hst = omp_header_path.stat()
            omp_header_id = {"path": str(omp_header_path), "size": hst.st_size, "mtime_ns": hst.st_mtime_ns}
        values["identity"] = {"version": version, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                              "sysroot": values["sysroot"],
                              "sysroot_identity": values.get("sysroot_identity", ""),
                              "cflags": list(values["cflags"]),
                              "ldflags": list(values["ldflags"]),
                              "openmp_header": omp_header_id,
                              "native_runtime": gcc_runtime_identity((*values["cflags"], *values["ldflags"]), target.abi),
                              "environment": {key: os.environ.get(key) for key in
                                              ("PATH", "CPATH", "C_INCLUDE_PATH", "LIBRARY_PATH", "COMPILER_PATH",
                                               "GCC_EXEC_PREFIX")}}
        dependencies = {}
        for name, source in values.get("runtime_files", {}).items():
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts or relative.parent == Path('.'):
                raise ValueError("runtime files must use relative library subdirectories")
            path = Path(source).resolve(strict=True)
            info = path.stat()
            dependencies[name] = {"path": str(path), "size": info.st_size, "mtime_ns": info.st_mtime_ns}
        values["identity"]["runtime_files"] = dependencies
        return cls(**values)

    def to_dict(self):
        return asdict(self)

    def compile(self, source, metadata, target, directory):
        from .launcher import launch_source
        with tempfile.TemporaryDirectory(prefix="native-", dir=directory) as temporary:
            root = Path(temporary)
            x86 = target.arch == "x86_64"
            kernel = root / ("kernel.ll" if x86 else "kernel.c")
            launcher = root / "launcher.c"
            output = root / "kernel.so"
            kernel.write_text(source)
            launcher.write_text(launch_source(metadata["kernel_abi"]))
            target_flags = [] if x86 else [f"-mabi={target.abi}"]
            march = target.march
            if x86:
                from .compiler import x86_target_capabilities
                facts = x86_target_capabilities(target.march, target.abi, target.vlen_bits)
                march = facts["target"]["llvm_cpu"]
                target_flags = [f"-m{feature}" for feature in target.march.split("+")[1:]]
            command = [self.cc, f"--target={self.target}", f"-march={march}", *target_flags,
                       "-O3", "-ffp-contract=fast", "-std=gnu11", "-fPIC", "-shared", "-fopenmp",
                       "-Wl,-Bsymbolic-functions"]
            if self.sysroot:
                command += [f"--sysroot={self.sysroot}"]
            # resolve() has already checked redundant ISA flags against the
            # target. Spell the validated x86 profile/features once for Clang.
            cflags, ldflags = self.cflags, self.ldflags
            if x86:
                redundant = f"-march={target.march}"
                cflags = tuple(flag for flag in cflags if flag != redundant)
                ldflags = tuple(flag for flag in ldflags if flag != redundant)
                if metadata["kernel_abi"].get("uses_onednn_brgemm"):
                    bundled_root = Path(__file__).resolve().parent
                    bundled_dnnl = str(bundled_root) if (bundled_root / "lib" / "libdnnl.so.3").is_file() else None
                    onednn_root = (os.environ.get("WEFT_ONEDNN_ROOT")
                                   or metadata["kernel_abi"].get("onednn_root")
                                   or bundled_dnnl)
                    if not onednn_root:
                        raise ValueError("oneDNN kernel requires WEFT_ONEDNN_ROOT or an ABI installation prefix")
                    onednn_inc = Path(onednn_root) / "include"
                    libdirs = [Path(onednn_root) / subdir for subdir in ("lib", "lib64")]
                    onednn_lib = next((path / name for path in libdirs
                                       for name in ("libdnnl.so.3", "libdnnl.so") if (path / name).is_file()), None)
                    if onednn_lib is None:
                        raise FileNotFoundError(f"libdnnl.so.3 missing under {onednn_root}/{{lib,lib64}}")
                    cflags = (*cflags, f"-I{onednn_inc}")
                    ldflags = (*ldflags, str(onednn_lib), f"-Wl,-rpath,{onednn_lib.parent}")
            command += [*cflags, str(kernel), str(launcher), "-lm", *ldflags, "-o", str(output)]
            result = subprocess.run(command, capture_output=True, text=True,
                                    env={**os.environ, "TMPDIR": str(root)})
            metadata["native_build"] = {"toolchain": self.to_dict(), "language": "llvm-ir" if x86 else "gnu11", "optimization": "O3",
                                        "command": command}
            if result.returncode:
                from .compiler import CompilationError
                raise CompilationError(json.dumps({
                    "kind": "weft-compilation-failure", "stage": "native-compilation",
                    "pass": "clang", "category": "toolchain-error",
                    "pipeline": metadata["compilation"]["pipeline"],
                    "native_build": metadata["native_build"],
                    "exit_code": result.returncode,
                    "diagnostics": [{"severity": "error", "location": self.cc,
                                     "message": result.stderr.strip() or result.stdout.strip(),
                                     "notes": []}],
                }))
            metadata["runtime_files"] = dict(self.runtime_files)
            return output.read_bytes()
