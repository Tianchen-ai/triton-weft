"""Isolate Weft's OpenMP runtime from process-global libomp.so.5 symbols."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

_EM_X86_64 = 62
_EM_RISCV = 243
_EXPECTED_MACHINE = {"x86_64": _EM_X86_64, "riscv64": _EM_RISCV}

_SYMBOL_PREFIX_MAP = (
    ("___kmp", "___wmp"),
    ("__kmp", "__wmp"),
    ("kmp", "wmp"),
    ("omp", "vmp"),
    ("llvm_omp", "llvm_vmp"),
    ("GOMP", "WOMP"),
)


def _gnu_hash(name: bytes) -> int:
    h = 5381
    for b in name:
        h = ((h << 5) + h + b) & 0xFFFFFFFF
    return h


def _sysv_hash(name: bytes) -> int:
    h = 0
    for b in name:
        h = ((h << 4) + b) & 0xFFFFFFFF
        g = h & 0xF0000000
        if g:
            h ^= g >> 24
        h &= ~g & 0xFFFFFFFF
    return h


def rename_openmp_symbol(name: str) -> str:
    for old, new in _SYMBOL_PREFIX_MAP:
        if name.startswith(old):
            return new + name[len(old):]
    return name


def is_elf_file(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return handle.read(4) == b"\x7fELF"
    except OSError:
        return False


def inspect_elf_openmp(path: Path) -> dict | None:
    """Return ELF64 machine, SONAME, and defined dynamic symbol set, or None."""
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if len(raw) < 64 or raw[:4] != b"\x7fELF" or raw[4] != 2 or raw[5] != 1:
        return None
    e_type, e_machine = struct.unpack_from("<HH", raw, 16)
    if e_type != 3:  # ET_DYN
        return None
    e_shoff = struct.unpack_from("<Q", raw, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", raw, 58)
    if not e_shoff or e_shnum == 0 or e_shstrndx >= e_shnum:
        return None
    shdrs = [
        struct.unpack_from("<IIQQQQIIQQ", raw, e_shoff + i * e_shentsize)
        for i in range(e_shnum)
    ]
    shstr_s = shdrs[e_shstrndx]
    shstr = raw[shstr_s[4]:shstr_s[4] + shstr_s[5]]
    secs = {}
    for s in shdrs:
        end = shstr.find(0, s[0])
        if end != -1:
            secs[shstr[s[0]:end].decode("latin1")] = s
    if ".dynsym" not in secs or ".dynstr" not in secs or ".dynamic" not in secs:
        return None
    dynsym_s = secs[".dynsym"]
    dynstr_s = secs[".dynstr"]
    dynamic_s = secs[".dynamic"]
    dynstr = raw[dynstr_s[4]:dynstr_s[4] + dynstr_s[5]]

    def read_str(off: int) -> str:
        end = dynstr.find(0, off)
        return dynstr[off:end].decode("latin1") if end != -1 else ""

    soname = ""
    for pos in range(dynamic_s[4], dynamic_s[4] + dynamic_s[5], 16):
        d_tag, d_val = struct.unpack_from("<qQ", raw, pos)
        if d_tag == 0:
            break
        if d_tag == 14:  # DT_SONAME
            soname = read_str(d_val)

    defined = set()
    nsyms = dynsym_s[5] // 24
    for i in range(nsyms):
        st_name, _st_info, _st_other, st_shndx, _st_val, _st_sz = struct.unpack_from(
            "<IBBHQQ", raw, dynsym_s[4] + i * 24
        )
        if st_shndx != 0 and st_name:
            defined.add(read_str(st_name))
    return {"machine": e_machine, "soname": soname, "defined": defined}


def find_isolated_bundle(directory: Path, arch: str) -> Path | None:
    """If directory already holds an isolated Weft OpenMP bundle, return its DSO."""
    expected_machine = _EXPECTED_MACHINE.get(arch)
    script = directory / "libomp.so"
    stubs = directory / "libwmp_stubs.o"
    if not script.is_file() or is_elf_file(script) or not stubs.is_file():
        return None
    for candidate in sorted(directory.glob("libwmp.so*")):
        if candidate.is_file():
            info = inspect_elf_openmp(candidate)
            if info and (expected_machine is None or info["machine"] == expected_machine):
                return candidate
    return None


def isolate_openmp_library(
    source_dso: Path,
    output_dir: Path,
    cc: str,
    arch: str,
    *,
    target_triple: str = "",
    target_abi: str = "",
    sysroot: str = "",
    strip_tool: str = "",
) -> Path:
    """Create an isolated OpenMP runtime DSO (libwmp.so*) and libomp.so linker script.

    Defined OpenMP symbols in .dynsym are renamed in-place so neither DT_SONAME
    nor global symbol lookup in glibc ld.so collides with a preloaded RTLD_GLOBAL
    libomp.so.5 (such as PyTorch's OpenMP runtime). Hidden PIC jump stubs in
    libwmp_stubs.o redirect -fopenmp calls inside linked kernels at link time.
    """
    real_source = Path(source_dso).resolve(strict=True)
    existing = find_isolated_bundle(real_source.parent, arch)
    if existing is not None and real_source.parent.resolve() == Path(output_dir).resolve():
        return existing

    data = bytearray(real_source.read_bytes())
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError(f"OpenMP runtime is not a 64-bit little-endian ELF shared library: {real_source}")

    e_machine = struct.unpack_from("<H", data, 18)[0]
    expected_machine = _EXPECTED_MACHINE.get(arch)
    if expected_machine is not None and e_machine != expected_machine:
        raise ValueError(f"OpenMP library ELF machine {e_machine} does not match {arch}: {real_source}")

    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    shdrs = [
        list(struct.unpack_from("<IIQQQQIIQQ", data, e_shoff + i * e_shentsize))
        for i in range(e_shnum)
    ]
    shstr = bytes(data[shdrs[e_shstrndx][4]:shdrs[e_shstrndx][4] + shdrs[e_shstrndx][5]])
    secs = {
        shstr[s[0]:shstr.find(0, s[0])].decode("latin1"): (idx, s)
        for idx, s in enumerate(shdrs)
    }

    _, dynsym_s = secs[".dynsym"]
    _, dynstr_s = secs[".dynstr"]
    _, dynamic_s = secs[".dynamic"]
    dynstr_off, dynstr_sz = dynstr_s[4], dynstr_s[5]
    dynstr = bytearray(data[dynstr_off:dynstr_off + dynstr_sz])

    def read_str(off: int) -> str:
        return dynstr[off:dynstr.find(0, off)].decode("latin1")

    soname_off = None
    for pos in range(dynamic_s[4], dynamic_s[4] + dynamic_s[5], 16):
        d_tag, d_val = struct.unpack_from("<qQ", data, pos)
        if d_tag == 0:
            break
        if d_tag == 14:  # DT_SONAME
            soname_off = d_val

    if soname_off is not None:
        old_soname = read_str(soname_off)
        if old_soname.startswith("libwmp"):
            new_soname = old_soname
        elif "omp" in old_soname:
            new_soname = old_soname.replace("omp", "wmp", 1)
        else:
            raise ValueError(f"unexpected OpenMP DT_SONAME {old_soname!r} in {real_source}")
    else:
        old_soname = ""
        new_soname = "libwmp.so"

    nsyms = dynsym_s[5] // 24
    old_vers = [0] * nsyms
    if ".gnu.version" in secs:
        _, ver_s = secs[".gnu.version"]
        old_vers = [struct.unpack_from("<H", data, ver_s[4] + i * 2)[0] for i in range(nsyms)]

    syms = []
    protected_ranges = set()
    for i in range(nsyms):
        sym = list(struct.unpack_from("<IBBHQQ", data, dynsym_s[4] + i * 24))
        name = read_str(sym[0])
        syms.append([i, sym, name])
        st_type = sym[1] & 0xF
        st_shndx = sym[3]
        if st_shndx == 0 or (st_type == 1 and sym[4] == 0 and sym[5] == 0) or st_type == 3:
            for bpos in range(sym[0], sym[0] + len(name) + 1):
                protected_ranges.add(bpos)

    for pos in range(dynamic_s[4], dynamic_s[4] + dynamic_s[5], 16):
        d_tag, d_val = struct.unpack_from("<qQ", data, pos)
        if d_tag == 0:
            break
        if d_tag == 1:  # DT_NEEDED
            nm = read_str(d_val)
            for bpos in range(d_val, d_val + len(nm) + 1):
                protected_ranges.add(bpos)

    if soname_off is not None and new_soname != old_soname:
        for k, ch in enumerate(new_soname.encode("latin1")):
            if dynstr[soname_off + k] != ch:
                if (soname_off + k) in protected_ranges:
                    raise ValueError(f"DT_SONAME overlaps protected dynstr range in {real_source}")
                dynstr[soname_off + k] = ch

    func_forwards = []
    seen_new = set()
    for entry in syms:
        i, sym, name = entry
        st_type = sym[1] & 0xF
        st_bind = sym[1] >> 4
        st_shndx = sym[3]
        if st_shndx == 0 or not name or (st_type == 1 and sym[4] == 0 and sym[5] == 0):
            continue
        new_name = rename_openmp_symbol(name)
        if new_name != name:
            off = sym[0]
            for k, ch in enumerate(new_name.encode("latin1")):
                if dynstr[off + k] != ch:
                    if (off + k) in protected_ranges:
                        raise ValueError(f"OpenMP symbol {name} overlaps protected dynstr entry")
                    dynstr[off + k] = ch
            entry[2] = new_name
            if st_type == 2 and st_bind in (1, 2):  # GLOBAL or WEAK STT_FUNC
                func_forwards.append((name, new_name))
        else:
            # Support re-generating stubs from an already symbol-isolated libwmp.so
            for orig_prefix, iso_prefix in _SYMBOL_PREFIX_MAP:
                if name.startswith(iso_prefix) and st_type == 2 and st_bind in (1, 2):
                    func_forwards.append((orig_prefix + name[len(iso_prefix):], name))
                    break
        key = (entry[2], old_vers[i])
        if key in seen_new:
            raise ValueError(f"duplicate isolated OpenMP symbol {key}")
        seen_new.add(key)

    for _i, sym, expected_name in syms:
        actual = read_str(sym[0])
        if actual != expected_name:
            raise ValueError(f"ELF dynstr tail-merge conflict: {actual!r} != {expected_name!r}")
    data[dynstr_off:dynstr_off + dynstr_sz] = dynstr

    if ".gnu.hash" in secs:
        _, gnuhash_s = secs[".gnu.hash"]
        gh_off = gnuhash_s[4]
        nbuckets, symoffset, maskwords, shift2 = struct.unpack_from("<IIII", data, gh_off)
        unhashed = syms[:symoffset]
        hashed = syms[symoffset:]
        hashed_with_h = [(_gnu_hash(e[2].encode("latin1")), e) for e in hashed]
        hashed_with_h.sort(key=lambda item: item[0] % nbuckets)

        old_to_new = {e[0]: idx for idx, e in enumerate(unhashed)}
        for idx, (_h, e) in enumerate(hashed_with_h, start=symoffset):
            old_to_new[e[0]] = idx
        new_syms_ordered = list(unhashed) + [e for _h, e in hashed_with_h]

        for new_idx, (_old_i, sym, _nm) in enumerate(new_syms_ordered):
            struct.pack_into("<IBBHQQ", data, dynsym_s[4] + new_idx * 24, *sym)
        if ".gnu.version" in secs:
            _, ver_s = secs[".gnu.version"]
            for old_i, new_i in old_to_new.items():
                struct.pack_into("<H", data, ver_s[4] + new_i * 2, old_vers[old_i])
        for _sec_name, (_idx, s) in secs.items():
            if s[1] == 4:  # SHT_RELA
                for rpos in range(s[4], s[4] + s[5], 24):
                    _r_offset, r_info, _r_addend = struct.unpack_from("<QQq", data, rpos)
                    r_sym = r_info >> 32
                    r_type = r_info & 0xFFFFFFFF
                    if r_sym:
                        struct.pack_into("<Q", data, rpos + 8, (old_to_new[r_sym] << 32) | r_type)

        bloom = [0] * maskwords
        buckets = [0] * nbuckets
        chains = []
        for idx, (h, _e) in enumerate(hashed_with_h, start=symoffset):
            word_idx = (h // 64) % maskwords
            bloom[word_idx] |= (1 << (h % 64)) | (1 << ((h >> shift2) % 64))
            b = h % nbuckets
            if buckets[b] == 0:
                buckets[b] = idx
            chains.append(h & ~1)
        for i in range(len(chains)):
            b_cur = hashed_with_h[i][0] % nbuckets
            if i + 1 == len(chains) or (hashed_with_h[i + 1][0] % nbuckets) != b_cur:
                chains[i] |= 1

        pos = gh_off + 16
        for w in bloom:
            struct.pack_into("<Q", data, pos, w)
            pos += 8
        for b in buckets:
            struct.pack_into("<I", data, pos, b)
            pos += 4
        for c in chains:
            struct.pack_into("<I", data, pos, c)
            pos += 4
    else:
        new_syms_ordered = syms

    if ".hash" in secs:
        _, shash_s = secs[".hash"]
        sh_off = shash_s[4]
        s_nbuckets, s_nchain = struct.unpack_from("<II", data, sh_off)
        s_buckets = [0] * s_nbuckets
        s_chains = [0] * s_nchain
        for idx in range(1, min(s_nchain, len(new_syms_ordered))):
            _old_i, sym, nm = new_syms_ordered[idx]
            if sym[3] == 0 and not nm:
                continue
            b = _sysv_hash(nm.encode("latin1")) % s_nbuckets
            if s_buckets[b] == 0:
                s_buckets[b] = idx
            else:
                cur = s_buckets[b]
                while s_chains[cur] != 0:
                    cur = s_chains[cur]
                s_chains[cur] = idx
        p2 = sh_off + 8
        for b in s_buckets:
            struct.pack_into("<I", data, p2, b)
            p2 += 4
        for c in s_chains:
            struct.pack_into("<I", data, p2, c)
            p2 += 4

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dso_out = output_dir / new_soname
    dso_out.write_bytes(data)
    dso_out.chmod(0o755)

    if strip_tool and shutil.which(strip_tool):
        subprocess.run([strip_tool, "--strip-unneeded", str(dso_out)], check=True)

    asm_lines = []
    seen_orig = set()
    for orig, isolated in sorted(set(func_forwards)):
        if orig in seen_orig:
            continue
        seen_orig.add(orig)
        if arch == "x86_64":
            asm_lines.append(
                f'.section .text.{orig},"ax",@progbits\n'
                f".globl {orig}\n"
                f".hidden {orig}\n"
                f".type {orig}, @function\n"
                f"{orig}:\n"
                f"  jmp {isolated}@PLT\n"
                f".size {orig}, .-{orig}"
            )
        elif arch == "riscv64":
            asm_lines.append(
                f'.section .text.{orig},"ax",@progbits\n'
                f".p2align 1\n"
                f".globl {orig}\n"
                f".hidden {orig}\n"
                f".type {orig}, @function\n"
                f"{orig}:\n"
                f"  tail {isolated}@plt\n"
                f".size {orig}, .-{orig}"
            )
        else:
            raise ValueError(f"unsupported OpenMP isolation architecture: {arch}")
    asm_lines.append('.section ".note.GNU-stack","",@progbits\n')

    triple = target_triple or ("x86_64-linux-gnu" if arch == "x86_64" else "riscv64-linux-gnu")
    ver = subprocess.run([cc, "--version"], capture_output=True, text=True)
    is_clang = "clang" in (ver.stdout + ver.stderr).lower()
    cc_flags = [f"--target={triple}"] if is_clang else []
    if arch == "riscv64":
        abi = target_abi or "lp64d"
        cc_flags += ["-march=rv64gc", f"-mabi={abi}"]
    if sysroot:
        cc_flags.append(f"--sysroot={sysroot}")

    obj_path = output_dir / "libwmp_stubs.o"
    with tempfile.TemporaryDirectory(prefix="wmp-stubs-", dir=output_dir) as tmp:
        asm_path = Path(tmp) / "stubs.s"
        asm_path.write_text("\n".join(asm_lines))
        subprocess.run(
            [cc, *cc_flags, "-fPIC", "-c", str(asm_path), "-o", str(obj_path)],
            check=True,
            env={**os.environ, "TMPDIR": tmp},
        )

    (output_dir / "libomp.so").write_text(f"INPUT({obj_path.name} {new_soname})\n")
    return dso_out


def _cache_root() -> Path:
    for env_key, subdir in (
        ("WEFT_CACHE_DIR", "openmp"),
        ("TRITON_CACHE_DIR", "weft-openmp"),
        ("TMPDIR", "weft-openmp"),
    ):
        val = os.environ.get(env_key)
        if val:
            return Path(val) / subdir
    return Path.home() / ".cache" / "weft" / "openmp"


def ensure_isolated_openmp(
    source_dso: Path,
    cc: str,
    arch: str,
    *,
    target_triple: str = "",
    target_abi: str = "",
    sysroot: str = "",
) -> tuple[Path, Path]:
    """Return (isolated_dir, isolated_dso) for an external OpenMP shared library."""
    real_source = Path(source_dso).resolve(strict=True)
    already = find_isolated_bundle(real_source.parent, arch)
    if already is not None:
        return real_source.parent, already

    st = real_source.stat()
    cc_st = Path(cc).stat()
    key_input = (
        f"v1|{real_source}|{st.st_size}|{st.st_mtime_ns}|"
        f"{cc}|{cc_st.st_size}|{cc_st.st_mtime_ns}|"
        f"{arch}|{target_triple}|{target_abi}|{sysroot}"
    )
    digest = hashlib.sha256(key_input.encode()).hexdigest()[:24]
    base = _cache_root()
    base.mkdir(parents=True, exist_ok=True)
    dest = base / digest
    cached = find_isolated_bundle(dest, arch)
    if cached is not None:
        return dest, cached

    with tempfile.TemporaryDirectory(prefix=".stage-", dir=base) as tmp:
        stage = Path(tmp) / "bundle"
        isolate_openmp_library(
            real_source,
            stage,
            cc,
            arch,
            target_triple=target_triple,
            target_abi=target_abi,
            sysroot=sysroot,
        )
        try:
            os.replace(stage, dest)
        except OSError:
            if not dest.is_dir():
                raise
    resolved = find_isolated_bundle(dest, arch)
    if resolved is None:
        raise RuntimeError(f"failed to stage isolated OpenMP runtime from {real_source}")
    return dest, resolved


def _main(argv: list[str]) -> int:
    if not (5 <= len(argv) <= 6):
        sys.stderr.write(
            f"Usage: {argv[0]} <source-libomp.so> <output-dir> <clang-binary> <arch> [strip-tool]\n"
        )
        return 2
    source = Path(argv[1])
    outdir = Path(argv[2])
    cc = argv[3]
    arch = argv[4]
    strip_tool = argv[5] if len(argv) == 6 else ""
    isolate_openmp_library(source, outdir, cc, arch, strip_tool=strip_tool)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv))
