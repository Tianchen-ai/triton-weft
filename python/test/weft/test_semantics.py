"""Source semantics regressions independent of the benchmark harness."""
from __future__ import annotations

import numpy as np
import pytest


def test_cpu_selection_registers_before_binding(monkeypatch):
    from weft_core import cpu
    observed, calls = {0, 1}, []
    monkeypatch.setattr(cpu.os, "sched_getaffinity", lambda _: observed.copy())
    monkeypatch.setattr(cpu, "devices", lambda: {"groups": [
        {"cpus": [8, 9], "startup": "register-ai-before-affinity"}], "unavailable": []})

    def register():
        calls.append("register")
        observed.update({8, 9})

    def bind(_, cpus):
        assert cpus <= observed
        calls.append(("bind", cpus))
        observed.intersection_update(cpus)

    monkeypatch.setattr(cpu, "_register_ai_thread", register)
    monkeypatch.setattr(cpu.os, "sched_setaffinity", bind)
    cpu.bind_cpus([8, 9])
    assert calls == ["register", ("bind", {8, 9})]
    assert observed == {8, 9}


def test_cpu_selection_rejects_mixed_or_missing_group(monkeypatch):
    from weft_core import cpu
    monkeypatch.setattr(cpu.os, "sched_getaffinity", lambda _: {0, 1})
    monkeypatch.setattr(cpu, "devices", lambda: {"groups": [
        {"cpus": [0, 1], "startup": "affinity"},
        {"cpus": [8, 9], "startup": "register-ai-before-affinity"}], "unavailable": []})
    monkeypatch.setattr(cpu, "_register_ai_thread", lambda: pytest.fail("must reject before startup"))
    monkeypatch.setattr(cpu.os, "sched_setaffinity", lambda *_: pytest.fail("must reject before binding"))
    with pytest.raises(RuntimeError, match="homogeneous"):
        cpu.bind_cpus([0, 8])
    with pytest.raises(RuntimeError, match="homogeneous"):
        cpu.bind_cpus([10])


def test_cpu_selection_keeps_available_affinity_local(monkeypatch):
    from weft_core import cpu
    selected = {0, 1}
    monkeypatch.setattr(cpu.os, "sched_getaffinity", lambda _: selected.copy())
    monkeypatch.setattr(cpu.os, "sched_setaffinity", lambda _, cpus: selected.intersection_update(cpus))
    monkeypatch.setattr(cpu, "devices", lambda: pytest.fail("an available selection needs no whole-machine probe"))
    cpu.bind_cpus([1])
    assert selected == {1}


def test_riscv_v100_profile_registered():
    from weft_core import cpu
    profiles = cpu.profiles()
    assert "rvv-v100" in profiles
    v100 = cpu.target("rvv-v100")
    assert v100.arch == "riscv64"
    assert v100.abi == "lp64d"
    assert v100.vlen_bits == 256
    assert "zvfbfmin" in v100.march.split("_")


def test_toolchain_resolves_past_ccache_wrapper(tmp_path, monkeypatch):
    import os
    from weft_core import toolchain
    wrapper_dir = tmp_path / "wrappers"
    real_dir = tmp_path / "bin"
    wrapper_dir.mkdir()
    real_dir.mkdir()
    ccache_bin = wrapper_dir / "ccache"
    ccache_bin.write_text("#!/bin/sh\n")
    ccache_bin.chmod(0o755)
    (wrapper_dir / "gcc").symlink_to(ccache_bin)
    real_gcc = real_dir / "gcc"
    real_gcc.write_text("#!/bin/sh\n")
    real_gcc.chmod(0o755)
    monkeypatch.setenv("PATH", f"{wrapper_dir}{os.pathsep}{real_dir}")
    assert toolchain._resolve_tool("gcc") == str(real_gcc.resolve())
    only_wrapper_dir = tmp_path / "only_wrapper"
    only_wrapper_dir.mkdir()
    (only_wrapper_dir / "clang").symlink_to(ccache_bin)
    monkeypatch.setenv("PATH", str(only_wrapper_dir))
    assert toolchain._resolve_tool("clang") == str(only_wrapper_dir / "clang")


from semantic_programs import (semantics_composition, static_births,
    invalid_body_capture, invalid_sibling_capture, invalid_stage_update,
    dense_index_conversion)
from semantic_reference import composition_reference


@pytest.mark.parametrize("shape", [(0, 0), (5, 0), (1, 1), (19, 37), (35, 129)])
@pytest.mark.parametrize("steps", [0, 1, 3])
@pytest.mark.parametrize("partition", [(17, 7), (4, 16)])
def test_snapshots_state_aliases_and_tails(shape, steps, partition):
    rows, block = partition
    rng = np.random.default_rng(19)
    value = rng.integers(-5000, 5001, shape, dtype=np.int32)
    initial = rng.integers(-32768, 32768, shape[0], dtype=np.int32)
    expected_input, expected, events = composition_reference(value, initial, steps, rows, block)
    for width in (1, 4, 8, 16):
        restricted_input, restricted, restricted_events = composition_reference(value, initial, steps, rows, block, width)
        np.testing.assert_array_equal(restricted_input, expected_input)
        np.testing.assert_array_equal(restricted, expected)
        assert restricted_events == events
    storage = np.full((shape[0], 5), -777, dtype=np.int32)
    output = storage[:, 1:4]
    semantics_composition[(1,)](value, initial, output, steps,
                               ROWS=rows, BLOCK=block, num_cpu_threads=1)
    np.testing.assert_array_equal(value, expected_input)
    np.testing.assert_array_equal(output, expected)
    np.testing.assert_array_equal(storage[:, [0, 4]], -777)


@pytest.mark.parametrize("shared", [False, True])
def test_staged_observation_precedes_overwrite(shared):
    value = np.arange(7, dtype=np.float32)
    original = value.copy()
    output = np.empty_like(value)
    static_births[(1,)](value, output, SHARED=shared, num_cpu_threads=1)
    np.testing.assert_array_equal(value, original + 1)
    np.testing.assert_array_equal(output, original * (1 if shared else 2))


@pytest.mark.parametrize("function", [invalid_body_capture, invalid_sibling_capture, invalid_stage_update])
def test_invalid_initialization_and_snapshot_write_are_rejected(function):
    from triton_weft.compiler.errors import CompilationError
    value = np.arange(7, dtype=np.float32)
    output = np.empty_like(value)
    with pytest.raises((CompilationError, ValueError)):
        function[(1,)](value, output, num_cpu_threads=1)


@pytest.mark.parametrize("size", [1, 64, 65, 137])
def test_dense_index_conversion_preserves_tail(size):
    output = np.empty(size, dtype=np.int64)
    dense_index_conversion[(1,)](output, num_cpu_threads=1)
    expected = (np.arange(size, dtype=np.int64) % 64) * 4294967291 + 17
    np.testing.assert_array_equal(output, expected)


def test_loop_invariant_math_preserves_frontend_value_protocol():
    from semantic_programs import loop_invariant_logical_math
    value = np.linspace(-2, 2, 9, dtype=np.float32)
    output = np.empty_like(value)
    loop_invariant_logical_math[(1,)](value, output, num_cpu_threads=1)
    np.testing.assert_allclose(output, 4 * np.exp(value), rtol=2e-6, atol=1e-6)


@pytest.mark.parametrize("control", ["for", "while", "conditional", "dynamic",
                                     "full_fork", "window_fork", "independent_slots"])
def test_canonical_loop_keeps_previous_local_value(tmp_path, control):
    import triton_weft
    from triton_weft.backends.weft.driver import WeftDriver
    value = '!weft_kernel.value<f32, [512], [1]>'
    view = '!weft_kernel.view<!weft_kernel.encoding<"f32", "dense", "dense.f32", []>, [512], [1]>'
    region = '!weft_kernel.slice<!weft_kernel.encoding<"f32", "dense", "dense.f32", []>, [512], [1]>'
    if control == "dynamic":
        value, view, region = (t.replace("[512]", "[-1]") for t in (value, view, region))
    update = f'''%next = "weft_kernel.update"(%state, %two, %i)
        <{{selectors = ["index"]}}> : ({value}, f32, index) -> {value}'''
    if control == "full_fork":
        loop = f'''%replacement = "weft_kernel.new"(%two) <{{initialized = true}}> : (f32) -> {value}
          %changed = "weft_kernel.update"(%original, %replacement)
          <{{selectors = ["all"]}}> : ({value}, {value}) -> {value}'''
    elif control == "window_fork":
        loop = f'''%changed = "weft_kernel.update"(%original, %two, %zero)
          <{{selectors = ["index"]}}> : ({value}, f32, index) -> {value}'''
    elif control == "independent_slots":
        # Each branch births one payload. The other result forwards an
        # existing version. Both slots stay observable across the join.
        loop = f'''%pair:2 = scf.for %i = %zero to %end step %one
          iter_args(%left = %original, %right = %original) -> ({value}, {value}) {{
          %first = "weft_kernel.compare"(%i, %one)
            <{{predicate = "lt"}}> : (index, index) -> i1
          %next:2 = scf.if %first -> ({value}, {value}) {{
            %fresh = "weft_kernel.new"(%two) <{{initialized = true}}> : (f32) -> {value}
            scf.yield %fresh, %right : {value}, {value}
          }} else {{
            scf.yield %left, %original : {value}, {value}
          }}
          scf.yield %next#0, %next#1 : {value}, {value}
        }}
        %changed = "weft_kernel.binary"(%pair#0, %pair#1)
          <{{kind = "add"}}> : ({value}, {value}) -> {value}'''
    elif control == "conditional":
        loop = f'''%changed = scf.for %i = %zero to %end step %one
          iter_args(%state = %original) -> ({value}) {{
          %middle = arith.constant 256 : index
          %first = "weft_kernel.compare"(%i, %middle) <{{predicate = "lt"}}> : (index, index) -> i1
          %selected = scf.if %first -> ({value}) {{
            {update}
            scf.yield %next : {value}
          }} else {{
            scf.yield %state : {value}
          }}
          scf.yield %selected : {value}
        }}'''
    elif control in {"for", "dynamic"}:
        loop = f'''%changed = scf.for %i = %zero to %end step %one
          iter_args(%state = %original) -> ({value}) {{
          {update}
          scf.yield %next : {value}
        }}'''
    else:
        loop = f'''%position, %changed = scf.while (%i = %zero, %state = %original)
          : (index, {value}) -> (index, {value}) {{
          %active = "weft_kernel.compare"(%i, %end) <{{predicate = "lt"}}> : (index, index) -> i1
          scf.condition(%active) %i, %state : index, {value}
        }} do {{
        ^bb0(%i: index, %state: {value}):
          {update}
          %advance = "weft_kernel.binary"(%i, %one) <{{kind = "add"}}> : (index, index) -> index
          scf.yield %advance, %next : index, {value}
        }}'''
    source = tmp_path / "local_versions.weftir"
    source.write_text(f'''module {{
      "weft_kernel.kernel"() <{{arg_access = ["read", "write", "write"],
        arg_alias_sets = array<i64: 0, 0, 0>, arg_names = ["X", "Y", "Old"],
        shape_symbols = {('["N"]' if control == 'dynamic' else '[]')}, strided_args = [], source = "canonical regression", sym_name = "local_versions"}}> ({{
      ^bb0(%x: {view}, %y: {view}, %old: {view}):
        %root = "weft_kernel.root_domain"() : () -> !weft_kernel.domain<"root", 0, -1, 0, "root", "exact">
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %end = arith.constant 512 : index
        %two = arith.constant 2.0 : f32
        %xs = "weft_kernel.slice"(%x) <{{selectors = ["all"]}}> : ({view}) -> {region}
        %input = "weft_kernel.admit"(%xs) : ({region}) -> {value}
        %original = "weft_kernel.new"(%input) <{{initialized = true}}> : ({value}) -> {value}
        {loop}
        %ys = "weft_kernel.slice"(%y) <{{selectors = ["all"]}}> : ({view}) -> {region}
        %saved = "weft_kernel.slice"(%old) <{{selectors = ["all"]}}> : ({view}) -> {region}
        "weft_kernel.commit"(%changed, %ys) : ({value}, {region}) -> ()
        "weft_kernel.commit"(%original, %saved) : ({value}, {region}) -> ()
        "weft_kernel.return"() : () -> ()
      }}) : () -> ()
    }}''')
    kernel = triton_weft.compile(str(source), target=WeftDriver().get_current_target(),
                            options={"num_cpu_threads": 1})
    original = np.arange(512, dtype=np.float32)
    result, saved = np.empty_like(original), np.empty_like(original)
    kernel[(1,)](original, result, saved)
    expected = original.copy()
    count = {"conditional": 256, "window_fork": 1}.get(control, 512)
    expected[:count] = 2
    if control == "independent_slots":
        expected += original
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(saved, original)


def test_full_update_replaces_validity_and_preserves_snapshot(tmp_path):
    import triton_weft
    from triton_weft.backends.weft.driver import WeftDriver

    view = '!weft_kernel.view<!weft_kernel.encoding<"f32", "dense", "dense.f32", []>, [4], [1]>'
    tile = '!weft_kernel.value<f32, [4], [1]>'
    indices = '!weft_kernel.value<ui64, [4], [1]>'
    source = tmp_path / "replace.weftir"
    source.write_text(f'''module {{
      "weft_kernel.kernel"() <{{arg_access = ["read", "write", "write"],
        arg_alias_sets = array<i64: 0, 0, 0>, arg_names = ["X", "Y", "Old"],
        shape_symbols = [], strided_args = [], source = "canonical regression", sym_name = "replace"}}> ({{
      ^bb0(%x: {view}, %out: {view}, %old: {view}):
        %root = "weft_kernel.root_domain"() : () -> !weft_kernel.domain<"root", 0, -1, 0, "root", "exact">
        %original = "weft_kernel.admit"(%x) : ({view}) -> {tile}
        %positions = "weft_kernel.iota"() <{{start = 2 : i64, end = 6 : i64}}> : () -> {indices}
        %part = "weft_kernel.extract"(%original, %positions) <{{selectors = ["gather"]}}> : ({tile}, {indices}) -> {tile}
        %whole = "weft_kernel.update"(%original, %part) <{{selectors = ["all"]}}> : ({tile}, {tile}) -> {tile}
        %copy = "weft_kernel.extract"(%whole) <{{selectors = ["all"]}}> : ({tile}) -> {tile}
        "weft_kernel.commit"(%copy, %out) : ({tile}, {view}) -> ()
        "weft_kernel.commit"(%original, %old) : ({tile}, {view}) -> ()
        "weft_kernel.return"() : () -> ()
      }}) : () -> ()
    }}''')
    kernel = triton_weft.compile(str(source), target=WeftDriver().get_current_target(),
                            options={"num_cpu_threads": 1})
    original = np.arange(4, dtype=np.float32)
    output = np.full_like(original, -7)
    saved = np.empty_like(original)
    kernel[(1,)](original, output, saved)
    np.testing.assert_array_equal(output, [2, 3, -7, -7])
    np.testing.assert_array_equal(saved, original)


def test_row_window_updates_clip_and_wrap_each_row(tmp_path):
    import triton_weft
    from triton_weft.backends.weft.driver import WeftDriver

    target = WeftDriver().get_current_target()
    if target.arch != "x86_64":
        pytest.skip("x86 packet window lowering")
    view = '!weft_kernel.view<!weft_kernel.encoding<"f32", "dense", "dense.f32", []>, [2, 8], [1, 2]>'
    tile = '!weft_kernel.value<f32, [2, 8], [1, 2]>'
    part = '!weft_kernel.value<f32, [2, 4], [1, 2]>'
    indices = '!weft_kernel.value<ui8, [4], [2]>'
    byte = '!weft_kernel.view<!weft_kernel.encoding<"u8", "dense", "dense.u8", []>, [1], [1]>'
    scalar = '!weft_kernel.slice<!weft_kernel.encoding<"u8", "dense", "dense.u8", []>, [], []>'
    source = tmp_path / "row_window.weftir"
    source.write_text(f'''module {{
      "weft_kernel.kernel"() <{{arg_access = ["read", "read", "write"],
        arg_alias_sets = array<i64: 0, 0, 0>, arg_names = ["X", "Offset", "Y"],
        shape_symbols = [], strided_args = [], source = "canonical regression", sym_name = "row_window"}}> ({{
      ^bb0(%x: {view}, %offset: {byte}, %y: {view}):
        %root = "weft_kernel.root_domain"() : () -> !weft_kernel.domain<"root", 0, -1, 0, "root", "exact">
        %zero = arith.constant 0 : index
        %slice = "weft_kernel.slice"(%offset, %zero) <{{selectors = ["index"]}}> : ({byte}, index) -> {scalar}
        %shift = "weft_kernel.admit"(%slice) : ({scalar}) -> ui8
        %original = "weft_kernel.admit"(%x) : ({view}) -> {tile}
        %iota = "weft_kernel.iota"() <{{start = 0 : i64, end = 4 : i64}}> : () -> {indices}
        %positions = "weft_kernel.binary"(%iota, %shift) <{{kind = "add"}}> : ({indices}, ui8) -> {indices}
        %first = "weft_kernel.extract"(%original, %iota) <{{selectors = ["all", "gather"]}}> : ({tile}, {indices}) -> {part}
        %result = "weft_kernel.update"(%original, %first, %positions) <{{selectors = ["all", "gather"]}}> : ({tile}, {part}, {indices}) -> {tile}
        "weft_kernel.commit"(%result, %y) : ({tile}, {view}) -> ()
        "weft_kernel.return"() : () -> ()
      }}) : () -> ()
    }}''')
    kernel = triton_weft.compile(str(source), target=target, options={"num_cpu_threads": 1})
    x = np.arange(16, dtype=np.float32).reshape(2, 8)
    for shift in (0, 3, 6, 12, 254):
        y = np.empty_like(x)
        kernel[(1,)](x, np.array([shift], dtype=np.uint8), y)
        expected = x.copy()
        for column in range(4):
            target_column = (shift + column) % 256
            if target_column < 8:
                expected[:, target_column] = x[:, column]
        np.testing.assert_array_equal(y, expected)


def test_dense_snapshot_with_runtime_row_and_column_strides(tmp_path):
    import triton_weft
    from triton_weft.backends.weft.driver import WeftDriver

    target = WeftDriver().get_current_target()
    if target.arch != "x86_64":
        pytest.skip("x86 row snapshot lowering")
    view = '!weft_kernel.view<!weft_kernel.encoding<"f32", "dense", "dense.f32", []>, [67, 32], [1, 2]>'
    tile = '!weft_kernel.value<f32, [67, 32], [1, 2]>'
    source = tmp_path / "strided_snapshot.weftir"
    source.write_text(f'''module {{
      "weft_kernel.kernel"() <{{arg_access = ["read", "write"], arg_alias_sets = array<i64: 0, 0>,
        arg_names = ["X", "Y"], shape_symbols = [], strided_args = ["X"],
        source = "canonical regression", sym_name = "strided_snapshot"}}> ({{
      ^bb0(%x: {view}, %y: {view}):
        %root = "weft_kernel.root_domain"() : () -> !weft_kernel.domain<"root", 0, -1, 0, "root", "exact">
        %snapshot = "weft_kernel.admit"(%x) : ({view}) -> {tile}
        "weft_kernel.commit"(%snapshot, %y) : ({tile}, {view}) -> ()
        "weft_kernel.return"() : () -> ()
      }}) : () -> ()
    }}''')
    kernel = triton_weft.compile(str(source), target=target, options={"num_cpu_threads": 1})
    data = np.arange(67 * 65, dtype=np.float32).reshape(67, 65)
    for x in (data[:, 1:33], data[:, 1::2]):
        y = np.full((67, 32), np.nan, dtype=np.float32)
        kernel[(1,)](x, y)
        np.testing.assert_array_equal(y, x)


@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.int64, np.uint64])
@pytest.mark.parametrize("ordering", ["relaxed", "acquire", "release", "acq_rel", "seq_cst"])
def test_canonical_scalar_atomic_returns_previous_value(tmp_path, dtype, ordering):
    import triton_weft
    from triton_weft.backends.weft.driver import WeftDriver
    bits = np.dtype(dtype).itemsize * 8
    signed = np.issubdtype(dtype, np.signedinteger)
    family = ("i" if signed else "u") + str(bits)
    element = ("si" if signed else "ui") + str(bits)
    encoding = f'!weft_kernel.encoding<"{family}", "dense", "dense.{family}", []>'
    view = f'!weft_kernel.view<{encoding}, [1], [1]>'
    region = f'!weft_kernel.slice<{encoding}, [], []>'
    source = tmp_path / "atomic.weftir"
    source.write_text(f'''module {{
      "weft_kernel.kernel"() <{{arg_access = ["readwrite", "write"],
        arg_alias_sets = array<i64: 0, 0>, arg_names = ["X", "Y"],
        shape_symbols = [], strided_args = [], source = "canonical regression", sym_name = "scalar_atomic"}}> ({{
      ^bb0(%x: {view}, %y: {view}):
        %root = "weft_kernel.root_domain"() : () -> !weft_kernel.domain<"root", 0, -1, 0, "root", "exact">
        %index = arith.constant 0 : index
        %value = "weft_kernel.constant"() <{{value = 7 : {element}}}> : () -> {element}
        %xs = "weft_kernel.slice"(%x, %index) <{{selectors = ["index"]}}> : ({view}, index) -> {region}
        %ys = "weft_kernel.slice"(%y, %index) <{{selectors = ["index"]}}> : ({view}, index) -> {region}
        %old = "weft_kernel.atomic_rmw"(%value, %xs) <{{kind = "add", ordering = "{ordering}"}}> : ({element}, {region}) -> {element}
        "weft_kernel.commit"(%old, %ys) : ({element}, {region}) -> ()
        "weft_kernel.return"() : () -> ()
      }}) : () -> ()
    }}''')
    kernel = triton_weft.compile(str(source), target=WeftDriver().get_current_target(),
                            options={"num_cpu_threads": 1})
    value = np.array([np.iinfo(dtype).max - 3], dtype=dtype)
    original = value.copy()
    output = np.empty_like(value)
    kernel[(1,)](value, output)
    np.testing.assert_array_equal(output, original)
    np.testing.assert_array_equal(value, original + np.array([7], dtype=dtype))
    second, second_output = np.array([19], dtype=dtype), np.empty_like(value)
    kernel[(1,)](X=second, Y=second_output)
    np.testing.assert_array_equal(second, [26])
    np.testing.assert_array_equal(second_output, [19])


@pytest.mark.parametrize("format", ["f8E4M3FN", "f8E5M2"])
def test_canonical_fp8_widening_all_encodings(tmp_path, format):
    import triton_weft
    from triton_weft.backends.weft.driver import WeftDriver
    source = tmp_path / "fp8.weftir"
    source.write_text(f'''module {{
      "weft_kernel.kernel"() <{{arg_access = ["read", "write"],
        arg_alias_sets = array<i64: 0, 0>, arg_names = ["X", "Y"],
        shape_symbols = [], strided_args = [], source = "canonical regression", sym_name = "fp8_widen"}}> ({{
      ^bb0(%x: !weft_kernel.view<!weft_kernel.encoding<"u8", "dense", "dense.u8", []>, [256], [1]>,
           %y: !weft_kernel.view<!weft_kernel.encoding<"f32", "dense", "dense.f32", []>, [256], [1]>):
        %root = "weft_kernel.root_domain"() : () -> !weft_kernel.domain<"root", 0, -1, 0, "root", "exact">
        %bits = "weft_kernel.admit"(%x) : (!weft_kernel.view<!weft_kernel.encoding<"u8", "dense", "dense.u8", []>, [256], [1]>) -> !weft_kernel.value<ui8, [256], [1]>
        %small = "weft_kernel.bitcast"(%bits) : (!weft_kernel.value<ui8, [256], [1]>) -> !weft_kernel.value<{format}, [256], [1]>
        %wide = "weft_kernel.cast"(%small) : (!weft_kernel.value<{format}, [256], [1]>) -> !weft_kernel.value<f32, [256], [1]>
        "weft_kernel.commit"(%wide, %y) : (!weft_kernel.value<f32, [256], [1]>, !weft_kernel.view<!weft_kernel.encoding<"f32", "dense", "dense.f32", []>, [256], [1]>) -> ()
        "weft_kernel.return"() : () -> ()
      }}) : () -> ()
    }}''')
    kernel = triton_weft.compile(str(source), target=WeftDriver().get_current_target(),
                            options={"num_cpu_threads": 1})
    bits = np.arange(256, dtype=np.uint8)
    output = np.empty(256, dtype=np.float32)
    kernel[(1,)](bits, output)
    mantissa, bias = (3, 7) if format == "f8E4M3FN" else (2, 15)
    expected = []
    for byte in range(256):
        exponent = (byte & 127) >> mantissa
        fraction = byte & ((1 << mantissa) - 1)
        value = np.ldexp(fraction / (1 << mantissa) + bool(exponent),
                         max(1, exponent) - bias)
        if format == "f8E4M3FN" and (byte & 127) == 127:
            value = np.nan
        if format == "f8E5M2" and exponent == 31:
            value = np.inf if fraction == 0 else np.nan
        expected.append(-value if byte & 128 else value)
    expected = np.asarray(expected, dtype=np.float32)
    np.testing.assert_array_equal(output, expected)
    np.testing.assert_array_equal(np.signbit(output[~np.isnan(expected)]),
                                  np.signbit(expected[~np.isnan(expected)]))


def test_canonical_bfloat_arithmetic_preserves_rounding(tmp_path):
    import triton_weft
    from triton_weft.backends.weft.driver import WeftDriver
    source = tmp_path / "bfloat.weftir"
    source.write_text('''module {
      "weft_kernel.kernel"() <{arg_access = ["read", "read", "write"],
        arg_alias_sets = array<i64: 0, 0, 0>, arg_names = ["X", "Y", "Z"],
        shape_symbols = [], strided_args = [], source = "canonical regression", sym_name = "bfloat_product"}> ({
      ^bb0(%x: !weft_kernel.view<!weft_kernel.encoding<"u16", "dense", "dense.u16", []>, [32], [1]>,
           %y: !weft_kernel.view<!weft_kernel.encoding<"u16", "dense", "dense.u16", []>, [32], [1]>,
           %z: !weft_kernel.view<!weft_kernel.encoding<"u16", "dense", "dense.u16", []>, [32], [1]>):
        %root = "weft_kernel.root_domain"() : () -> !weft_kernel.domain<"root", 0, -1, 0, "root", "exact">
        %a = "weft_kernel.admit"(%x) : (!weft_kernel.view<!weft_kernel.encoding<"u16", "dense", "dense.u16", []>, [32], [1]>) -> !weft_kernel.value<ui16, [32], [1]>
        %b = "weft_kernel.admit"(%y) : (!weft_kernel.view<!weft_kernel.encoding<"u16", "dense", "dense.u16", []>, [32], [1]>) -> !weft_kernel.value<ui16, [32], [1]>
        %af = "weft_kernel.bitcast"(%a) : (!weft_kernel.value<ui16, [32], [1]>) -> !weft_kernel.value<bf16, [32], [1]>
        %bf = "weft_kernel.bitcast"(%b) : (!weft_kernel.value<ui16, [32], [1]>) -> !weft_kernel.value<bf16, [32], [1]>
        %product = "weft_kernel.binary"(%af, %bf) <{kind = "mul"}> : (!weft_kernel.value<bf16, [32], [1]>, !weft_kernel.value<bf16, [32], [1]>) -> !weft_kernel.value<bf16, [32], [1]>
        %result = "weft_kernel.bitcast"(%product) : (!weft_kernel.value<bf16, [32], [1]>) -> !weft_kernel.value<ui16, [32], [1]>
        "weft_kernel.commit"(%result, %z) : (!weft_kernel.value<ui16, [32], [1]>, !weft_kernel.view<!weft_kernel.encoding<"u16", "dense", "dense.u16", []>, [32], [1]>) -> ()
        "weft_kernel.return"() : () -> ()
      }) : () -> ()
    }''')
    kernel = triton_weft.compile(str(source), target=WeftDriver().get_current_target(),
                            options={"num_cpu_threads": 1})
    left = np.array([0, 1, 0x007f, 0x0080, 0x3f80, 0x3f81, 0x3fff, 0x4001,
                     0x7f7f, 0x7f80, 0x7fc1, 0x8000, 0x8001, 0xbf81, 0xff80, 0xffc1] * 2, dtype=np.uint16)
    right = np.array([0x3f80, 0x3f00, 0x3f81, 0x4000] * 8, dtype=np.uint16)
    output = np.empty_like(left)
    kernel[(1,)](left, right, output)
    with np.errstate(over="ignore", invalid="ignore"):
        product = (left.astype(np.uint32) << 16).view(np.float32) * (right.astype(np.uint32) << 16).view(np.float32)
    raw = product.view(np.uint32)
    expected = ((raw + 0x7fff + ((raw >> 16) & 1)) >> 16).astype(np.uint16)
    finite = ~np.isnan(product)
    np.testing.assert_array_equal(output[finite], expected[finite])
    assert np.isnan((output[~finite].astype(np.uint32) << 16).view(np.float32)).all()


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("ftz", [False, True])
def test_amx_bfloat_subnormal_contract(tmp_path, packed, ftz):
    import triton_weft
    from triton_weft import cpu
    from triton_weft.language import View, bf16

    from weft_core.target import native_capabilities
    if "amx-bf16" not in native_capabilities().get("native_matrix_extensions", {}):
        pytest.skip("requires AMX-BF16")
    target = cpu.target("x86-amx")

    def types(dtype, shape, axes):
        enc = f'!weft_kernel.encoding<"{dtype}","dense","dense.{dtype}",[]>'
        return f'!weft_kernel.view<{enc},{shape},{axes}>', f'!weft_kernel.value<{dtype},{shape},{axes}>'

    m, n, k = 80, 80, 64
    av, a = types("bf16", [m, k//2, 2] if packed else [m, k], [1, 3, 4] if packed else [1, 3])
    bv, b = types("bf16", [k//2, n, 2] if packed else [k, n], [3, 2, 4] if packed else [3, 2])
    cv, c = types("f32", [m, n], [1, 2])
    path = tmp_path / "native_bfloat.weftir"
    path.write_text(f'''module {{
      "weft_kernel.kernel"() <{{sym_name="bf16_panel",source="BF16 panel",arg_names=["A","B","C"],
          arg_access=["read","read","write"],arg_alias_sets=array<i64:0,1,2>,shape_symbols=[]}}> ({{
      ^bb0(%a:{av},%b:{bv},%c:{cv}):
        %root="weft_kernel.root_domain"():()->!weft_kernel.domain<"root",0,-1,0,"root","exact">
        %x="weft_kernel.admit"(%a):({av})->{a}
        %y="weft_kernel.admit"(%b):({bv})->{b}
        %z="weft_kernel.outer_contract"(%x,%y) <{{acc_type=f32,over=array<i64:{'3,4' if packed else '3'}>,
          allow_subnormal_ftz={str(ftz).lower()}}}>:({a},{b})->{c}
        "weft_kernel.commit"(%z,%c):({c},{cv})->()
        "weft_kernel.return"():()->()
      }}):()->()
    }}''')
    kernel = triton_weft.compile(str(path), target=target, options={"num_cpu_threads": 1})
    assert "llvm.x86.tdpbf16ps" in kernel.asm["llir"]
    # Distinct K pairs and columns discriminate the VNNI row stride. Scale a
    # BF16 subnormal to a normal F32 result to distinguish FTZ from strict.
    left = np.zeros((m, k), np.uint16)
    left[np.arange(m), np.arange(m) % k] = 1
    left[np.arange(0, m, 2), np.arange(0, m, 2) % k] = 0x3f80
    right = (np.float32(2.0**64) * (1 + np.indices((k, n)).sum(0) % 31)).astype(np.float32)
    expected = np.zeros((m, n), np.float32) if ftz else np.ldexp(right[np.arange(m) % k], -133)
    expected[::2] = right[np.arange(0, m, 2) % k]
    bits = (right.view(np.uint32) >> 16).astype(np.uint16)
    if packed:
        left = left.reshape(m, k//2, 2)
        bits = bits.reshape(k//2, 2, n).transpose(0, 2, 1).copy()
    out = np.empty_like(expected)
    kernel[(1,)](View(left, encoding=bf16, shape=left.shape),
                 View(bits, encoding=bf16, shape=bits.shape), out)
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("precision", ["bf16", "f16"])
@pytest.mark.parametrize("transpose_rhs", [False, True])
@pytest.mark.parametrize("masked_tail", [False, True])
def test_strided_outer_product_preserves_narrow_values(tmp_path, precision, transpose_rhs, masked_tail):
    import triton_weft
    from triton_weft.backends.weft.driver import WeftDriver

    target = WeftDriver().get_current_target()
    if target.arch != "x86_64":
        pytest.skip("x86 dense contraction lowering")
    m, k, n = 17 if transpose_rhs else 3, 65, 16
    if masked_tail and not transpose_rhs:
        # Array-sized result with a partially valid register-sized RHS.
        m = 257
    def view(dtype, shape, axes):
        return f'!weft_kernel.view<!weft_kernel.encoding<"{dtype}", "dense", "dense.{dtype}", []>, {shape}, {axes}>'
    def value(dtype, shape, axes):
        return f'!weft_kernel.value<{dtype}, {shape}, {axes}>'

    rhs = ([n,k], [3,2]) if transpose_rhs else ([k,n], [2,3])
    a, b, out = view("u16", [m,k], [1,2]), view("u16", *rhs), view("f32", [m,n], [1,3])
    raw_a, raw_b = value("ui16", [m,k], [1,2]), value("ui16", *rhs)
    narrow_a, narrow_b = value(precision, [m,k], [1,2]), value(precision, *rhs)
    wide_a, wide_b, product = value("f32", [m,k], [1,2]), value("f32", *rhs), value("f32", [m,n], [1,3])
    rhs_value = "%y"
    shift = ""
    if masked_tail:
        coordinates = value("ui64", [k], [2])
        selectors = '["all", "gather"]' if transpose_rhs else '["gather", "all"]'
        shift = f'''%pos = "weft_kernel.iota"() <{{start = 1 : i64, end = {k+1} : i64}}> : () -> {coordinates}
        %shifted = "weft_kernel.extract"(%y, %pos) <{{selectors = {selectors}}}> : ({raw_b}, {coordinates}) -> {raw_b}'''
        rhs_value = "%shifted"
    source = tmp_path / "strided_outer.weftir"
    source.write_text(f'''module {{
      "weft_kernel.kernel"() <{{arg_access = ["read", "read", "write"],
        arg_alias_sets = array<i64: 0, 0, 0>, arg_names = ["A", "B", "C"],
        shape_symbols = [], strided_args = ["A", "B"], source = "canonical regression", sym_name = "strided_outer"}}> ({{
      ^bb0(%a: {a}, %b: {b}, %out: {out}):
        %root = "weft_kernel.root_domain"() : () -> !weft_kernel.domain<"root", 0, -1, 0, "root", "exact">
        %x = "weft_kernel.admit"(%a) : ({a}) -> {raw_a}
        %y = "weft_kernel.admit"(%b) : ({b}) -> {raw_b}
        %nx = "weft_kernel.bitcast"(%x) : ({raw_a}) -> {narrow_a}
        {shift}
        %ny = "weft_kernel.bitcast"({rhs_value}) : ({raw_b}) -> {narrow_b}
        %fx = "weft_kernel.cast"(%nx) : ({narrow_a}) -> {wide_a}
        %fy = "weft_kernel.cast"(%ny) : ({narrow_b}) -> {wide_b}
        %sum = "weft_kernel.outer_contract"(%fx, %fy) <{{acc_type = f32, over = array<i64: 2>}}> : ({wide_a}, {wide_b}) -> {product}
        "weft_kernel.commit"(%sum, %out) : ({product}, {out}) -> ()
        "weft_kernel.return"() : () -> ()
      }}) : () -> ()
    }}''')
    compiled = triton_weft.compile(str(source), target=target, options={"num_cpu_threads": 1})
    # Nonparticipating padding contains NaNs. Every live product is exact.
    one = 0x3f80 if precision == "bf16" else 0x3c00
    left = np.full((m,k+3), 0x7fff, np.uint16)[:, :k]
    right = np.full((k,n+5), 0x7fff, np.uint16)[:, :n]
    left.fill(0)
    left[:, -2 if masked_tail else -1] = np.resize(np.array([one, one | 0x8000, 1], np.uint16), m)
    if masked_tail:
        left[:, -1] = 0x7fff  # Its paired RHS lane is invalid.
    right[:] = one
    right[-1, ::2] |= 0x8000
    actual = np.empty((m,n), np.float32)
    compiled[(1,)](left, right.T if transpose_rhs else right, actual)
    tiny = np.ldexp(np.float32(1), -133 if precision == "bf16" else -24)
    expected = np.resize(np.array([1, -1, tiny], np.float32), m)[:, None] * np.where(np.arange(n)%2, 1, -1)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("row", [0, 2])
@pytest.mark.parametrize("offset", [0, 8])
def test_canonical_field_store_through_record_subview(tmp_path, row, offset):
    import triton_weft
    import triton_weft.language as tl
    from triton_weft.backends.weft.driver import WeftDriver
    from triton_weft.integrations import ggml_formats as formats

    encoded = '!weft_kernel.encoding<"Q8_0", "base", "Q8_0", []>'
    dense = '!weft_kernel.encoding<"i8", "dense", "dense.i8", []>'
    view = f'!weft_kernel.view<{encoded}, [3, 2, 32], [1, 2, 3]>'
    selected = f'!weft_kernel.slice<{encoded}, [1, 2, 32], [1, 2, 3]>'
    record = f'!weft_kernel.slice<{encoded}, [32], [3]>'
    field = f'!weft_kernel.slice<{dense}, [32], [3]>'
    piece = f'!weft_kernel.slice<{dense}, [8], [3]>'
    value = '!weft_kernel.value<si8, [8], [3]>'
    source = tmp_path / 'record_subview.weftir'
    source.write_text(f'''module {{
      "weft_kernel.encoding_decl"() <{{alignment = 2 : i64, bit_order = "lsb_first", byte_order = "little",
        elements = 32 : i64, field_bit_offsets = array<i64: 0, 16>, field_layouts = [[{{kind = "natural"}}], [{{kind = "natural"}}]],
        field_names = ["d", "q"], field_shapes = [array<i64>, array<i64: 32>], field_storage_bits = array<i64: 16, 256>,
        field_types = [f16, si8], kind = "base", layout_identity = "Q8_0", padding = array<i64>,
        storage_bits = 272 : i64, sym_name = "Q8_0"}}> : () -> ()
      "weft_kernel.kernel"() <{{arg_access = ["read", "readwrite"], arg_alias_sets = array<i64: 0, 0>,
        arg_names = ["X", "Y"], shape_symbols = [], strided_args = [], source = "canonical regression", sym_name = "record_subview"}}> ({{
      ^bb0(%x: !weft_kernel.view<{dense}, [8], [3]>, %y: {view}):
        %root = "weft_kernel.root_domain"() : () -> !weft_kernel.domain<"root", 0, -1, 0, "root", "exact">
        %row = arith.constant {row} : index
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %window = "weft_kernel.subview"(%y, %row) <{{offsets = array<i64: -1, 0, 0>, extents = array<i64: 1, 2, 32>}}> : ({view}, index) -> {selected}
        %record = "weft_kernel.slice"(%window, %zero, %one) <{{selectors = ["index", "index", "all"]}}> : ({selected}, index, index) -> {record}
        %field = "weft_kernel.field"(%record) <{{name = "q"}}> : ({record}) -> {field}
        %part = "weft_kernel.subview"(%field) <{{offsets = array<i64: {offset}>, extents = array<i64: 8>}}> : ({field}) -> {piece}
        %input = "weft_kernel.admit"(%x) : (!weft_kernel.view<{dense}, [8], [3]>) -> {value}
        "weft_kernel.commit"(%input, %part) : ({value}, {piece}) -> ()
        "weft_kernel.return"() : () -> ()
      }}) : () -> ()
    }}''')
    kernel = triton_weft.compile(str(source), target=WeftDriver().get_current_target(),
                            options={"num_cpu_threads": 1})
    source_bytes = np.arange(-8, 0, dtype=np.int8)
    storage = np.full((3, 2, 34), 77, dtype=np.uint8)
    expected = storage.copy()
    expected[row, 1, 2 + offset:10 + offset] = source_bytes.view(np.uint8)
    kernel[(1,)](source_bytes, tl.View(storage, encoding=formats.Q8_0, shape=(3, 2, 32)))
    np.testing.assert_array_equal(storage, expected)


@pytest.mark.parametrize("allow", [False, True])
@pytest.mark.parametrize("engine", ["auto", "onednn-brgemm-f32"])
@pytest.mark.parametrize("scale_carry", [False, True])
def test_brgemm_loop_accumulator_preserves_initial_snapshot(tmp_path, allow, engine, scale_carry):
    import triton_weft
    from triton_weft.backends.weft.driver import WeftDriver
    from weft_core.compiler import x86_target_capabilities

    target = WeftDriver().get_current_target()
    if target.arch != "x86_64" or not x86_target_capabilities(
            target.march, target.abi, target.vlen_bits)["onednn_brgemm"]["f32"]:
        pytest.skip("requires oneDNN f32 BRGEMM")
    def types(axes):
        enc = '!weft_kernel.encoding<"f32","dense","dense.f32",[]>'
        return (f'!weft_kernel.view<{enc},[80,80],{axes}>',
                f'!weft_kernel.value<f32,[80,80],{axes}>')
    av, at = types("[1,2]")
    bv, bt = types("[2,3]")
    cv, ct = types("[1,3]")
    flags = "{fastmath = #arith.fastmath<reassoc,contract>}" if allow else ""
    scale = (f'%initial="weft_kernel.binary"(%acc,%factor) <{{kind="mul"}}>:({ct},f32)->{ct}'
             if scale_carry else "")
    acc = "%initial" if scale_carry else "%acc"
    source = tmp_path / "accumulate.weftir"
    source.write_text(f'''module {{
      "weft_kernel.kernel"() <{{arg_access=["read","read","read","write"],
        arg_alias_sets=array<i64:0,1,2,3>, arg_names=["A","B","C","out"],
        shape_symbols=[], source="accumulate", sym_name="accumulate"}}> ({{
      ^bb0(%a:{av},%b:{bv},%c:{cv},%out:{cv}):
        %root="weft_kernel.root_domain"():()->!weft_kernel.domain<"root",0,-1,0,"root","exact">
        %x="weft_kernel.admit"(%a):({av})->{at}
        %y="weft_kernel.admit"(%b):({bv})->{bt}
        %init="weft_kernel.admit"(%c):({cv})->{ct}
        %zero=arith.constant 0:index
        %one=arith.constant 1:index
        %two=arith.constant 2:index
        %r=scf.for %iv=%zero to %two step %one iter_args(%acc=%init)->({ct}) {{
          %step="weft_kernel.binary"(%iv,%one) <{{kind="add"}}>:(index,index)->index
          %i="weft_kernel.cast"(%step):(index)->si64
          %factor="weft_kernel.cast"(%i):(si64)->f32
          %scaled="weft_kernel.binary"(%x,%factor) <{{kind="mul"}}>:({at},f32)->{at}
          {scale}
          %p="weft_kernel.contract"(%scaled,%y) <{{acc_type=f32,over=array<i64:2>,engine="{engine}"}}>:({at},{bt})->{ct}
          %sum="weft_kernel.binary"({acc},%p) <{{kind="add"}}> {flags}:({ct},{ct})->{ct}
          scf.yield %sum:{ct}
        }}
        %diff="weft_kernel.binary"(%r,%init) <{{kind="sub"}}>:({ct},{ct})->{ct}
        "weft_kernel.commit"(%diff,%out):({ct},{cv})->()
        "weft_kernel.return"():()->()
      }}):()->()
    }}''')
    kernel = triton_weft.compile(str(source), target=target,
                            options={"num_cpu_threads": 1, "contraction_backend": "onednn-brgemm"})
    import re
    calls = re.findall(r"call void @__weft_onednn_brgemm_execute\([^\n]+", kernel.asm["llir"])
    assert calls and any(re.search(r"i32(?: [a-z]+)* 1\)", c) for c in calls) == allow
    a = np.full((80, 80), 2, np.float32)
    b = np.eye(80, dtype=np.float32)
    init = np.full_like(a, 7)
    result = np.empty_like(a)
    kernel[(1,)](a, b, init, result)
    np.testing.assert_array_equal(result, init + 4 * a if scale_carry else 3 * a)
    np.testing.assert_array_equal(init, 7)


@pytest.mark.parametrize("multiple", ["%k", "%unrelated"])
def test_dynamic_brgemm_proves_the_reduction_extent(tmp_path, multiple):
    import triton_weft
    from triton_weft.compiler.errors import BackendCompilationError
    from triton_weft.backends.weft.driver import WeftDriver
    from weft_core.compiler import x86_target_capabilities

    target = WeftDriver().get_current_target()
    if target.arch != "x86_64" or not x86_target_capabilities(
            target.march, target.abi, target.vlen_bits)["onednn_brgemm"]["bf16"]:
        pytest.skip("requires BF16 oneDNN BRGEMM")
    def ty(shape, axes, dtype):
        enc = f'!weft_kernel.encoding<"{dtype}","dense","dense.{dtype}",[]>'
        return f'!weft_kernel.view<{enc},{shape},{axes}>', f'!weft_kernel.value<{dtype},{shape},{axes}>'
    va,a=ty('[16,-1]','[1,2]','bf16');vb,b=ty('[-1,16]','[2,3]','bf16');vc,c=ty('[16,16]','[1,3]','f32')
    path = tmp_path / 'dynamic_k.weftir'
    path.write_text(f'''module {{
    "weft_kernel.kernel"() <{{sym_name="test_prefix",source="contraction",arg_names=["A","B","Y","unrelated"],arg_access=["read","read","write","none"],arg_alias_sets=array<i64:0,1,2,-1>,shape_symbols=["K"]}}> ({{
    ^bb0(%a:{va},%b:{vb},%c:{vc},%unrelated:index):
    %root="weft_kernel.root_domain"():()->!weft_kernel.domain<"root",0,-1,0,"root","exact">
    %k="weft_kernel.symbol"() <{{kind="shape",name="K",choices=array<i64>}}>:()->index
    %div=arith.constant 2:index
    %zero=arith.constant 0:index
    %rem="weft_kernel.binary"({multiple},%div) <{{kind="mod"}}>:(index,index)->index
    %even="weft_kernel.compare"(%rem,%zero) <{{predicate="eq"}}>:(index,index)->i1
    "weft_kernel.assume"(%even):(i1)->()
    %x="weft_kernel.admit"(%a):({va})->{a}
    %y="weft_kernel.admit"(%b):({vb})->{b}
    %z="weft_kernel.outer_contract"(%x,%y) <{{acc_type=f32,over=array<i64:2>,engine="onednn-brgemm-bf16",allow_subnormal_ftz=true}}>:({a},{b})->{c}
    "weft_kernel.commit"(%z,%c):({c},{vc})->()
    "weft_kernel.return"():()->()
    }}):()->()
    }}''')

    if multiple == "%unrelated":
        with pytest.raises(BackendCompilationError, match="requires even reduction extent K"):
            triton_weft.compile(str(path), target=target)
        return
    compiled = triton_weft.compile(str(path), target=target)
    assert "__weft_onednn_brgemm_execute" in compiled.asm["llir"]


def _emit_rvv_v100_c(fn, *, options=None):
    from dataclasses import asdict
    from triton_weft import cpu
    from triton_weft.backends.weft.compiler import WeftBackend
    from triton_weft.compiler import ASTSource
    from weft_core import compiler as weft_c
    from weft_core.options import WeftOptions

    target = cpu.target("rvv-v100")
    backend = WeftBackend(target)
    opts = WeftOptions(
        matrix_extension=target.matrix_extension,
        data_cache=target.data_cache,
        **(options or {}),
    )
    src = ASTSource(fn, {}, {})
    ctx = backend.create_context()
    module = src.make_ir(
        target, opts, backend.get_codegen_implementation(opts), backend.get_module_map(), ctx
    )
    bindings = asdict(opts)
    bindings["meta"] = {}
    bindings.update(
        march=target.march, abi=target.abi, vlen_bits=target.vlen_bits, arch=target.arch
    )
    physical, _ = weft_c.lower(module, bindings)
    emitted = weft_c.emit(physical)
    c_source = emitted["intrinsic_c"]
    return str(physical), c_source[c_source.index("__attribute__((aligned"):]


def test_riscv_bitplane_merge_masked_add_sub_lowering():
    import triton_weft
    import triton_weft.language as tl
    from triton_weft.integrations import ggml_formats

    @triton_weft.encoding
    class BitplaneBlock32:
        layout = (tl.bitorder.lsb_first, tl.byteorder.little)
        alignment = 2
        elements = 32
        d: tl.f16
        qh: tl.u1[32] @ tl.grouped(elements=8) @ tl.bit_layers(elements=1, order=tl.lo_first)
        q: tl.u4[32] @ tl.grouped(elements=32) @ tl.bit_layers(elements=16, order=tl.lo_first)

    @triton_weft.encoding
    class BitplaneBlock256:
        layout = (tl.bitorder.lsb_first, tl.byteorder.little)
        alignment = 2
        elements = 256
        hmask: tl.u1[256] @ tl.grouped(elements=8) @ tl.bit_layers(elements=1, order=tl.lo_first)
        qs: tl.u2[256] @ tl.grouped(elements=128) @ tl.bit_layers(elements=32, order=tl.lo_first)
        d: tl.f16

    @triton_weft.jit(model="weft")
    def dequant_sub_i32(W: tl.View[BitplaneBlock32, (K,)], Y: tl.View[tl.f32, (K,)]):
        with tl.level.blocks(K, extent=32) as kb:
            w = tl.load(W[kb])
            q = tl.i32(w.q) - (tl.i32(w.qh) << tl.i32(4))
            tl.store(Y[kb], tl.f32(q) * tl.f32(w.d))

    @triton_weft.jit(model="weft")
    def vecdot_sub_i8(
        W: tl.View[BitplaneBlock32, (K,)],
        X: tl.View[ggml_formats.Q8_0, (K,)],
        Y: tl.View[tl.f32, (1,)],
    ):
        acc = tl.f32(0.0)
        with tl.level.blocks(K, extent=32) as kb:
            w = tl.load(W[kb])
            x = tl.load(X[kb])
            q = tl.i8(w.q) - (tl.i8(w.qh) << tl.i8(4))
            acc += (tl.f32(w.d) * tl.f32(x.d)) * tl.f32(
                tl.reduce_dot(q, x.q, over="k", acc_dtype=tl.i32)
            )
        tl.store(Y[0], acc)

    @triton_weft.jit(model="weft")
    def vecdot_add_mul_i8(
        W: tl.View[BitplaneBlock32, (K,)],
        X: tl.View[ggml_formats.Q8_0, (K,)],
        Y: tl.View[tl.f32, (1,)],
    ):
        acc = tl.f32(0.0)
        with tl.level.blocks(K, extent=32) as kb:
            w = tl.load(W[kb])
            x = tl.load(X[kb])
            q = tl.i8(w.q) + tl.i8(w.qh) * tl.i8(16)
            acc += (tl.f32(w.d) * tl.f32(x.d)) * tl.f32(
                tl.reduce_dot(q, x.q, over="k", acc_dtype=tl.i32)
            )
        tl.store(Y[0], acc)

    @triton_weft.jit(model="weft")
    def vecdot_rev_sub_i8(
        W: tl.View[BitplaneBlock32, (K,)],
        X: tl.View[ggml_formats.Q8_0, (K,)],
        Y: tl.View[tl.f32, (1,)],
    ):
        acc = tl.f32(0.0)
        with tl.level.blocks(K, extent=32) as kb:
            w = tl.load(W[kb])
            x = tl.load(X[kb])
            # Non-commutative: (bit << 4) - q is NOT masked vsub_vx_mu(q, 16).
            q = (tl.i8(w.qh) << tl.i8(4)) - tl.i8(w.q)
            acc += (tl.f32(w.d) * tl.f32(x.d)) * tl.f32(
                tl.reduce_dot(q, x.q, over="k", acc_dtype=tl.i32)
            )
        tl.store(Y[0], acc)

    @triton_weft.jit(model="weft")
    def vecdot_subtile_u1_256(
        W: tl.View[BitplaneBlock256, (K,)],
        X: tl.View[ggml_formats.Q8_K, (K,)],
        Y: tl.View[tl.f32, (1,)],
    ):
        acc = tl.f32(0.0)
        with tl.level.blocks(K, extent=256) as kb:
            w = tl.load(W[kb])
            x = tl.load(X[kb])
            s = tl.i32(0)
            with tl.level.subtiles(kb, extent=32) as sub:
                q = tl.i8(w.qs[sub]) - (tl.i8(w.hmask[sub]) << tl.i8(2))
                s += tl.reduce_dot(q, x.q[sub], over="k", acc_dtype=tl.i32)
            acc += (tl.f32(w.d) * tl.f32(x.ds)) * tl.f32(s)
        tl.store(Y[0], acc)

    _, c_i32 = _emit_rvv_v100_c(dequant_sub_i32, options={"lmul_eighths": 32})
    assert "__riscv_vlm_v_b8(" in c_i32
    assert "__riscv_vsub_vx_i32m4_mu(" in c_i32
    assert "__riscv_vmerge_vxm_" not in c_i32
    assert "__riscv_vsll_vx_" not in c_i32

    _, c_sub = _emit_rvv_v100_c(vecdot_sub_i8)
    assert "__riscv_vlm_v_b8(" in c_sub
    assert "__riscv_vsub_vx_i8m1_mu(" in c_sub
    assert "__riscv_vmerge_vxm_" not in c_sub
    assert "__riscv_vsll_vx_" not in c_sub

    _, c_add = _emit_rvv_v100_c(vecdot_add_mul_i8)
    assert "__riscv_vlm_v_b8(" in c_add
    assert "__riscv_vadd_vx_i8m1_mu(" in c_add
    assert "__riscv_vmerge_vxm_" not in c_add

    _, c_rev = _emit_rvv_v100_c(vecdot_rev_sub_i8)
    assert "__riscv_vsub_vx_i8m1_mu(" not in c_rev

    _, c_256 = _emit_rvv_v100_c(vecdot_subtile_u1_256)
    assert "__riscv_vlm_v_b8(" in c_256
    assert "__riscv_vlm_v_b32(" not in c_256
    assert "__riscv_vsub_vx_i8m1_mu(" in c_256
    assert "__riscv_vmerge_vxm_" not in c_256


def test_riscv_unsigned_bitmask_dot_reduction_lowering():
    import triton_weft
    import triton_weft.language as tl
    from triton_weft.integrations import ggml_formats

    @triton_weft.encoding
    class BitmaskBlock32:
        layout = (tl.bitorder.lsb_first, tl.byteorder.little)
        alignment = 2
        elements = 32
        d: tl.f16
        qh: tl.u1[32] @ tl.grouped(elements=8) @ tl.bit_layers(elements=1, order=tl.lo_first)
        q: tl.u4[32] @ tl.grouped(elements=32) @ tl.bit_layers(elements=16, order=tl.lo_first)

    @triton_weft.jit(model="weft")
    def mask_dot_single(
        W: tl.View[BitmaskBlock32, (K,)],
        X: tl.View[ggml_formats.Q8_0, (K,)],
        Y: tl.View[tl.f32, (1,)],
    ):
        acc = tl.f32(0.0)
        with tl.level.blocks(K, extent=32) as kb:
            w = tl.load(W[kb])
            x = tl.load(X[kb])
            hi = tl.reduce_dot(tl.i8(w.qh), x.q, over="k", acc_dtype=tl.i32)
            acc += (tl.f32(w.d) * tl.f32(x.d)) * tl.f32(hi)
        tl.store(Y[0], acc)

    @triton_weft.jit(model="weft")
    def mask_dot_fused(
        W: tl.View[BitmaskBlock32, (K,)],
        X: tl.View[ggml_formats.Q8_0, (K,)],
        Y: tl.View[tl.f32, (1,)],
    ):
        acc = tl.f32(0.0)
        with tl.level.blocks(K, extent=32) as kb:
            w = tl.load(W[kb])
            x = tl.load(X[kb])
            lo = tl.reduce_dot(tl.i8(w.q), x.q, over="k", acc_dtype=tl.i32)
            hi = tl.reduce_dot(tl.i8(w.qh), x.q, over="k", acc_dtype=tl.i32)
            acc += (tl.f32(w.d) * tl.f32(x.d)) * tl.f32(lo - (hi << tl.i32(4)))
        tl.store(Y[0], acc)

    _, c_single = _emit_rvv_v100_c(mask_dot_single)
    assert "__riscv_vlm_v_b8(" in c_single
    assert "__riscv_vwredsum_vs_i8m1_i16m1_tum(" in c_single
    assert "__riscv_vmerge_vxm_" not in c_single
    assert "__riscv_vwmul_" not in c_single

    _, c_fused = _emit_rvv_v100_c(mask_dot_fused)
    assert "__riscv_vwredsum_vs_i8mf2_i16m1_tum(" in c_fused
    assert "__riscv_vmerge_vxm_" not in c_fused


def test_riscv_integer_pointwise_shift_add_sub_mac_contraction():
    import triton_weft
    import triton_weft.language as tl
    from triton_weft.integrations import ggml_formats

    @triton_weft.encoding
    class MultiBitBlock32:
        layout = (tl.bitorder.lsb_first, tl.byteorder.little)
        alignment = 2
        elements = 32
        d: tl.f16
        qh: tl.u2[32] @ tl.grouped(elements=32) @ tl.bit_layers(elements=8, order=tl.lo_first)
        ql: tl.u4[32] @ tl.grouped(elements=32) @ tl.bit_layers(elements=16, order=tl.lo_first)

    @triton_weft.jit(model="weft")
    def shift_sub_dot(
        W: tl.View[MultiBitBlock32, (K,)],
        X: tl.View[ggml_formats.Q8_0, (K,)],
        Y: tl.View[tl.f32, (1,)],
    ):
        acc = tl.f32(0.0)
        with tl.level.blocks(K, extent=32) as kb:
            w = tl.load(W[kb])
            x = tl.load(X[kb])
            q = tl.i8(w.ql) - (tl.i8(w.qh) << tl.i8(4))
            acc += (tl.f32(w.d) * tl.f32(x.d)) * tl.f32(
                tl.reduce_dot(q, x.q, over="k", acc_dtype=tl.i32)
            )
        tl.store(Y[0], acc)

    @triton_weft.jit(model="weft")
    def shift_add_dot(
        W: tl.View[MultiBitBlock32, (K,)],
        X: tl.View[ggml_formats.Q8_0, (K,)],
        Y: tl.View[tl.f32, (1,)],
    ):
        acc = tl.f32(0.0)
        with tl.level.blocks(K, extent=32) as kb:
            w = tl.load(W[kb])
            x = tl.load(X[kb])
            q = tl.i8(w.ql) + (tl.i8(w.qh) << tl.i8(4))
            acc += (tl.f32(w.d) * tl.f32(x.d)) * tl.f32(
                tl.reduce_dot(q, x.q, over="k", acc_dtype=tl.i32)
            )
        tl.store(Y[0], acc)

    @triton_weft.jit(model="weft")
    def shift_rev_sub_dot(
        W: tl.View[MultiBitBlock32, (K,)],
        X: tl.View[ggml_formats.Q8_0, (K,)],
        Y: tl.View[tl.f32, (1,)],
    ):
        acc = tl.f32(0.0)
        with tl.level.blocks(K, extent=32) as kb:
            w = tl.load(W[kb])
            x = tl.load(X[kb])
            # Non-commutative: (qh << 4) - ql is NOT vnmsac(ql, 16, qh).
            q = (tl.i8(w.qh) << tl.i8(4)) - tl.i8(w.ql)
            acc += (tl.f32(w.d) * tl.f32(x.d)) * tl.f32(
                tl.reduce_dot(q, x.q, over="k", acc_dtype=tl.i32)
            )
        tl.store(Y[0], acc)

    _, c_sub = _emit_rvv_v100_c(shift_sub_dot)
    assert "__riscv_vnmsac_vx_i8m1(" in c_sub
    assert "__riscv_vsll_vx_i8m1(" not in c_sub

    _, c_add = _emit_rvv_v100_c(shift_add_dot)
    assert "__riscv_vmacc_vx_i8m1(" in c_add
    assert "__riscv_vsll_vx_i8m1(" not in c_add

    _, c_rev = _emit_rvv_v100_c(shift_rev_sub_dot)
    assert "__riscv_vnmsac_vx_i8m1(" not in c_rev
