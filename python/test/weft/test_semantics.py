"""Source semantics regressions independent of the benchmark harness."""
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


def test_openmp_rtld_global_libomp5_isolation(tmp_path):
    import os
    import shutil
    import subprocess
    import sys
    import textwrap

    c_compiler = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if c_compiler is None:
        pytest.skip("requires a host C compiler to build mock libomp.so.5")

    mock_src = tmp_path / "mock_old_omp.c"
    mock_src.write_text(textwrap.dedent("""\
        #include <stdlib.h>
        int weft_mock_omp5_calls = 0;
        void __kmpc_fork_call(void *loc, int argc, void *microtask, ...) {
          ++weft_mock_omp5_calls;
          abort();
        }
        int omp_get_max_threads(void) {
          ++weft_mock_omp5_calls;
          abort();
          return 1;
        }
    """))
    mock_dso = tmp_path / "libomp.so.5"
    subprocess.run(
        [c_compiler, "-shared", "-fPIC", "-Wl,-soname,libomp.so.5", str(mock_src), "-o", str(mock_dso)],
        check=True,
    )

    driver_script = tmp_path / "run_preloaded.py"
    driver_script.write_text(textwrap.dedent(f"""\
        from __future__ import annotations
        import ctypes
        import os
        import subprocess
        from pathlib import Path
        import numpy as np

        mock = ctypes.CDLL({str(mock_dso)!r}, mode=os.RTLD_GLOBAL)

        import triton_weft
        import triton_weft.language as tl
        import weft_core
        from weft_core import cpu
        from weft_core.toolchain import Toolchain

        @triton_weft.jit(model="weft")
        def scale_add(X: tl.View[tl.f32, (N,)], Y: tl.View[tl.f32, (N,)], Out: tl.View[tl.f32, (N,)]):
            with tl.level.rows(N, group=16) as rows:
                tl.store(Out[rows], tl.load(X[rows]) * tl.f32(3.0) + tl.load(Y[rows]))

        a = np.arange(64, dtype=np.float32)
        b = np.full(64, 5.0, dtype=np.float32)
        out = np.zeros_like(a)
        scale_add[(2,)](a, b, out)
        np.testing.assert_allclose(out, a * 3.0 + b)

        target = cpu.target("native")
        tool = Toolchain.resolve({{}}, target)
        work = Path({str(tmp_path)!r}) / "omp_dyn"
        work.mkdir()
        for rel, src in tool.runtime_files.items():
            dst = work / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(Path(src).read_bytes())
        kern_c = work / "dyn_omp.c"
        kern_c.write_text(
            "#include <omp.h>\\n"
            "void run_dyn(int *dst, int n) {{\\n"
            "  #pragma omp parallel for schedule(dynamic, 1) num_threads(2)\\n"
            "  for (int i = 0; i < n; ++i) dst[i] = i * 2 + (omp_get_num_threads() >= 1 ? 1 : 0);\\n"
            "}}\\n"
        )
        kern_so = work / "dyn_omp.so"
        target_flags = [] if target.arch == "x86_64" else [f"-march={{target.march}}", f"-mabi={{target.abi}}"]
        subprocess.run(
            [tool.cc, f"--target={{tool.target}}", *target_flags, *tool.cflags,
             "-O3", "-fPIC", "-shared", "-fopenmp", str(kern_c), *tool.ldflags, "-o", str(kern_so)],
            check=True,
        )
        lib = ctypes.CDLL(str(kern_so), mode=os.RTLD_LOCAL)
        arr = (ctypes.c_int * 16)()
        lib.run_dyn(arr, 16)
        assert list(arr) == [i * 2 + 1 for i in range(16)]
        assert ctypes.c_int.in_dll(mock, "weft_mock_omp5_calls").value == 0
    """))
    env = dict(os.environ)
    env.pop("WEFT_CORE_CC", None)
    env.pop("TRITON_WEFT_CC", None)
    env["TMPDIR"] = str(tmp_path)
    subprocess.run([sys.executable, str(driver_script)], check=True, env=env)


def test_external_weft_core_cc_discovers_and_isolates_openmp(tmp_path):
    import ctypes
    import os
    from pathlib import Path
    import shutil
    import struct
    import subprocess
    import sys
    import textwrap
    import weft_core
    from weft_core import cpu
    from weft_core.openmp import _SYMBOL_PREFIX_MAP, _gnu_hash, _sysv_hash
    from weft_core.toolchain import Toolchain

    pkg = Path(weft_core.__file__).resolve().parent
    base_tool = Toolchain.resolve({}, cpu.target("native"))
    src_clang = Path(base_tool.cc).resolve()

    # Locate an OpenMP header and DSO to synthesize a standalone external Clang + ../openmp tree
    omp_hdr = next((p for p in [pkg / "include" / "omp.h"] if p.is_file()), None)
    if omp_hdr is None:
        for flag in base_tool.cflags:
            if flag.startswith("-I") and (Path(flag[2:]) / "omp.h").is_file():
                omp_hdr = Path(flag[2:]) / "omp.h"
                break
    assert omp_hdr is not None and omp_hdr.is_file()

    assert base_tool.runtime_files, "expected OpenMP runtime_files on resolved native toolchain"
    src_omp_dso = Path(next(iter(base_tool.runtime_files.values()))).resolve()

    # Reconstruct an unisolated libomp.so (DT_SONAME=libomp.so.5 or libomp.so, __kmpc_* symbols)
    # so we exercise full external OpenMP discovery + isolation from scratch.
    raw = bytearray(src_omp_dso.read_bytes())
    e_shoff = struct.unpack_from("<Q", raw, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", raw, 58)
    shdrs = [list(struct.unpack_from("<IIQQQQIIQQ", raw, e_shoff + i * e_shentsize)) for i in range(e_shnum)]
    shstr = bytes(raw[shdrs[e_shstrndx][4]:shdrs[e_shstrndx][4] + shdrs[e_shstrndx][5]])
    secs = {shstr[s[0]:shstr.find(0, s[0])].decode("latin1"): s for s in shdrs}
    dynsym_s, dynstr_s, dynamic_s = secs[".dynsym"], secs[".dynstr"], secs[".dynamic"]
    dynstr = bytearray(raw[dynstr_s[4]:dynstr_s[4] + dynstr_s[5]])
    read_s = lambda off: dynstr[off:dynstr.find(0, off)].decode("latin1")
    for pos in range(dynamic_s[4], dynamic_s[4] + dynamic_s[5], 16):
        d_tag, d_val = struct.unpack_from("<qQ", raw, pos)
        if d_tag == 0:
            break
        if d_tag == 14:
            sn = read_s(d_val)
            if sn.startswith("libwmp"):
                restored_sn = sn.replace("wmp", "omp", 1).encode("latin1")
                dynstr[d_val:d_val + len(restored_sn)] = restored_sn
    nsyms = dynsym_s[5] // 24
    old_vers = [struct.unpack_from("<H", raw, secs[".gnu.version"][4] + i * 2)[0] for i in range(nsyms)] if ".gnu.version" in secs else [0] * nsyms
    syms = []
    for i in range(nsyms):
        sym = list(struct.unpack_from("<IBBHQQ", raw, dynsym_s[4] + i * 24))
        nm = read_s(sym[0])
        if sym[3] != 0 and nm:
            for orig_p, iso_p in _SYMBOL_PREFIX_MAP:
                if nm.startswith(iso_p):
                    nm = orig_p + nm[len(iso_p):]
                    dynstr[sym[0]:sym[0] + len(nm)] = nm.encode("latin1")
                    break
        syms.append([i, sym, nm])
    raw[dynstr_s[4]:dynstr_s[4] + dynstr_s[5]] = dynstr
    if ".gnu.hash" in secs:
        gh = secs[".gnu.hash"]
        nb, symoff, mw, sh2 = struct.unpack_from("<IIII", raw, gh[4])
        unh, hsh = syms[:symoff], [(_gnu_hash(e[2].encode("latin1")), e) for e in syms[symoff:]]
        hsh.sort(key=lambda item: item[0] % nb)
        o2n = {e[0]: idx for idx, e in enumerate(unh)}
        for idx, (_h, e) in enumerate(hsh, start=symoff):
            o2n[e[0]] = idx
        ordered = list(unh) + [e for _h, e in hsh]
        for ni, (_oi, sym, _nm) in enumerate(ordered):
            struct.pack_into("<IBBHQQ", raw, dynsym_s[4] + ni * 24, *sym)
        if ".gnu.version" in secs:
            for oi, ni in o2n.items():
                struct.pack_into("<H", raw, secs[".gnu.version"][4] + ni * 2, old_vers[oi])
        for s in secs.values():
            if s[1] == 4:
                for rp in range(s[4], s[4] + s[5], 24):
                    _ro, ri, _ra = struct.unpack_from("<QQq", raw, rp)
                    if ri >> 32:
                        struct.pack_into("<Q", raw, rp + 8, (o2n[ri >> 32] << 32) | (ri & 0xFFFFFFFF))
        bloom, buckets, chains = [0] * mw, [0] * nb, []
        for idx, (h, _e) in enumerate(hsh, start=symoff):
            bloom[(h // 64) % mw] |= (1 << (h % 64)) | (1 << ((h >> sh2) % 64))
            if buckets[h % nb] == 0:
                buckets[h % nb] = idx
            chains.append(h & ~1)
        for idx in range(len(chains)):
            if idx + 1 == len(chains) or (hsh[idx + 1][0] % nb) != (hsh[idx][0] % nb):
                chains[idx] |= 1
        p = gh[4] + 16
        for w in bloom:
            struct.pack_into("<Q", raw, p, w); p += 8
        for b in buckets:
            struct.pack_into("<I", raw, p, b); p += 4
        for c in chains:
            struct.pack_into("<I", raw, p, c); p += 4

    ext_root = tmp_path / "ext_sdk"
    ext_llvm = ext_root / "llvm"
    ext_omp = ext_root / "openmp"
    (ext_llvm / "bin").mkdir(parents=True)
    try:
        os.link(src_clang, ext_llvm / "bin" / "clang")
    except OSError:
        shutil.copy2(src_clang, ext_llvm / "bin" / "clang")
    if (src_clang.parent.parent / "lib" / "clang").is_dir():
        (ext_llvm / "lib").mkdir(parents=True)
        (ext_llvm / "lib" / "clang").symlink_to(src_clang.parent.parent / "lib" / "clang")
    (ext_omp / "include").mkdir(parents=True)
    (ext_omp / "lib").mkdir(parents=True)
    shutil.copyfile(omp_hdr, ext_omp / "include" / "omp.h")
    (ext_omp / "lib" / "libomp.so").write_bytes(raw)
    (ext_omp / "lib" / "libomp.so").chmod(0o755)

    c_compiler = shutil.which("gcc") or shutil.which("cc") or str(src_clang)
    mock_src = tmp_path / "mock_omp5.c"
    mock_src.write_text("void abort(void); void __kmpc_fork_call(void *l, int n, void *fn, ...) { abort(); }\n")
    mock_dso = tmp_path / "libomp.so.5"
    subprocess.run([c_compiler, "-shared", "-fPIC", "-Wl,-soname,libomp.so.5", str(mock_src), "-o", str(mock_dso)], check=True)

    sub = tmp_path / "check_ext_cc.py"
    sub.write_text(textwrap.dedent(f"""\
        import ctypes, os, subprocess
        from pathlib import Path
        ctypes.CDLL({str(mock_dso)!r}, mode=os.RTLD_GLOBAL)
        from weft_core import cpu
        from weft_core.toolchain import Toolchain

        target = cpu.target("native")
        tool = Toolchain.resolve({{}}, target)
        assert f"-I{{Path({str(ext_omp / 'include')!r}).resolve()}}" in tool.cflags
        assert any(k.startswith("lib/libwmp.so") for k in tool.runtime_files), tool.runtime_files
        assert tool.identity["openmp_header"]["path"] == str(Path({str(ext_omp / 'include' / 'omp.h')!r}).resolve())
        assert any(k.startswith("lib/libwmp.so") for k in tool.identity["runtime_files"])

        work = Path({str(tmp_path)!r}) / "ext_run"
        work.mkdir()
        kern_c = work / "k.c"
        kern_c.write_text(
            "#include <omp.h>\\n"
            "void run_ext(int *dst, int n) {{\\n"
            "  #pragma omp parallel for schedule(dynamic, 1) num_threads(2)\\n"
            "  for (int i = 0; i < n; ++i) dst[i] = i + 10;\\n"
            "}}\\n"
        )
        kern_so = work / "k.so"
        target_flags = [] if target.arch == "x86_64" else [f"-march={{target.march}}", f"-mabi={{target.abi}}"]
        subprocess.run(
            [tool.cc, f"--target={{tool.target}}", *target_flags, *tool.cflags,
             "-O3", "-fPIC", "-shared", "-fopenmp", str(kern_c), *tool.ldflags, "-o", str(kern_so)],
            check=True,
        )
        lib = ctypes.CDLL(str(kern_so), mode=os.RTLD_LOCAL)
        arr = (ctypes.c_int * 8)()
        lib.run_ext(arr, 8)
        assert list(arr) == [10, 11, 12, 13, 14, 15, 16, 17]
    """))
    env = dict(os.environ)
    env["WEFT_CORE_CC"] = str(ext_llvm / "bin" / "clang")
    env["WEFT_CACHE_DIR"] = str(tmp_path / "weft_cache")
    env["TMPDIR"] = str(tmp_path)
    subprocess.run([sys.executable, str(sub)], check=True, env=env)


def test_bundled_toolchain_intrinsic_and_standard_headers(tmp_path):
    import subprocess
    from weft_core import cpu
    from weft_core.toolchain import Toolchain

    target = cpu.target("native")
    tool = Toolchain.resolve({}, target)
    arch_headers = (
        "#include <immintrin.h>\n#include <x86intrin.h>\n"
        if target.arch == "x86_64"
        else "#include <riscv_vector.h>\n"
    )
    src = tmp_path / "headers_check.c"
    src.write_text(
        arch_headers
        + "#include <omp.h>\n"
        + "#include <stddef.h>\n"
        + "#include <stdint.h>\n"
        + "#include <stdbool.h>\n"
        + "#include <float.h>\n"
        + "#include <limits.h>\n"
        + "#include <stdarg.h>\n"
        + "#include <stdatomic.h>\n"
        + "int weft_header_probe(void) { return omp_get_max_threads() >= 1; }\n"
    )
    target_flags = [] if target.arch == "x86_64" else [f"-march={target.march}", f"-mabi={target.abi}"]
    subprocess.run(
        [tool.cc, f"--target={tool.target}", *target_flags, *tool.cflags,
         "-std=gnu11", "-O2", "-fPIC", "-fopenmp", "-c", str(src), "-o", str(tmp_path / "headers_check.o")],
        check=True,
    )
