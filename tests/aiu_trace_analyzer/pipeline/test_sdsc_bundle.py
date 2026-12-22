# Copyright 2026 IBM Corporation

import json
import pytest

from aiu_trace_analyzer.dialect import InputDialectTORCH
from aiu_trace_analyzer.pipeline import AbstractContext
from aiu_trace_analyzer.pipeline.sdsc_bundle import (
    SDSCBundleMatchContext,
    SDSCBundles,
    read_ideal_cycles,
    sdsc_bundle_match,
)
from aiu_trace_analyzer.types import GlobalIngestData, TraceEvent

GlobalIngestData()
_TORCH_JOB = GlobalIngestData.add_job_info(
    "sdsc_bundle_test_torch.pt.trace.json", InputDialectTORCH()
)

# 8 characters (uncached) and 16 characters (cached) bundle directory prefixes
_UNCACHED_PREFIX = "abcd1234"
_UNCACHED_DIR = "abcd1234_sdsc_fused_add_0_k1a2"
_UNCACHED_PROVENANCE_KERNEL_NAME = "spyre_kernel_v1_fused_add_mxdzpljbdqz64k4v#2"
_UNCACHED_WITHOUT_PROVENANCE_KERNEL_NAME = (
    "abcd1234_sdsc_fused_add_0_fjvtw18i/bundle.mlir#2"
)
_CACHED_KERNEL_NAME_PREFIX = "sdsc_"
_CACHED_PREFIX = "0123456789abcdef"
_CACHED_DIR = "0123456789abcdef75pbd3rhzlxvmds3omhzy3c6b5vgxoe2w2jy"
_CACHED_PROVENANCE_KERNEL_NAME = "spyre_kernel_v1_fused_linear_0_t4bsh522pavkslox#2"
_CACHED_WITHOUT_PROVENANCE_PREFIX = "abcdef0123456789"
_CACHED_WITHOUT_PROVENANCE_DIR = "abcdef012345678954n264vrjwz4pbv5j3ui6yjxbvekue4puwfq"
_CACHED_WITHOUT_PROVENANCE_KERNEL_NAME = (
    "abcdef012345678954n264vrjwz4pbv5j3ui6yjxbvekue4puwfq/bundle.mlir#2"
)


def _event(name: str = "evt", cat: str = "kernel", **args) -> TraceEvent:
    return TraceEvent(
        {
            "ph": "X",
            "cat": cat,
            "name": name,
            "ts": 1.0,
            "dur": 1.0,
            "pid": 0,
            "args": {"jobhash": _TORCH_JOB, **args},
        }
    )


def _write_sdsc_json(bundle_dir, handle_ids, fname="sdsc_0.json"):
    bundle_dir.mkdir(parents=True, exist_ok=True)
    content = {f"op{i}": {"debug_handle_": {"id": h}} for i, h in enumerate(handle_ids)}
    content["no_handle"] = {"something": 1}
    (bundle_dir / fname).write_text(json.dumps(content))


@pytest.fixture(autouse=True)
def reset_sdsc_bundles(monkeypatch):
    # SDSCBundles keeps its state in class attributes. Make sure the tests don't leak into each other.
    for attr, default in (
        ("inductor_base_dir", None),
        ("cache_inductor_base_dir", None),
        ("sdsc_bundle_dirs", {}),
        ("cache_sdsc_bundle_dirs", {}),
        ("sdsc_bundle_event_match", {}),
        ("sdsc_bundle_dirs_handles", {}),
        ("cache_sdsc_bundle_dirs_handles", {}),
    ):
        monkeypatch.setattr(SDSCBundles, attr, default)


@pytest.fixture
def compiler_dir(tmp_path):
    base = tmp_path / "compiler"
    _write_sdsc_json(base / "inductor-spyre" / _UNCACHED_DIR, [1, 2])
    _write_sdsc_json(base / "inductor-spyre" / "ffff0000_sdsc_other_1_zz9", [7])
    cache_dir = base / "inductor-spyre-cache" / _CACHED_DIR
    _write_sdsc_json(cache_dir, [10, 11])

    (cache_dir / "kernel_name.txt").write_text(
        f"{_CACHED_KERNEL_NAME_PREFIX}fused_linear\n"
    )
    cache_without_provenance_dir = (
        base / "inductor-spyre-cache" / _CACHED_WITHOUT_PROVENANCE_DIR
    )
    _write_sdsc_json(cache_without_provenance_dir, [12, 13])
    (cache_without_provenance_dir / "kernel_name.txt").write_text(
        f"{_CACHED_KERNEL_NAME_PREFIX}fused_linear\n"
    )
    # plain file next to bundle directories must be ignored
    (base / "inductor-spyre" / "not_a_dir.txt").write_text("x")
    return base


@pytest.fixture
def ctx(compiler_dir):
    return SDSCBundleMatchContext(compiler_info=str(compiler_dir))


# ----------------------------------------------------------------
# Context Setup / SDSCBundles Accessors
# ----------------------------------------------------------------


def test_context_init_discovers_bundles(ctx, compiler_dir):
    assert SDSCBundles.get_inductor_base_dir() == compiler_dir / "inductor-spyre"
    assert (
        SDSCBundles.get_cache_inductor_base_dir()
        == compiler_dir / "inductor-spyre-cache"
    )

    assert sorted(SDSCBundles.get_sdsc_bundle_dir_names()) == sorted(
        [_UNCACHED_DIR, "ffff0000_sdsc_other_1_zz9"]
    )
    assert len(SDSCBundles.get_sdsc_bundle_dirs()) == 2
    base = compiler_dir / "inductor-spyre"
    assert sorted(SDSCBundles.get_sdsc_bundle_dirs()) == sorted(
        [base / _UNCACHED_DIR, base / "ffff0000_sdsc_other_1_zz9"]
    )
    assert (
        SDSCBundles.get_sdsc_bundle_dir(_UNCACHED_DIR)
        == compiler_dir / "inductor-spyre" / _UNCACHED_DIR
    )
    assert SDSCBundles.get_sdsc_bundle_dir("missing") is None

    assert sorted(SDSCBundles.get_cache_sdsc_bundle_dir_names()) == sorted(
        [_CACHED_DIR, _CACHED_WITHOUT_PROVENANCE_DIR]
    )
    assert len(SDSCBundles.get_cache_sdsc_bundle_dirs()) == 2
    base_cache = compiler_dir / "inductor-spyre-cache"
    assert sorted(SDSCBundles.get_cache_sdsc_bundle_dirs()) == sorted(
        [base_cache / _CACHED_DIR, base_cache / _CACHED_WITHOUT_PROVENANCE_DIR]
    )
    assert (
        SDSCBundles.get_cache_sdsc_bundle_dir(_CACHED_DIR)
        == compiler_dir / "inductor-spyre-cache" / _CACHED_DIR
    )
    assert (
        SDSCBundles.get_cache_sdsc_bundle_dir(_CACHED_WITHOUT_PROVENANCE_DIR)
        == compiler_dir / "inductor-spyre-cache" / _CACHED_WITHOUT_PROVENANCE_DIR
    )
    assert SDSCBundles.get_cache_sdsc_bundle_dir("missing") is None


def test_context_init_collects_debug_handles(ctx):
    assert SDSCBundles.get_sdsc_bundle_dir_handles(_UNCACHED_DIR) == {1, 2}
    assert SDSCBundles.get_sdsc_bundle_dirs_handles()["ffff0000_sdsc_other_1_zz9"] == {
        7
    }
    assert SDSCBundles.get_sdsc_bundle_dir_handles("missing") is None

    assert SDSCBundles.get_cache_sdsc_bundle_dir_handles(_CACHED_DIR) == {10, 11}
    assert SDSCBundles.get_cache_sdsc_bundle_dir_handles(
        _CACHED_WITHOUT_PROVENANCE_DIR
    ) == {12, 13}
    assert SDSCBundles.get_cache_sdsc_bundle_dirs_handles() == {
        _CACHED_DIR: {10, 11},
        _CACHED_WITHOUT_PROVENANCE_DIR: {12, 13},
    }
    assert SDSCBundles.get_cache_sdsc_bundle_dir_handles("missing") is None


def test_context_init_without_bundle_dirs(tmp_path):
    SDSCBundleMatchContext(compiler_info=str(tmp_path / "does_not_exist"))
    assert SDSCBundles.get_sdsc_bundle_dirs() == []
    assert SDSCBundles.get_cache_sdsc_bundle_dirs() == []
    assert SDSCBundles.get_sdsc_bundle_dirs_handles() == {}
    assert SDSCBundles.get_cache_sdsc_bundle_dirs_handles() == {}


def test_get_sdsc_bundle_event_match_dir_default():
    assert SDSCBundles.get_sdsc_bundle_event_match_dir("unknown") == ""
    SDSCBundles.sdsc_bundle_event_match["known"] = "dir"
    assert SDSCBundles.get_sdsc_bundle_event_match_dir("known") == "dir"


# ----------------------------------------------------------------
# _get_cache_kernel_name
# ----------------------------------------------------------------


@pytest.mark.parametrize("cache_dir", [_CACHED_DIR, _CACHED_WITHOUT_PROVENANCE_DIR])
def test_get_cache_kernel_name(ctx, cache_dir):
    assert ctx._get_cache_kernel_name(cache_dir) == "fused_linear"


def test_get_cache_kernel_name_unknown_dir(ctx):
    assert ctx._get_cache_kernel_name("missing") is None


@pytest.mark.parametrize("cache_dir", [_CACHED_DIR, _CACHED_WITHOUT_PROVENANCE_DIR])
def test_get_cache_kernel_name_missing_file(ctx, compiler_dir, cache_dir):
    (compiler_dir / "inductor-spyre-cache" / cache_dir / "kernel_name.txt").unlink()
    assert ctx._get_cache_kernel_name(cache_dir) is None


@pytest.mark.parametrize("content", ["", "no_prefix_here\n"])
def test_get_cache_kernel_name_invalid_content(ctx, compiler_dir, content):
    (
        compiler_dir / "inductor-spyre-cache" / _CACHED_DIR / "kernel_name.txt"
    ).write_text(content)
    assert ctx._get_cache_kernel_name(_CACHED_DIR) is None


# ----------------------------------------------------------------
# _truncate_event_name
# ----------------------------------------------------------------


@pytest.mark.parametrize(
    "name, expected",
    [
        (None, None),
        ("", None),
        (
            "spyre_kernel_v1_fused_bmm_transpose_view_t4bsh522pavkslox#2",
            "fused_bmm_transpose_view",
        ),
        ("spyre_kernel_v1_fused_linear_t4bsh522pavkslox", "fused_linear"),
        ("cdb153c1_sdsc_fused_add_0_abc", "fused_add"),
        ("sdsc_fused_add_0_abc", "fused_add"),
        ("plain_kernel", "plain_kernel"),
    ],
)
def test_truncate_event_name(ctx, name, expected):
    assert ctx._truncate_event_name(name) == expected


# ----------------------------------------------------------------
# _apply_bundle_match
# ----------------------------------------------------------------


def test_apply_bundle_match_keeps_original_name(ctx):
    event = ctx._apply_bundle_match(_event("evt"), "cdb153c1_sdsc_fused_add_0_abc")
    assert event["args"]["orig_name"] == "evt"
    assert event["name"] == "fused_add"


def test_apply_bundle_match_name_contained_in_source(ctx):
    event = ctx._apply_bundle_match(_event("bundle"), "bundle_name")
    assert event["args"]["orig_name"] == "bundle_name"
    assert event["name"] == "bundle_name"


def test_apply_bundle_match_strips_digits_and_trailing_underscores(ctx):
    event = ctx._apply_bundle_match(_event("evt"), "plain_kernel_12")
    assert event["args"]["orig_name"] == "evt"
    assert event["name"] == "plain_kernel"


# ----------------------------------------------------------------
# check_bundle_match
# ----------------------------------------------------------------


def test_check_bundle_match_ignores_non_kernel(ctx):
    event = _event("evt", cat="cpu_op")
    assert ctx.check_bundle_match(event) == [event]
    assert event["name"] == "evt"
    assert "orig_name" not in event["args"]
    assert SDSCBundles.sdsc_bundle_event_match == {}


@pytest.mark.parametrize(
    "event_name",
    [
        _UNCACHED_PROVENANCE_KERNEL_NAME,
        _UNCACHED_WITHOUT_PROVENANCE_KERNEL_NAME,
    ],
)
def test_match_by_uncached_bundle_directory_prefix(ctx, event_name):
    event = _event(event_name, sdsc_bundle_dir_prefix=_UNCACHED_PREFIX)
    result = ctx.check_bundle_match(event)
    assert len(result) == 1
    assert result[0]["name"] == "fused_add"
    assert result[0]["args"]["orig_name"] == event_name
    assert SDSCBundles.get_sdsc_bundle_event_match_dir(event_name) == _UNCACHED_DIR


@pytest.mark.parametrize(
    "event_name, event_bundle_dir_prefix, bundle_event_match_dir",
    [
        (_CACHED_PROVENANCE_KERNEL_NAME, _CACHED_PREFIX, _CACHED_DIR),
        (
            _CACHED_WITHOUT_PROVENANCE_KERNEL_NAME,
            _CACHED_WITHOUT_PROVENANCE_PREFIX,
            _CACHED_WITHOUT_PROVENANCE_DIR,
        ),
    ],
)
def test_match_by_cached_bundle_directory_prefix_uses_kernel_name(
    ctx, event_name, event_bundle_dir_prefix, bundle_event_match_dir
):
    event = _event(event_name, sdsc_bundle_dir_prefix=event_bundle_dir_prefix)
    result = ctx.check_bundle_match(event)
    assert len(result) == 1
    assert result[0]["name"] == "fused_linear"
    assert result[0]["args"]["orig_name"] == event_name
    assert (
        SDSCBundles.get_sdsc_bundle_event_match_dir(event_name)
        == bundle_event_match_dir
    )


def test_unmatched_prefix_without_handles_leaves_event_untouched(ctx):
    event = _event("evt", sdsc_bundle_dir_prefix="deadbeef")
    result = ctx.check_bundle_match(event)[0]
    assert result["name"] == "evt"
    assert "orig_name" not in result["args"]
    assert SDSCBundles.sdsc_bundle_event_match == {}


def test_prefix_of_unsupported_length_is_not_matched(ctx):
    event = _event("evt", sdsc_bundle_dir_prefix="abcd")
    result = ctx.check_bundle_match(event)[0]
    assert result["name"] == "evt"
    assert SDSCBundles.sdsc_bundle_event_match == {}


def test_unmatched_prefix_falls_back_to_debug_handles(ctx):
    event = _event("evt", sdsc_bundle_dir_prefix="deadbeef", debug_handles=[1, 2])
    result = ctx.check_bundle_match(event)[0]
    assert result["name"] == "fused_add"
    assert SDSCBundles.get_sdsc_bundle_event_match_dir("evt") == _UNCACHED_DIR


def test_match_by_debug_handles_uncached(ctx):
    result = ctx.check_bundle_match(
        _event(_UNCACHED_PROVENANCE_KERNEL_NAME, debug_handles=[2, 1])
    )[0]
    assert result["name"] == "fused_add"
    assert result["args"]["orig_name"] == _UNCACHED_PROVENANCE_KERNEL_NAME
    assert (
        SDSCBundles.get_sdsc_bundle_event_match_dir(_UNCACHED_PROVENANCE_KERNEL_NAME)
        == _UNCACHED_DIR
    )


@pytest.mark.parametrize(
    "event_name, event_bundle_dir_prefix, event_debug_handles, bundle_event_match_dir",
    [
        (_CACHED_PROVENANCE_KERNEL_NAME, _CACHED_PREFIX, [10, 11], _CACHED_DIR),
        (
            _CACHED_WITHOUT_PROVENANCE_KERNEL_NAME,
            _CACHED_WITHOUT_PROVENANCE_PREFIX,
            [12, 13],
            _CACHED_WITHOUT_PROVENANCE_DIR,
        ),
    ],
)
def test_match_by_debug_handles_cached(
    ctx,
    event_name,
    event_bundle_dir_prefix,
    event_debug_handles,
    bundle_event_match_dir,
):
    result = ctx.check_bundle_match(
        _event(event_name, debug_handles=event_debug_handles)
    )[0]
    assert result["name"] == "fused_linear"
    assert (
        SDSCBundles.get_sdsc_bundle_event_match_dir(event_name)
        == bundle_event_match_dir
    )


def test_debug_handles_must_match_exactly(ctx):
    result = ctx.check_bundle_match(_event("evt", debug_handles=[1]))[0]
    assert result["name"] == "evt"
    assert "orig_name" not in result["args"]
    assert SDSCBundles.sdsc_bundle_event_match == {}


@pytest.mark.parametrize(
    "expected_orig_name, expected_name, expected_bundle_event_match, bundle_prefix",
    [
        (
            "/tmp/x/inductor-spyre/abcd1234_sdsc_fused_add_0_k1a2/bundle.mlir#2",
            "fused_add",
            _UNCACHED_DIR,
            None,
        ),
        (
            "abcd1234_sdsc_fused_add_0_k1a2/spyreCodeDir/foo",
            "fused_add",
            _UNCACHED_DIR,
            None,
        ),
        (
            "abcd1234_sdsc_fused_add_0_k1a2/bundle.mlir#2",
            "fused_add",
            _UNCACHED_DIR,
            None,
        ),
        (
            "abcd1234_sdsc_fused_add_0_k1a2/bundle.mlir#2",
            "fused_add",
            _UNCACHED_DIR,
            _UNCACHED_PREFIX,
        ),
        (
            _CACHED_WITHOUT_PROVENANCE_KERNEL_NAME,
            "fused_linear",
            _CACHED_WITHOUT_PROVENANCE_DIR,
            _CACHED_WITHOUT_PROVENANCE_PREFIX,
        ),
    ],
)
def test_match_without_provenance(
    ctx, expected_orig_name, expected_name, expected_bundle_event_match, bundle_prefix
):
    if bundle_prefix:
        result = ctx.check_bundle_match(
            _event(expected_orig_name, sdsc_bundle_dir_prefix=bundle_prefix)
        )[0]
    else:
        result = ctx.check_bundle_match(_event(expected_orig_name))[0]
    assert result["name"] == expected_name
    assert result["args"]["orig_name"] == expected_orig_name
    assert (
        SDSCBundles.get_sdsc_bundle_event_match_dir(expected_orig_name)
        == expected_bundle_event_match
    )


def test_legacy_path_does_not_search_cache_dirs(ctx):
    name = _CACHED_DIR + "zwrx5ec372a3oqm2d7xgypzd4lyvvfjegtbi/bundle.mlir"
    result = ctx.check_bundle_match(_event(name))[0]
    assert result["name"] == name
    assert "orig_name" not in result["args"]
    assert SDSCBundles.sdsc_bundle_event_match == {}


def test_match_by_legacy_path_name_is_bundle_prefix(ctx):
    # Event name is contained in the bundle directory name so the directory name is kept as orig_name.
    result = ctx.check_bundle_match(_event("abcd1234_sdsc"))[0]
    assert result["name"] == "fused_add"
    assert result["args"]["orig_name"] == _UNCACHED_DIR
    assert SDSCBundles.get_sdsc_bundle_event_match_dir(_UNCACHED_DIR) == _UNCACHED_DIR


def test_legacy_path_without_match(ctx):
    result = ctx.check_bundle_match(_event("something_else"))[0]
    assert result["name"] == "something_else"
    assert "orig_name" not in result["args"]
    assert SDSCBundles.sdsc_bundle_event_match == {}


def test_legacy_path_with_empty_name(ctx):
    result = ctx.check_bundle_match(_event(""))[0]
    assert result["name"] == ""
    assert SDSCBundles.sdsc_bundle_event_match == {}


def test_legacy_path_not_used_when_handles_given_but_unmatched(ctx):
    name = _UNCACHED_WITHOUT_PROVENANCE_KERNEL_NAME
    result = ctx.check_bundle_match(_event(name, debug_handles=[99]))[0]
    assert result["name"] == name
    assert SDSCBundles.sdsc_bundle_event_match == {}


def test_legacy_path_not_used_when_prefix_given_but_unmatched(ctx):
    name = _UNCACHED_WITHOUT_PROVENANCE_KERNEL_NAME
    result = ctx.check_bundle_match(_event(name, sdsc_bundle_dir_prefix="deadbeef"))[0]
    assert result["name"] == name
    assert SDSCBundles.sdsc_bundle_event_match == {}


# ----------------------------------------------------------------
# sdsc_bundle_match
# ----------------------------------------------------------------


def test_sdsc_bundle_match_stage(ctx):
    result = sdsc_bundle_match(
        _event("evt", sdsc_bundle_dir_prefix=_UNCACHED_PREFIX), ctx
    )
    assert len(result) == 1
    assert result[0]["name"] == "fused_add"


def test_sdsc_bundle_match_requires_sdsc_context():
    with pytest.raises(AssertionError):
        sdsc_bundle_match(_event(), AbstractContext())


# ----------------------------------------------------------------
# read_ideal_cycles
# ----------------------------------------------------------------


def _write_ideal_cycles(base, dir_name, entries):
    perf = base / dir_name / "perf"
    perf.mkdir(parents=True, exist_ok=True)
    (perf / "ideal_cycles.json").write_text(json.dumps(entries))


def test_read_ideal_cycles_from_uncached_bundle(ctx, compiler_dir):
    _write_ideal_cycles(
        compiler_dir / "inductor-spyre",
        _UNCACHED_DIR,
        [
            {"sdsc_name": "sdsc_0", "ideal_cycles": 0, "op_category": "pointwise"},
            {"sdsc_name": "TOTAL", "ideal_cycles": 123, "op_category": "ALL"},
        ],
    )
    assert read_ideal_cycles(_UNCACHED_DIR, with_cache=False) == (123, "ALL")


def test_read_ideal_cycles_from_cached_bundle(ctx, compiler_dir):
    _write_ideal_cycles(
        compiler_dir / "inductor-spyre-cache",
        _CACHED_DIR,
        [
            {"sdsc_name": "TOTAL", "ideal_cycles": 77, "op_category": "ALL"},
        ],
    )
    assert read_ideal_cycles(_CACHED_DIR, with_cache=True) == (77, "ALL")
    # The same directory name is not looked up in the uncached location.
    assert read_ideal_cycles(_CACHED_DIR, with_cache=False) == (0.00, "NA")


def test_read_ideal_cycles_missing_file(ctx):
    assert read_ideal_cycles(_UNCACHED_DIR, with_cache=False) == (0.00, "NA")


def test_read_ideal_cycles_without_total_entry(ctx, compiler_dir):
    _write_ideal_cycles(
        compiler_dir / "inductor-spyre",
        _UNCACHED_DIR,
        [
            {"sdsc_name": "sdsc_0", "ideal_cycles": 0, "op_category": "pointwise"},
        ],
    )
    assert read_ideal_cycles(_UNCACHED_DIR, with_cache=False) == (0.00, "NA")
