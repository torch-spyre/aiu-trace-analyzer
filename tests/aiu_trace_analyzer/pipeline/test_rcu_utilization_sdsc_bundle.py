# Copyright 2026 IBM Corporation

import json
import pytest

from aiu_trace_analyzer.dialect import InputDialectTORCH
from aiu_trace_analyzer.pipeline.rcu_utilization import (
    RCU_pt_util_counter_name,
    RCU_pt_util_counter_unit,
    MultiRCUUtilizationContext,
    RCUUtilizationContext,
    compute_utilization,
    compute_utilization_fingerprints,
)
from aiu_trace_analyzer.pipeline.sdsc_bundle import SDSCBundleMatchContext, SDSCBundles
from aiu_trace_analyzer.types import GlobalIngestData, TraceEvent

GlobalIngestData()
_TORCH_JOB = GlobalIngestData.add_job_info(
    "rcu_sdsc_test_torch.pt.trace.json", InputDialectTORCH()
)

_POSTFIX = " Cmpt Exec"
_SDSC_BUNDLE_MLIR_FILE_NAME = "bundle.mlir"
_UNCACHED_BUNDLE_DIR = "abcd1234_sdsc_fused_add_0_k1a2"
_UNCACHED_BUNDLE_DIR_PREFIX = "abcd1234"
_CACHED_BUNDLE_DIR = "0123456789abcdef75pbd3rhzlxvmds3omhzy3c6b5vgxoe2w2jy"
_CACHED_BUNDLE_DIR_PREFIX = "0123456789abcdef"
_CACHED_KERNEL_NAME_FILE = "sdsc_fused_linear\n"
_UNCACHED_BUNDLE_CYCLES = 500
_CACHED_BUNDLE_CYCLES = 300
_FREQ = 1000000  # SOC and Core Frequency 1 MHz (ideal duration in us == cycles / _FREQ)


def _event(name: str = "evt", ts: float = 10.0, dur: float = 1.0, **args) -> TraceEvent:
    return TraceEvent(
        {
            "ph": "X",
            "cat": "kernel",
            "name": name,
            "ts": ts,
            "dur": dur,
            "pid": 0,
            "args": {"jobhash": _TORCH_JOB, **args},
        }
    )


def _write_ideal_cycles(bundle_dir, total_cycles, category):
    perf = bundle_dir / "perf"
    perf.mkdir(parents=True)
    (perf / "ideal_cycles.json").write_text(
        json.dumps(
            [
                {"sdsc_name": "sdsc_0", "ideal_cycles": 0, "op_category": "other_cat"},
                {
                    "sdsc_name": "TOTAL",
                    "ideal_cycles": total_cycles,
                    "op_category": category,
                },
            ]
        )
    )


@pytest.fixture(autouse=True)
def reset_sdsc_bundles(monkeypatch):
    # SDSCBundles keeps its state in class attributes; isolate the tests from each other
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
    _write_ideal_cycles(
        base / "inductor-spyre" / _UNCACHED_BUNDLE_DIR, _UNCACHED_BUNDLE_CYCLES, "ALL"
    )
    _write_ideal_cycles(
        base / "inductor-spyre-cache" / _CACHED_BUNDLE_DIR, _CACHED_BUNDLE_CYCLES, "ALL"
    )
    # Cached bundles are matched by the kernel name stored in kernel_name.txt
    (base / "inductor-spyre-cache" / _CACHED_BUNDLE_DIR / "kernel_name.txt").write_text(
        _CACHED_KERNEL_NAME_FILE
    )
    return base


@pytest.fixture
def sdsc_ctx(compiler_dir):
    return SDSCBundleMatchContext(compiler_info=str(compiler_dir))


@pytest.fixture
def rcu_dir(sdsc_ctx, compiler_dir, tmp_path):
    return RCUUtilizationContext(
        compiler_info=str(compiler_dir),
        csv_fname=f"{tmp_path}/out.json",
        soc_freq=_FREQ,
        core_freq=_FREQ,
    )


@pytest.fixture
def multircu_dir(sdsc_ctx, compiler_dir, tmp_path):
    return MultiRCUUtilizationContext(
        compiler_info=str(compiler_dir),
        csv_fname=f"{tmp_path}/out.json",
        soc_freq=_FREQ,
        core_freq=_FREQ,
    )


# ----------------------------------------------------------------
# RCUUtilizationContext table from inductor dirs
# ----------------------------------------------------------------


def test_extract_tables_from_inductor_dir_reads_ideal_cycles(rcu_dir):
    assert len(rcu_dir.kernel_cycles) == 1
    table = next(iter(rcu_dir.kernel_cycles.values()))
    assert table == {
        _UNCACHED_BUNDLE_DIR + _POSTFIX: _UNCACHED_BUNDLE_CYCLES,
        _CACHED_BUNDLE_DIR + _POSTFIX: _CACHED_BUNDLE_CYCLES,
    }


def test_extract_tables_from_inductor_dir_maps_categories(rcu_dir):
    fprint = next(iter(rcu_dir.kernel_cycles))
    cat_map = rcu_dir.kernel_cat_map[fprint]
    assert cat_map[_UNCACHED_BUNDLE_DIR + _POSTFIX] == "ALL"
    assert cat_map[_CACHED_BUNDLE_DIR + _POSTFIX] == "ALL"


def test_extract_tables_from_inductor_dir_skips_zero_cycle_kernels(
    sdsc_ctx, compiler_dir, tmp_path
):
    zero_dir = compiler_dir / "inductor-spyre" / "ffff0000_sdsc_zero_1_zz9"
    _write_ideal_cycles(zero_dir, 0, "ALL")
    SDSCBundleMatchContext(
        compiler_info=str(compiler_dir)
    )  # Re-scan to pick up the new bundle
    rcu = RCUUtilizationContext(
        compiler_info=str(compiler_dir),
        csv_fname=f"{tmp_path}/out.json",
        soc_freq=_FREQ,
        core_freq=_FREQ,
    )
    fprint = next(iter(rcu.kernel_cycles))
    assert "ffff0000_sdsc_zero_1_zz9" + _POSTFIX not in rcu.kernel_cycles[fprint]
    # The category is still registered
    assert rcu.kernel_cat_map[fprint]["ffff0000_sdsc_zero_1_zz9" + _POSTFIX] == "ALL"


def test_get_cycles_from_inductor_dir_table(rcu_dir):
    fprint = next(iter(rcu_dir.kernel_cycles))
    assert (
        rcu_dir.get_cycles(_UNCACHED_BUNDLE_DIR + _POSTFIX, fprint)
        == _UNCACHED_BUNDLE_CYCLES
    )
    assert rcu_dir.get_cycles("unknown" + _POSTFIX, fprint) == 0


# ----------------------------------------------------------------
#  MultiRCUUtilizationContext stack selection
# ----------------------------------------------------------------


def test_directory_selects_torch_spyre_stack(multircu_dir):
    assert multircu_dir.stack == "torch-spyre"
    # A single RCU context (rank 0) serves all events. rank_factor 0 maps every event PID to it
    assert len(multircu_dir.rcuctx) == 1
    assert list(multircu_dir.rcuctx.keys()) == [0]
    assert isinstance(multircu_dir.rcuctx[0], RCUUtilizationContext)
    assert multircu_dir.rank_factor == 0


def test_logfile_selects_sendnn_stack(tmp_path):
    ctx = MultiRCUUtilizationContext(
        compiler_info="tests/test_data/dt_cycles_table.log",
        csv_fname=f"{tmp_path}/out.json",
        soc_freq=_FREQ,
        core_freq=_FREQ,
    )
    assert ctx.stack == "sendnn"


# ----------------------------------------------------------------
# extract_kernel_from_event_name (torch-spyre)
# ----------------------------------------------------------------


@pytest.mark.parametrize(
    "event_bundle_dir_prefix, bundle_dir",
    [
        (_UNCACHED_BUNDLE_DIR_PREFIX, _UNCACHED_BUNDLE_DIR),
        (_CACHED_BUNDLE_DIR_PREFIX, _CACHED_BUNDLE_DIR),
    ],
)
def test_extract_kernel_uses_matched_bundle_dir(
    multircu_dir, sdsc_ctx, event_bundle_dir_prefix, bundle_dir
):
    event = sdsc_ctx.check_bundle_match(
        _event("evt", sdsc_bundle_dir_prefix=event_bundle_dir_prefix)
    )[0]
    assert event["args"]["orig_name"] == "evt"
    assert multircu_dir.extract_kernel_from_event_name(event) == bundle_dir + _POSTFIX


def test_extract_kernel_uses_matched_bundle_dir_for_renamed_event(
    multircu_dir, sdsc_ctx
):
    # Event name is part of the bundle directory name
    event = sdsc_ctx.check_bundle_match(
        _event(_UNCACHED_BUNDLE_DIR + "/" + _SDSC_BUNDLE_MLIR_FILE_NAME)
    )[0]
    assert (
        multircu_dir.extract_kernel_from_event_name(event)
        == _UNCACHED_BUNDLE_DIR + _POSTFIX
    )


def test_extract_kernel_legacy_path_does_not_match_cached_bundle(
    multircu_dir, sdsc_ctx
):
    # The legacy path matcher only looks at uncached bundles -> fallback to event name
    event = sdsc_ctx.check_bundle_match(
        _event(_CACHED_BUNDLE_DIR + "/" + _SDSC_BUNDLE_MLIR_FILE_NAME)
    )[0]
    assert (
        multircu_dir.extract_kernel_from_event_name(event)
        == _CACHED_BUNDLE_DIR + "/" + _SDSC_BUNDLE_MLIR_FILE_NAME + _POSTFIX
    )


def test_extract_kernel_without_orig_name_falls_back_to_event_name(multircu_dir):
    event = _event("plain_kernel")
    assert "orig_name" not in event["args"]
    assert (
        multircu_dir.extract_kernel_from_event_name(event) == "plain_kernel" + _POSTFIX
    )


def test_extract_kernel_with_unmatched_orig_name_falls_back_to_event_name(multircu_dir):
    event = _event("plain_kernel", orig_name="not_in_event_match")
    assert (
        multircu_dir.extract_kernel_from_event_name(event) == "plain_kernel" + _POSTFIX
    )


def test_extract_kernel_does_not_duplicate_postfix(multircu_dir):
    event = _event("plain_kernel" + _POSTFIX)
    assert (
        multircu_dir.extract_kernel_from_event_name(event) == "plain_kernel" + _POSTFIX
    )


# ----------------------------------------------------------------
# PT Active Utilization for kernel events
# ----------------------------------------------------------------


def _run_utilization(ctx, sdsc_ctx, event):
    event = sdsc_ctx.check_bundle_match(event)[0]
    compute_utilization_fingerprints(event, ctx)
    ctx.update_fprint_matches()
    return compute_utilization(event, ctx)


@pytest.mark.parametrize(
    "event_bundle_dir_prefix, event_start_time, event_end_time, bundle_cycles",
    [
        (_UNCACHED_BUNDLE_DIR_PREFIX, 10.0, 11.0, _UNCACHED_BUNDLE_CYCLES),
        (_CACHED_BUNDLE_DIR_PREFIX, 13.0, 15.0, _CACHED_BUNDLE_CYCLES),
    ],
)
def test_compute_utilization_sets_pt_active_for_matched_kernel(
    multircu_dir,
    sdsc_ctx,
    event_bundle_dir_prefix,
    event_start_time,
    event_end_time,
    bundle_cycles,
):
    result = _run_utilization(
        multircu_dir,
        sdsc_ctx,
        _event(
            "evt",
            ts=event_start_time,
            dur=(event_end_time - event_start_time),
            sdsc_bundle_dir_prefix=event_bundle_dir_prefix,
        ),
    )
    kernel = result[0]
    assert kernel["args"]["pt_active"] == pytest.approx(
        bundle_cycles / _FREQ / (event_end_time - event_start_time)
    )
    assert kernel["args"]["core used"] is True
    # Events already carry a 'cat', so the detected category goes to user_cat
    assert kernel["cat"] == "kernel"
    assert kernel["args"]["user_cat"] == "ALL"


@pytest.mark.parametrize(
    "event_bundle_dir_prefix, event_start_time, event_end_time, bundle_cycles",
    [
        (_UNCACHED_BUNDLE_DIR_PREFIX, 10.0, 11.0, _UNCACHED_BUNDLE_CYCLES),
        (_CACHED_BUNDLE_DIR_PREFIX, 13.0, 15.0, _CACHED_BUNDLE_CYCLES),
    ],
)
def test_compute_utilization_creates_counter_events(
    multircu_dir,
    sdsc_ctx,
    event_bundle_dir_prefix,
    event_start_time,
    event_end_time,
    bundle_cycles,
):
    expected_pt_util = (
        bundle_cycles / _FREQ / (event_end_time - event_start_time) * 100.0
    )
    result = _run_utilization(
        multircu_dir,
        sdsc_ctx,
        _event(
            "evt",
            ts=event_start_time,
            dur=(event_end_time - event_start_time),
            sdsc_bundle_dir_prefix=event_bundle_dir_prefix,
        ),
    )
    counters = result[1:]
    assert len(counters) == 2
    assert all(
        c["ph"] == "C" and c["name"] == RCU_pt_util_counter_name for c in counters
    )
    assert counters[0]["ts"] == event_start_time
    assert counters[0]["args"][RCU_pt_util_counter_unit] == pytest.approx(
        expected_pt_util
    )
    assert counters[1]["ts"] == event_end_time
    assert counters[1]["args"][RCU_pt_util_counter_unit] == 0.0


@pytest.mark.parametrize(
    "base_dir_name, bundle_dir, event_start_time, event_end_time, bundle_cycles, event_debug_handle",
    [
        (
            "inductor-spyre",
            _UNCACHED_BUNDLE_DIR,
            10.0,
            11.0,
            _UNCACHED_BUNDLE_CYCLES,
            42,
        ),
        (
            "inductor-spyre-cache",
            _CACHED_BUNDLE_DIR,
            13.0,
            15.0,
            _CACHED_BUNDLE_CYCLES,
            44,
        ),
    ],
)
def test_compute_utilization_uses_debug_handle_match(
    multircu_dir,
    sdsc_ctx,
    compiler_dir,
    base_dir_name,
    bundle_dir,
    event_start_time,
    event_end_time,
    bundle_cycles,
    event_debug_handle,
):
    handle_file = compiler_dir / base_dir_name / bundle_dir / "sdsc_0.json"
    handle_file.write_text(
        json.dumps({"op": {"debug_handle_": {"id": event_debug_handle}}})
    )
    SDSCBundleMatchContext(
        compiler_info=str(compiler_dir)
    )  # Re-scan to pick up the handles
    result = _run_utilization(
        multircu_dir,
        sdsc_ctx,
        _event(
            "evt",
            ts=event_start_time,
            dur=(event_end_time - event_start_time),
            debug_handles=[event_debug_handle],
        ),
    )
    assert result[0]["args"]["pt_active"] == pytest.approx(
        bundle_cycles / _FREQ / (event_end_time - event_start_time)
    )


def test_compute_utilization_unmatched_kernel_has_no_pt_active(multircu_dir, sdsc_ctx):
    result = _run_utilization(multircu_dir, sdsc_ctx, _event("plain_kernel", dur=1.0))
    assert "pt_active" not in result[0]["args"]
    assert "kernel_nomatch" in multircu_dir.warnings


def test_compute_utilization_ignores_non_kernel_events(multircu_dir):
    event = _event("evt")
    event["cat"] = "cpu_op"
    assert compute_utilization(event, multircu_dir) == [event]
    assert "pt_active" not in event["args"]


# ----------------------------------------------------------------
# Uncertain table match warning
# ----------------------------------------------------------------


def _single_short_job(ctx):
    # Event time (0.1) is below the ideal time of the table covering all bundles -> similarity of 0.0
    event = _event("evt", dur=0.1)
    compute_utilization_fingerprints(event, ctx)
    ctx.update_fprint_matches()


def test_torch_spyre_stack_has_no_uncertain_match_warning(multircu_dir):
    _single_short_job(multircu_dir)
    assert not multircu_dir.warnings["uncertain_match"].has_warning()
    # The job is still mapped to the one and only table.
    assert (
        list(multircu_dir.fingerprints.values())[0].get()
        in multircu_dir.rcuctx[0].kernel_cycles
    )


def test_other_stack_keeps_uncertain_match_warning(multircu_dir):
    multircu_dir.stack = "sendnn"
    _single_short_job(multircu_dir)
    assert multircu_dir.warnings["uncertain_match"].has_warning()
