# Copyright 2024-2026 IBM Corporation

import pytest
from sys import float_info

from aiu_trace_analyzer.pipeline.normalize import (
    _attr_to_args,
    EventLimiter,
    NormalizationContext,
    RoundtripMergeContext,
    merge_roundtrip_events,
    normalize_phase2
)
from aiu_trace_analyzer.pipeline.timesync import (
    cycle_count_to_wallclock,
    cycle_count_conversion_cleanup,
)
from aiu_trace_analyzer.dialect import InputDialectTORCH
from aiu_trace_analyzer.types import GlobalIngestData


@pytest.mark.parametrize("event,result",
                         [
                             ({'ph': 'X', 'args': {'a': 1, 'b': '2'}}, {'ph': 'X', 'args': {'a': 1, 'b': '2'}}),
                             ({'ph': 'X', 'attr': {'a': 1, 'b': '2'}}, {'ph': 'X', 'args': {'a': 1, 'b': '2'}}),
                         ])
def test__attr_to_args(event, result):
    assert _attr_to_args(event) == result


@pytest.fixture
def normalization_ctx():
    return NormalizationContext(soc_frequency=1000.0,
                                ignore_crit=False)


ts_seq_test_events = [
    ({'name': 'testevent', 'ph': 'X', 'ts': 3.141,
      'args': {'TS1': '1', 'TS2': '2', 'TS3': '2', 'TS4': '3', 'TS5': '5', 'jobhash': 0}},
     {'TS1': '1', 'TS2': '2', 'TS3': '2', 'TS4': '3', 'TS5': '5', 'jobhash': 0, 'OVC': 0}),
    ({'name': 'testevent', 'ph': 'X', 'ts': 3.141,
      'args': {'TS1': '1', 'TS2': '2', 'TS3': '1', 'TS4': '3', 'TS5': '5', 'jobhash': 0}},
     None),
]


@pytest.mark.parametrize("event,result", ts_seq_test_events)
def test_tsx_32bit_global_correction(event, result, normalization_ctx):
    if result is None:
        with pytest.raises(AssertionError) as exit_info:
            normalization_ctx.tsx_32bit_global_correction(0, event)
        assert exit_info.value.args == ('local_correction of TS-sequence incomplete.',)
    else:
        assert normalization_ctx.tsx_32bit_global_correction(0, event) == result


ts_seq_ign_err_test_events = [
    ({'name': 'testevent', 'ph': 'X', 'ts': 3.141,
      'args': {'TS1': '1', 'TS2': '2', 'TS3': '2', 'TS4': '3', 'TS5': '5', 'jobhash': 0}},
     {'TS1': '1', 'TS2': '2', 'TS3': '2', 'TS4': '3', 'TS5': '5', 'jobhash': 0, 'OVC': 0},
     False),
    ({'name': 'testevent', 'ph': 'X', 'ts': 3.141,
      'args': {'TS1': '1', 'TS2': '2', 'TS3': '1', 'TS4': '3', 'TS5': '5', 'jobhash': 0}},
     {'TS1': '1', 'TS2': '2', 'TS3': '1', 'TS4': '3', 'TS5': '5', 'jobhash': 0, 'OVC': 0},
     True),
]


@pytest.mark.parametrize("event,result,expect_warning", ts_seq_ign_err_test_events)
def test_tsx_32bit_global_correction_ign(event, result, expect_warning, capsys):
    normalization_ctx_ign_crit = NormalizationContext(
        soc_frequency=1000.0,
        ignore_crit=True)
    assert normalization_ctx_ign_crit.tsx_32bit_global_correction(0, event) == result

    # check whether an error is being issued when detecting out-of-sequence TS
    if expect_warning:
        assert normalization_ctx_ign_crit.warnings["ts_seq_err"].has_warning() is True
        del normalization_ctx_ign_crit
        output = capsys.readouterr()
        assert "ERROR" in output.out
        assert "OVC: local_correction fix has missed" in output.out


# ============================================================================
# EventLimiter Tests
# ============================================================================

class TestEventLimiter:
    """Test suite for EventLimiter class"""

    @pytest.mark.parametrize("config,expected", [
        # Default config
        (
            {},
            {"event_skip": 0, "event_limit": 1 << 60, "event_earliest": 0.0,
             "event_latest": float_info.max, "no_count_types": "M", "event_count": 0}
        ),
        # Skip only
        (
            {"skip": 10},
            {"event_skip": 10, "event_limit": (1 << 60) + 10, "event_earliest": 0.0,
             "event_latest": float_info.max, "no_count_types": "M", "event_count": 0}
        ),
        # Count only
        (
            {"count": 100},
            {"event_skip": 0, "event_limit": 100, "event_earliest": 0.0,
             "event_latest": float_info.max, "no_count_types": "M", "event_count": 0}
        ),
        # Skip and count
        (
            {"skip": 10, "count": 100},
            {"event_skip": 10, "event_limit": 110, "event_earliest": 0.0,
             "event_latest": float_info.max, "no_count_types": "M", "event_count": 0}
        ),
        # ts_start only
        (
            {"ts_start": 1000.0},
            {"event_skip": 0, "event_limit": 1 << 60, "event_earliest": 1000.0,
             "event_latest": float_info.max, "no_count_types": "M", "event_count": 0}
        ),
        # ts_end only
        (
            {"ts_end": 5000.0},
            {"event_skip": 0, "event_limit": 1 << 60, "event_earliest": 0.0,
             "event_latest": 5000.0, "no_count_types": "M", "event_count": 0}
        ),
        # no_count_types only
        (
            {"no_count_types": "MXI"},
            {"event_skip": 0, "event_limit": 1 << 60, "event_earliest": 0.0,
             "event_latest": float_info.max, "no_count_types": "MXI", "event_count": 0}
        ),
        # All parameters
        (
            {"skip": 5, "count": 50, "ts_start": 100.0,
             "ts_end": 1000.0, "no_count_types": "MX"},
            {"event_skip": 5, "event_limit": 55, "event_earliest": 100.0,
             "event_latest": 1000.0, "no_count_types": "MX", "event_count": 0}
        ),
    ])
    def test_init_configurations(self, config, expected):
        """Test EventLimiter initialization with various configurations"""
        limiter = EventLimiter(config)
        assert limiter.event_skip == expected["event_skip"]
        assert limiter.event_limit == expected["event_limit"]
        assert limiter.event_earliest == expected["event_earliest"]
        assert limiter.event_latest == expected["event_latest"]
        assert limiter.no_count_types == expected["no_count_types"]
        assert limiter.event_count == expected["event_count"]

    def test_is_ignored_type_single_char(self):
        """Test is_ignored_type with single character type"""
        limiter = EventLimiter({"no_count_types": "M"})
        assert limiter.is_ignored_type("M") is True
        assert limiter.is_ignored_type("X") is False

    def test_is_ignored_type_multiple_chars(self):
        """Test is_ignored_type with multiple character types"""
        limiter = EventLimiter({"no_count_types": "MXI"})
        assert limiter.is_ignored_type("M") is True
        assert limiter.is_ignored_type("X") is True
        assert limiter.is_ignored_type("I") is True
        assert limiter.is_ignored_type("B") is False

    def test_is_within_limits_basic_event(self):
        """Test is_within_limits with a basic event"""
        limiter = EventLimiter({})
        event = {"ts": 100.0, "dur": 10.0, "ph": "X"}
        assert limiter.is_within_limits(event) is True

    def test_is_within_limits_with_skip(self):
        """Test is_within_limits respects skip parameter"""
        limiter = EventLimiter({"skip": 2})
        event = {"ts": 100.0, "dur": 10.0, "ph": "X"}

        # Need to increment counter past skip threshold
        # First call: count=0, not > skip(2), fails, no increment
        assert limiter.is_within_limits(event, count_this_call=False) is False

        # Manually increment to simulate skipped events
        limiter.event_count = 3  # Now count > skip

        # Now event should pass
        assert limiter.is_within_limits(event) is True
        assert limiter.event_count == 4

    def test_is_within_limits_with_count_limit(self):
        """Test is_within_limits respects count limit"""
        limiter = EventLimiter({"count": 3})
        event = {"ts": 100.0, "dur": 10.0, "ph": "X"}

        # First three events should pass
        assert limiter.is_within_limits(event) is True
        assert limiter.is_within_limits(event) is True
        assert limiter.is_within_limits(event) is True

        # Fourth event should fail (reached limit)
        assert limiter.is_within_limits(event) is False

    def test_is_within_limits_with_ts_start(self):
        """Test is_within_limits respects ts_start boundary"""
        limiter = EventLimiter({"ts_start": 100.0})

        # Event ending before ts_start should fail
        event_before = {"ts": 50.0, "dur": 40.0, "ph": "X"}  # ends at 90.0
        assert limiter.is_within_limits(event_before, count_this_call=False) is False

        # Event intersecting with ts_start increments counter, then passes (count=1 > skip=0)
        event_intersect = {"ts": 50.0, "dur": 60.0, "ph": "X"}  # ends at 110.0
        assert limiter.is_within_limits(event_intersect) is True
        assert limiter.event_count == 1

        # Event starting after ts_start should pass
        event_after = {"ts": 150.0, "dur": 10.0, "ph": "X"}
        assert limiter.is_within_limits(event_after) is True
        assert limiter.event_count == 2

    def test_is_within_limits_with_ts_end(self):
        """Test is_within_limits respects ts_end boundary"""
        limiter = EventLimiter({"ts_end": 1000.0})

        # Event starting after ts_end should fail
        event_after = {"ts": 1100.0, "dur": 10.0, "ph": "X"}
        assert limiter.is_within_limits(event_after, count_this_call=False) is False

        # Event intersecting with ts_end increments counter, then passes
        event_intersect = {"ts": 990.0, "dur": 20.0, "ph": "X"}  # ends at 1010.0
        assert limiter.is_within_limits(event_intersect) is True
        assert limiter.event_count == 1

        # Event ending before ts_end should pass
        event_before = {"ts": 900.0, "dur": 50.0, "ph": "X"}  # ends at 950.0
        assert limiter.is_within_limits(event_before) is True
        assert limiter.event_count == 2

    def test_is_within_limits_with_time_window(self):
        """Test is_within_limits with both ts_start and ts_end"""
        limiter = EventLimiter({"ts_start": 100.0, "ts_end": 1000.0})

        # Event completely before window
        event_before = {"ts": 50.0, "dur": 40.0, "ph": "X"}
        assert limiter.is_within_limits(event_before, count_this_call=False) is False

        # Event completely after window
        event_after = {"ts": 1100.0, "dur": 10.0, "ph": "X"}
        assert limiter.is_within_limits(event_after, count_this_call=False) is False

        # Event within window increments counter, then passes
        event_within = {"ts": 500.0, "dur": 100.0, "ph": "X"}
        assert limiter.is_within_limits(event_within) is True
        assert limiter.event_count == 1

    def test_is_within_limits_count_this_call_false(self):
        """Test is_within_limits with count_this_call=False"""
        limiter = EventLimiter({"count": 2})
        event = {"ts": 100.0, "dur": 10.0, "ph": "X"}

        # First call with counting to get past skip=0
        assert limiter.is_within_limits(event, count_this_call=True) is True
        assert limiter.event_count == 1

        # Check without counting - should still pass
        assert limiter.is_within_limits(event, count_this_call=False) is True
        assert limiter.event_count == 1  # Should not increment

    def test_is_within_limits_event_without_dur(self):
        """Test is_within_limits with event missing dur field"""
        limiter = EventLimiter({"ts_end": 1000.0})
        event = {"ts": 500.0, "ph": "X"}  # No dur field

        # Should use default dur=0.0, increments counter, then passes
        assert limiter.is_within_limits(event) is True
        assert limiter.event_count == 1

    def test_is_within_limits_complex_scenario(self):
        """Test is_within_limits with skip, count, and time window"""
        limiter = EventLimiter({
            "skip": 2,
            "count": 3,
            "ts_start": 100.0,
            "ts_end": 1000.0
        })

        # Event 1: within time window, increments to 1, but 1 not > skip=2
        event1 = {"ts": 200.0, "dur": 10.0, "ph": "X"}
        assert limiter.is_within_limits(event1) is False
        assert limiter.event_count == 1

        # Event 2: within time window, increments to 2, but 2 not > skip=2
        event2 = {"ts": 300.0, "dur": 10.0, "ph": "X"}
        assert limiter.is_within_limits(event2) is False
        assert limiter.event_count == 2

        # Event 3: within time window, increments to 3, and 3 > skip=2, passes
        event3 = {"ts": 400.0, "dur": 10.0, "ph": "X"}
        assert limiter.is_within_limits(event3) is True
        assert limiter.event_count == 3

        # Event 4: within time window, increments to 4, and 4 > skip=2, passes
        event4 = {"ts": 500.0, "dur": 10.0, "ph": "X"}
        assert limiter.is_within_limits(event4) is True
        assert limiter.event_count == 4

        # Event 5: within time window, increments to 5, and 5 <= limit=5, passes
        event5 = {"ts": 600.0, "dur": 10.0, "ph": "X"}
        assert limiter.is_within_limits(event5) is True
        assert limiter.event_count == 5

        # Event 6: within time window, increments to 6, but 6 not <= limit=5, fails
        event6 = {"ts": 700.0, "dur": 10.0, "ph": "X"}
        assert limiter.is_within_limits(event6) is False
        assert limiter.event_count == 6

    def test_is_within_limits_outside_time_window_before_skip(self):
        """Test that events outside time window don't count"""
        limiter = EventLimiter({
            "skip": 2,
            "ts_start": 100.0,
            "ts_end": 1000.0
        })

        # Event outside time window doesn't increment counter
        event_outside = {"ts": 50.0, "dur": 10.0, "ph": "X"}
        assert limiter.is_within_limits(event_outside) is False
        assert limiter.event_count == 0  # Should not increment

        # Another event outside time window
        assert limiter.is_within_limits(event_outside) is False
        assert limiter.event_count == 0  # Should not increment

        # First event inside time window increments to 1, but 1 not > skip=2
        event_inside = {"ts": 500.0, "dur": 10.0, "ph": "X"}
        assert limiter.is_within_limits(event_inside) is False
        assert limiter.event_count == 1

        # Second event inside increments to 2, but 2 not > skip=2
        assert limiter.is_within_limits(event_inside) is False
        assert limiter.event_count == 2

        # Third event inside increments to 3, and 3 > skip=2, passes
        assert limiter.is_within_limits(event_inside) is True
        assert limiter.event_count == 3


@pytest.mark.parametrize("name, ts_in, ts_out, tsxof, ref_cycle", [
    # no intra-event overflow
    ("op DmaI", ["1", "2", "2", "3", "5"], ["1", "2", "2", "3", "5"], None, 1),
    # TS3 wrapped around: TS3..TS5 get one epoch added, reference for Cmpt Prep is TS2
    ("op Cmpt Prep", ["4294967290", "4294967295", "0x3", "4", "0x6"],
     ["4294967290", "4294967295", str(3 + (1 << 32)), str(4 + (1 << 32)), str(6 + (1 << 32))], "TS3", 4294967295),
    # hex input without overflow is written back as decimal str; reference for DmaO is TS4
    ("op DmaO", ["0x10", "0x11", "0x12", "0x13", "0x14"], ["16", "17", "18", "19", "20"], None, 19),
])
def test_tsx_32bit_local_correction(name, ts_in, ts_out, tsxof, ref_cycle, normalization_ctx, monkeypatch):
    refs = []
    monkeypatch.setattr(normalization_ctx, "update_reference_overflow", lambda qid, job, ts, cycle: refs.append(cycle))
    keys = ["TS1", "TS2", "TS3", "TS4", "TS5"]
    event = {"name": name, "ph": "X", "ts": 3.141, "dur": 1.0, "pid": 0, "tid": 0,
             "args": {**dict(zip(keys, ts_in)), "jobhash": 0}}
    args = normalization_ctx.tsx_32bit_local_correction(event)
    assert [args[k] for k in keys] == ts_out
    assert args.get("TSxOF") == tsxof
    assert refs == [ref_cycle]


def test_frequency_stats_zero_duration(normalization_ctx):
    # TORCH-style kernel event: zero duration and zero-cycle CMPT_EXEC span (TS3..TS4)
    event = {"name": "null_op", "cat": "kernel", "ph": "X", "ts": 3.141, "dur": 0.0, "pid": 0, "tid": 0,
             "args": {"cycles_ts": [3700450849, 3700450849, 3700450855, 3700450855, 3700450861], "jobhash": 0}}
    normalization_ctx.tsx_32bit_local_correction(event)
    normalization_ctx.tsx_32bit_local_correction(event)
    assert normalization_ctx.warnings["zero_dur_freq"].args_list["count"] == 2
    for stats in normalization_ctx.prev_event_data.values():
        assert all(s.count == 0 for s in stats.values())


###########################################################
# roundtrip merging

@pytest.fixture
def torch_jobhash():
    return GlobalIngestData.add_job_info(source_uri="test_frame_torch.json", data_dialect=InputDialectTORCH())


def _ev(name, ts, dur, jobhash, pid=1, tid=1, ph="X"):
    return {"ph": ph, "name": name, "pid": pid, "tid": tid, "ts": ts, "dur": dur,
            "args": {"jobhash": jobhash}}


def _run(events, ctx=None):
    ctx = ctx or RoundtripMergeContext()
    out = []
    for e in events:
        out += merge_roundtrip_events(e, ctx)
    return out + ctx.drain()


def test_roundtrip_merge_overlap_chain(torch_jobhash):
    rt = "aiuRoundtrip"
    events = [
        _ev(rt, 0.0, 10.0, torch_jobhash),
        _ev("other", 2.0, 1.0, torch_jobhash),
        _ev(rt, 5.0, 10.0, torch_jobhash),      # extends span to 15
        _ev("other2", 14.0, 0.5, torch_jobhash),
        _ev(rt, 20.0, 2.0, torch_jobhash),      # gap -> new span
    ]
    out = _run(events)
    assert [(e["name"], e["ts"]) for e in out] == [
        (rt, 0.0), ("other", 2.0), ("other2", 14.0), (rt, 20.0)]
    assert out[0]["dur"] == 15.0
    assert out[0]["args"]["merged_events"] == 2
    assert "merged_events" not in out[3]["args"]


def test_roundtrip_merge_ordering_preserved(torch_jobhash):
    events = [
        _ev("aiuRoundtrip", 0.0, 4.0, torch_jobhash),
        _ev("a", 1.0, 1.0, torch_jobhash),
        _ev("aiuRoundtrip", 3.0, 4.0, torch_jobhash),
        _ev("b", 8.0, 1.0, torch_jobhash),
    ]
    ts = [e["ts"] for e in _run(events)]
    assert ts == sorted(ts)


def test_roundtrip_merge_touching_events_not_merged(torch_jobhash):
    events = [_ev("aiuRoundtrip", 0.0, 5.0, torch_jobhash), _ev("aiuRoundtrip", 5.0, 5.0, torch_jobhash)]
    out = _run(events)
    assert [(e["ts"], e["dur"]) for e in out] == [(0.0, 5.0), (5.0, 5.0)]


def test_roundtrip_merge_separate_streams(torch_jobhash):
    events = [
        _ev("aiuRoundtrip", 0.0, 10.0, torch_jobhash, pid=1),
        _ev("aiuRoundtrip", 1.0, 10.0, torch_jobhash, pid=2),
    ]
    out = _run(events)
    assert len(out) == 2
    assert all("merged_events" not in e["args"] for e in out)


def test_roundtrip_merge_passes_other_events(torch_jobhash):
    meta = {"ph": "M", "name": "process_name", "pid": 1, "args": {"name": "x"}}
    out = _run([meta, _ev("other", 1.0, 1.0, torch_jobhash), _ev("aiuRoundtrip", 3.0, 1.0, torch_jobhash, ph="b")])
    assert len(out) == 3


def test_roundtrip_merge_names_stay_separate(torch_jobhash):
    events = [
        _ev("aiuRoundtrip", 0.0, 10.0, torch_jobhash),
        _ev("flexRoundTrip", 2.0, 4.0, torch_jobhash),
        _ev("aiuRoundtrip", 5.0, 10.0, torch_jobhash),
        _ev("flexRoundTrip", 7.0, 4.0, torch_jobhash),   # beyond first flex span, but state still open
        _ev("other", 8.0, 1.0, torch_jobhash),
        _ev("aiuRoundtrip", 30.0, 1.0, torch_jobhash),
    ]
    out = _run(events)
    assert [(e["name"], e["ts"]) for e in out] == [
        ("aiuRoundtrip", 0.0), ("flexRoundTrip", 2.0), ("flexRoundTrip", 7.0), ("other", 8.0),
        ("aiuRoundtrip", 30.0)]
    assert out[0]["dur"] == 15.0
    assert out[1]["dur"] == 4.0 and "merged_events" not in out[1]["args"]
    assert out[2]["dur"] == 4.0


def test_normalize_phase2_checks_hw_timestamp_sequence_after_global_correction(
        normalization_ctx, monkeypatch):
    event = {
        "name": "testevent",
        "ph": "X",
        "ts": 3.141,
        "pid": 0,
        "tid": 0,
        "args": {
            "TS1": 1,
            "TS2": 2,
            "TS3": 3,
            "TS4": 4,
            "TS5": 5,
            "jobhash": 0,
        },
    }

    monkeypatch.setattr(normalization_ctx, "queue_hash", lambda _: 0)

    def make_sequence_invalid(_, event):
        event["args"]["TS3"] = 1
        return event["args"]

    monkeypatch.setattr(
        normalization_ctx,
        "tsx_32bit_global_correction",
        make_sequence_invalid,
    )

    with pytest.raises(AssertionError):
        normalize_phase2(event, normalization_ctx)


def test_normalize_phase2_accepts_ordered_hw_timestamps_after_global_correction(
        normalization_ctx, monkeypatch):
    event = {
        "name": "testevent",
        "ph": "X",
        "ts": 3.141,
        "pid": 0,
        "tid": 0,
        "args": {
            "TS1": 1,
            "TS2": 2,
            "TS3": 3,
            "TS4": 4,
            "TS5": 5,
            "jobhash": 0,
        },
    }

    monkeypatch.setattr(normalization_ctx, "queue_hash", lambda _: 0)
    monkeypatch.setattr(
        normalization_ctx,
        "tsx_32bit_global_correction",
        lambda _, event: event["args"],
    )

    assert normalize_phase2(event, normalization_ctx) == [event]


@pytest.mark.parametrize("name, ts_in, ts_out, filled", [
    ("Memcpy (DtoH)", [0, 0, 300, 400, 500],
     [0, 0, 300, 400, 500], []),
    ("Memcpy (DtoH)", [0, 1, 2, 3, 4],
     [0, 1, 2, 3, 4], []),
    ("Memcpy (HtoD)", [100, 200, 300, 400, 500],
     [100, 200, 300, 400, 500], []),
    ("Memcpy (DtoH)", [0, 0, 0, 0, 0],
     [0, 0, 0, 0, 0], []),
])
def test_normalize_partial_torch_hw_timestamps(
        name, ts_in, ts_out, filled, normalization_ctx,
        torch_jobhash, monkeypatch):
    monkeypatch.setattr(
        normalization_ctx, "update_reference_overflow",
        lambda *args: None,
    )
    event = {
        "name": name,
        "cat": "gpu_memcpy",
        "ph": "X",
        "ts": 100.0,
        "dur": 1.0,
        "pid": 0,
        "tid": 0,
        "args": {
            "cycles_ts": ts_in.copy(),
            "jobhash": torch_jobhash,
        },
    }

    args = normalization_ctx.tsx_32bit_local_correction(event)

    assert args["cycles_ts"] == ts_out
    assert args.get("filled_hw_ts", []) == filled
    assert "TSxOF" not in args


@pytest.mark.parametrize("name, category, ts_in, ts_out, overflow", [
    ("Memcpy (HtoD)", "gpu_memcpy",
     [4294967295, 0, 1, 2, 3],
     [4294967295, 4294967296, 4294967297,
      4294967298, 4294967299], "TS2"),
    ("Memcpy (DtoH)", "gpu_memcpy",
     [4294967292, 4294967293, 4294967294, 4294967295, 0],
     [4294967292, 4294967293, 4294967294, 4294967295,
      4294967296], "TS5"),
    ("Memcpy (HtoD)", "gpu_memcpy",
     [4294967292, 4294967293, 4294967294, 4294967295, 0],
     [4294967292, 4294967293, 4294967294, 4294967295,
      4294967296], "TS5"),
    ("test_kernel", "kernel",
     [0, 100, 200, 300, 400],
     [0, 100, 200, 300, 400], None),
])
def test_normalize_preserves_valid_torch_timestamps(
        name, category, ts_in, ts_out, overflow,
        normalization_ctx, torch_jobhash, monkeypatch):
    monkeypatch.setattr(
        normalization_ctx, "update_reference_overflow",
        lambda *args: None,
    )
    event = {
        "name": name,
        "cat": category,
        "ph": "X",
        "ts": 100.0,
        "dur": 1.0,
        "pid": 0,
        "tid": 0,
        "args": {
            "cycles_ts": ts_in.copy(),
            "jobhash": torch_jobhash,
        },
    }

    args = normalization_ctx.tsx_32bit_local_correction(event)

    assert args["cycles_ts"] == ts_out
    assert "filled_hw_ts" not in args
    assert args.get("TSxOF") == overflow


def test_normalize_preserves_flex_zero_timestamps(
        normalization_ctx, monkeypatch):
    monkeypatch.setattr(
        normalization_ctx, "update_reference_overflow",
        lambda *args: None,
    )
    event = {
        "name": "op DmaO",
        "ph": "X",
        "ts": 100.0,
        "dur": 1.0,
        "pid": 0,
        "tid": 0,
        "args": {
            "TS1": "0",
            "TS2": "0",
            "TS3": "0",
            "TS4": "400",
            "TS5": "500",
            "jobhash": 0,
        },
    }

    args = normalization_ctx.tsx_32bit_local_correction(event)

    assert [args[f"TS{i}"] for i in range(1, 6)] == [
        "0", "0", "0", "400", "500"
    ]
    assert args["hw_pipeline"] == "CMPT"
    assert "filled_hw_ts" not in args


@pytest.mark.parametrize("name, category, ts_in, ts_out, pipeline, filled, ts0", [
    ("Memcpy (HtoD)", "gpu_memcpy",
     [100, 300, 118, 0, 0],
     [118, 300, 300, 300, 300], "DMAI", [3, 4, 5], 100),
    ("Memcpy (HtoD)", "gpu_memcpy",
     [1681106000, 1681108072, 1681106018, 0, 0],
     [1681106018, 1681108072, 1681108072, 1681108072, 1681108072],
     "DMAI", [3, 4, 5], 1681106000),
    ("Memcpy (HtoD)", "gpu_memcpy",
     [100, 200, 200, 0, 0],
     [200, 200, 200, 200, 200], "DMAI", [3, 4, 5], 100),
    ("Memcpy (HtoD)", "gpu_memcpy",
     [100, 100, 100, 0, 0],
     [100, 100, 100, 100, 100], "DMAI", [3, 4, 5], 100),
    ("Memcpy (DtoH)", "gpu_memcpy",
     [0, 0, 0, 400, 500],
     [400, 400, 400, 400, 500], "DMAO", [1, 2, 3], None),
    ("test_kernel", "kernel",
     [100, 200, 300, 400, 500],
     [100, 200, 300, 400, 500], "CMPT", [], None),
])
def test_normalize_torch_hw_pipeline(
        name, category, ts_in, ts_out, pipeline, filled, ts0,
        normalization_ctx, torch_jobhash, monkeypatch):
    monkeypatch.setattr(
        normalization_ctx, "update_reference_overflow",
        lambda *args: None,
    )
    event = {
        "name": name,
        "cat": category,
        "ph": "X",
        "ts": 100.0,
        "dur": 1.0,
        "pid": 0,
        "tid": 0,
        "args": {
            "cycles_ts": ts_in.copy(),
            "jobhash": torch_jobhash,
        },
    }

    args = normalization_ctx.tsx_32bit_local_correction(event)

    assert args["cycles_ts"] == ts_out
    assert args["hw_pipeline"] == pipeline
    assert args.get("filled_hw_ts", []) == filled
    assert args.get("TS0") == ts0
    assert "TSxOF" not in args


@pytest.mark.parametrize("ts_in, ts_out, overflow", [
    ([4294967270, 100, 4294967288, 0, 0],
     [4294967288, 4294967396, 4294967396,
      4294967396, 4294967396], "TS2"),
    ([4294967280, 100, 2, 0, 0],
     [2, 100, 100, 100, 100], None),
    ([4294967280, 100, 0, 0, 0],
     [0, 100, 100, 100, 100], None),
    ([4294967260, 0, 4294967278, 0, 0],
     [4294967278, 4294967296, 4294967296,
      4294967296, 4294967296], "TS2"),
])
def test_normalize_async_dmai_rollover(
        ts_in, ts_out, overflow,
        normalization_ctx, torch_jobhash):
    event = {
        "name": "Memcpy (HtoD)",
        "cat": "gpu_memcpy",
        "ph": "X",
        "ts": 5000000.0,
        "dur": ((ts_in[1] - ts_in[0]) % (1 << 32)) / 1000,
        "pid": 0,
        "tid": 0,
        "args": {
            "cycles_ts": ts_in.copy(),
            "jobhash": torch_jobhash,
        },
    }

    args = normalization_ctx.tsx_32bit_local_correction(event)

    assert args["cycles_ts"] == ts_out
    assert args["hw_pipeline"] == "DMAI"
    assert args["TS0"] == ts_in[0]
    assert args["filled_hw_ts"] == [3, 4, 5]
    assert args.get("TSxOF") == overflow
    assert not normalization_ctx.warnings["ts_seq_err"].has_warning()

    normalization_ctx.tsx_32bit_global_correction(0, event)
    cycle_count_to_wallclock(
        event, normalization_ctx, {"soc_frequency": 1000.0})

    expected_duration = ((ts_in[1] - ts_in[2]) % (1 << 32)) / 1000
    assert event["dur"] == pytest.approx(expected_duration)
    assert args["TS0"] == ts_in[0]
    assert args["cycles_ts"] == sorted(args["cycles_ts"])


def test_normalize_async_dmai_shared_epoch(
        normalization_ctx, torch_jobhash):
    wrap = 1 << 32
    events = []

    for queued in (wrap - 1000, wrap - 100, wrap - 18, wrap - 16, wrap + 200):
        start = queued + 18
        end = queued + 200
        event = {
            "name": "Memcpy (HtoD)",
            "cat": "gpu_memcpy",
            "ph": "X",
            "ts": 1000000.0 + queued / 1000,
            "dur": 0.2,
            "pid": 0,
            "tid": 0,
            "args": {
                "cycles_ts": [
                    queued % wrap, end % wrap, start % wrap, 0, 0
                ],
                "jobhash": torch_jobhash,
            },
        }

        normalization_ctx.tsx_32bit_local_correction(event)
        events.append((event, start, end))

    for event, start, end in events:
        normalization_ctx.tsx_32bit_global_correction(0, event)
        cycle_count_to_wallclock(
            event, normalization_ctx, {"soc_frequency": 1000.0})

        assert event["args"]["cycles_ts"] == [
            start, end, end, end, end
        ]
        assert event["dur"] == pytest.approx(0.182)


@pytest.mark.parametrize("ts_in", [
    [100, 200, 300, 0, 0],
    [100, 200, 0, 0, 0],
])
def test_normalize_dmai_invalid_order(
        ts_in, normalization_ctx, torch_jobhash):
    event = {
        "name": "Memcpy (HtoD)",
        "cat": "gpu_memcpy",
        "ph": "X",
        "ts": 100.0,
        "dur": 1.0,
        "pid": 0,
        "tid": 0,
        "args": {
            "cycles_ts": ts_in.copy(),
            "jobhash": torch_jobhash,
        },
    }

    args = normalization_ctx.tsx_32bit_local_correction(event)

    assert args["hw_pipeline"] == "DMAI"
    assert args["TS0"] == 100
    assert args["cycles_ts"][0] == ts_in[2]
    assert args["filled_hw_ts"] == [3, 4, 5]
    assert normalization_ctx.warnings["ts_seq_err"].has_warning()


@pytest.mark.parametrize("epochs, expected_warning", [
    (0.5, False),
    (1.0, True),
    (2.0, True),
])
def test_normalize_dmai_long_duration(
        epochs, expected_warning, normalization_ctx, torch_jobhash):
    event = {
        "name": "Memcpy (HtoD)",
        "cat": "gpu_memcpy",
        "ph": "X",
        "ts": 5000000.0,
        "dur": epochs * normalization_ctx.OVERFLOW_TIME_SPAN_US,
        "pid": 0,
        "tid": 0,
        "args": {
            "cycles_ts": [100, 300, 118, 0, 0],
            "jobhash": torch_jobhash,
        },
    }

    args = normalization_ctx.tsx_32bit_local_correction(event)

    assert args["hw_pipeline"] == "DMAI"
    assert args["TS0"] == 100
    assert normalization_ctx.warnings["long_dur"].has_warning() == expected_warning


@pytest.mark.parametrize("wrap_index", [1, 2, 3, 4])
def test_normalize_compute_pipeline_rollover(
        wrap_index, normalization_ctx, torch_jobhash):
    wrap = 1 << 32
    expected = [wrap + (i - wrap_index) * 10 + 5 for i in range(5)]

    event = {
        "name": "test_kernel",
        "cat": "kernel",
        "ph": "X",
        "ts": 5000000.0,
        "dur": 0.01,
        "pid": 0,
        "tid": 0,
        "args": {
            "cycles_ts": [value % wrap for value in expected],
            "jobhash": torch_jobhash,
        },
    }

    args = normalization_ctx.tsx_32bit_local_correction(event)

    assert args["hw_pipeline"] == "CMPT"
    assert args["cycles_ts"] == expected
    assert args["TSxOF"] == f"TS{wrap_index + 1}"
    assert "TS0" not in args
    assert "filled_hw_ts" not in args


def test_normalization_metadata_cleanup():
    event = {
        "args": {
            "ts_all": [1, 2, 2, 2, 2],
            "filled_hw_ts": [3, 4, 5],
            "hw_pipeline": "DMAI",
            "TS0": 100,
            "cycles_ts": [118, 200, 200, 200, 200],
        },
    }

    assert cycle_count_conversion_cleanup(event, None) == [event]
    assert event["args"] == {
        "hw_pipeline": "DMAI",
        "TS0": 100,
        "cycles_ts": [118, 200, 200, 200, 200],
    }


def test_normalize_mixed_pipeline_shared_epoch(
        normalization_ctx, torch_jobhash):
    wrap = 1 << 32
    cases = [
        ("test_kernel", "kernel",
         [wrap - 1000, wrap - 900, wrap - 800,
          wrap - 700, wrap - 600],
         wrap - 800, 100,
         [wrap - 1000, wrap - 900, wrap - 800,
          wrap - 700, wrap - 600]),
        ("Memcpy (HtoD)", "gpu_memcpy",
         [wrap - 100, wrap + 100, wrap - 82, 0, 0],
         wrap - 100, 200,
         [wrap - 82] + [wrap + 100] * 4),
        ("Memcpy (HtoD)", "gpu_memcpy",
         [wrap - 16, wrap + 184, wrap + 2, 0, 0],
         wrap - 16, 200,
         [wrap + 2] + [wrap + 184] * 4),
        ("Memcpy (DtoH)", "gpu_memcpy",
         [0, 0, 0, wrap + 300, wrap + 400],
         wrap + 300, 100,
         [wrap + 300] * 4 + [wrap + 400]),
        ("test_kernel", "kernel",
         [wrap + 500, wrap + 600, wrap + 700,
          wrap + 800, wrap + 900],
         wrap + 700, 100,
         [wrap + 500, wrap + 600, wrap + 700,
          wrap + 800, wrap + 900]),
    ]

    events = []
    for name, category, values, start, duration, expected in cases:
        event = {
            "name": name,
            "cat": category,
            "ph": "X",
            "ts": 1000000.0 + start / 1000,
            "dur": duration / 1000,
            "pid": 0,
            "tid": 0,
            "args": {
                "cycles_ts": [v % wrap for v in values],
                "jobhash": torch_jobhash,
            },
        }

        normalization_ctx.tsx_32bit_local_correction(event)
        events.append((event, expected))

    for event, expected in events:
        normalization_ctx.tsx_32bit_global_correction(0, event)
        assert event["args"]["cycles_ts"] == expected
