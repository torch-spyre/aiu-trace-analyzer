# Copyright 2026 IBM Corporation

import pytest

from aiu_trace_analyzer.pipeline.power import PowerExtractionContext
from aiu_trace_analyzer.dialect import InputDialectTORCH
from aiu_trace_analyzer.types import GlobalIngestData


@pytest.mark.parametrize("use_ts4, filled, expected_ts", [
    (True, [4, 5], []),
    (False, [1, 2, 3], []),
    (True, [1, 2, 3], [400.0]),
    (True, [], [300.0, 400.0]),
    (False, [], [300.0]),
])
def test_power_extraction_with_filled_timestamps(
        use_ts4, filled, expected_ts):
    jobhash = GlobalIngestData.add_job_info(
        source_uri="test_power_torch.json",
        data_dialect=InputDialectTORCH(),
    )
    event = {
        "name": "Memcpy (DtoH)",
        "cat": "gpu_memcpy",
        "ph": "X",
        "ts": 400.0,
        "dur": 100.0,
        "pid": 0,
        "tid": 0,
        "args": {
            "cycles_ts": [100, 200, 300, 400, 500],
            "ts_all": [100.0, 200.0, 300.0, 400.0, 500.0],
            "power_consumed": 1000,
            "filled_hw_ts": filled,
            "jobhash": jobhash,
        },
    }

    context = PowerExtractionContext(use_ts4=use_ts4)
    counters = context.build_input_events(event)

    assert [counter["ts"] for counter in counters] == expected_ts


def test_power_extraction_first_valid_counter():
    jobhash = GlobalIngestData.add_job_info(
        source_uri="test_power_sequence.json",
        data_dialect=InputDialectTORCH(),
    )
    context = PowerExtractionContext(use_ts4=True)
    compute_context = PowerExtractionContext(use_ts4=True)

    event = {
        "name": "Memcpy (HtoD)",
        "cat": "gpu_memcpy",
        "ph": "X",
        "ts": 100.0,
        "dur": 1.0,
        "pid": 0,
        "tid": 0,
        "args": {
            "cycles_ts": [100, 200, 300, 400, 500],
            "ts_all": [97.0, 98.0, 99.0, 100.0, 101.0],
            "power_consumed": 1000,
            "filled_hw_ts": [3, 4, 5],
            "jobhash": jobhash,
        },
    }

    assert context.build_input_events(event) == []
    assert not context.processed_first

    event["name"] = "Memcpy (DtoH)"
    event["args"]["filled_hw_ts"] = [1, 2, 3]
    event["args"]["ts_all"] = [197.0, 198.0, 199.0, 200.0, 201.0]
    event["args"]["power_consumed"] = 2000

    counters = context.build_input_events(event)
    assert [counter["ts"] for counter in counters] == [200.0]
    assert context.processed_first[context.queue_hash(0)]
    assert compute_context.compute_power(counters[0]) == []

    event["name"] = "test_kernel"
    event["cat"] = "kernel"
    event["args"]["filled_hw_ts"] = []
    event["args"]["ts_all"] = [297.0, 298.0, 299.0, 300.0, 301.0]
    event["args"]["power_consumed"] = 3000

    counters = context.build_input_events(event)
    assert [counter["ts"] for counter in counters] == [300.0]

    output = compute_context.compute_power(counters[0])
    assert len(output) == 1
    assert output[0]["ts"] == 200.0
    assert output[0]["args"]["Watts"] == pytest.approx(0.234375)

    event["pid"] = 1
    counters = context.build_input_events(event)
    assert [counter["ts"] for counter in counters] == [299.0, 300.0]
