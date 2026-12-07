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
