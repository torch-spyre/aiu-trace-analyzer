import os
import pathlib
import re
import json

import aiu_trace_analyzer.logger as aiulog
from aiu_trace_analyzer.types import TraceEvent
from aiu_trace_analyzer.pipeline.tools import PipelineContextTool
from aiu_trace_analyzer.pipeline import AbstractContext

_CACHED_BUNDLE_DIR_PREFIX_LEN = 16
_UNCACHED_BUNDLE_DIR_PREFIX_LEN = 8

_inductor_spyre_dir_name = "inductor-spyre"
_inductor_spyre_cache_dir_name = "inductor-spyre-cache"
_spyre_code_dir_name = "spyreCodeDir"
_perf_dir_name = "perf"
_ideal_cycles_json_file_name = "ideal_cycles.json"
_sdsc_bundle_mlir_file_name = "bundle.mlir"
_cache_kernel_name_file_name = "kernel_name.txt"
_provenance_event_prefix = "spyre_kernel_v1_"
_cache_kernel_name_prefix = "sdsc_"
_trailing_seq_pattern = re.compile(r"#\d+$")
_provenance_key_pattern = re.compile(r"_[a-z0-9]{16}$")
_legacy_kernel_event_pattern = re.compile(
    r"^(?:[0-9a-f]+_)?sdsc_(?P<op>.+?)_+\d+_+[a-z0-9]+(?:_*[a-z0-9]+)*_*$"
)


class SDSCBundles:
    inductor_base_dir = None
    cache_inductor_base_dir = None
    sdsc_bundle_dirs = {}
    cache_sdsc_bundle_dirs = {}
    sdsc_bundle_event_match = {}
    sdsc_bundle_dirs_handles = {}
    cache_sdsc_bundle_dirs_handles = {}

    @staticmethod
    def get_inductor_base_dir():
        return SDSCBundles.inductor_base_dir

    @staticmethod
    def get_cache_inductor_base_dir():
        return SDSCBundles.cache_inductor_base_dir

    @staticmethod
    def get_sdsc_bundle_dirs():
        return list(SDSCBundles.sdsc_bundle_dirs.values())

    @staticmethod
    def get_sdsc_bundle_dir(sdsc_bundle_dir_name: str):
        return SDSCBundles.sdsc_bundle_dirs.get(sdsc_bundle_dir_name)

    @staticmethod
    def get_sdsc_bundle_dir_names():
        return list(SDSCBundles.sdsc_bundle_dirs.keys())

    @staticmethod
    def get_cache_sdsc_bundle_dirs():
        return list(SDSCBundles.cache_sdsc_bundle_dirs.values())

    @staticmethod
    def get_cache_sdsc_bundle_dir(cache_sdsc_bundle_dir_name: str):
        return SDSCBundles.cache_sdsc_bundle_dirs.get(cache_sdsc_bundle_dir_name)

    @staticmethod
    def get_cache_sdsc_bundle_dir_names():
        return list(SDSCBundles.cache_sdsc_bundle_dirs.keys())

    @staticmethod
    def get_sdsc_bundle_dirs_handles():
        return SDSCBundles.sdsc_bundle_dirs_handles

    @staticmethod
    def get_cache_sdsc_bundle_dirs_handles():
        return SDSCBundles.cache_sdsc_bundle_dirs_handles

    @staticmethod
    def get_sdsc_bundle_dir_handles(sdsc_bundle_dir_name: str):
        return SDSCBundles.sdsc_bundle_dirs_handles.get(sdsc_bundle_dir_name)

    @staticmethod
    def get_cache_sdsc_bundle_dir_handles(cache_sdsc_bundle_dir_name: str):
        return SDSCBundles.cache_sdsc_bundle_dirs_handles.get(
            cache_sdsc_bundle_dir_name
        )

    @staticmethod
    def get_sdsc_bundle_event_match_dir(event_name: str):
        return SDSCBundles.sdsc_bundle_event_match.get(event_name, "")


class SDSCBundleMatchContext(AbstractContext, PipelineContextTool):
    def __init__(self, compiler_info: str = None) -> None:
        super().__init__()
        SDSCBundles.inductor_base_dir = (
            pathlib.Path(compiler_info) / _inductor_spyre_dir_name
        )
        SDSCBundles.cache_inductor_base_dir = (
            pathlib.Path(compiler_info) / _inductor_spyre_cache_dir_name
        )
        SDSCBundles.sdsc_bundle_dirs = (
            {d.name: d for d in SDSCBundles.inductor_base_dir.iterdir() if d.is_dir()}
            if SDSCBundles.inductor_base_dir.is_dir()
            else {}
        )
        SDSCBundles.cache_sdsc_bundle_dirs = (
            {
                d.name: d
                for d in SDSCBundles.cache_inductor_base_dir.iterdir()
                if d.is_dir()
            }
            if SDSCBundles.cache_inductor_base_dir.is_dir()
            else {}
        )
        SDSCBundles.sdsc_bundle_dirs_handles = (
            {
                d.name: {
                    v["debug_handle_"]["id"]
                    for p in d.glob("sdsc_*.json")
                    for v in json.loads(p.read_text()).values()
                    if "debug_handle_" in v
                }
                for d in SDSCBundles.inductor_base_dir.iterdir()
                if d.is_dir()
            }
            if SDSCBundles.inductor_base_dir.is_dir()
            else {}
        )
        SDSCBundles.cache_sdsc_bundle_dirs_handles = (
            {
                d.name: {
                    v["debug_handle_"]["id"]
                    for p in d.glob("sdsc_*.json")
                    for v in json.loads(p.read_text()).values()
                    if "debug_handle_" in v
                }
                for d in SDSCBundles.cache_inductor_base_dir.iterdir()
                if d.is_dir()
            }
            if SDSCBundles.cache_inductor_base_dir.is_dir()
            else {}
        )

    def _get_cache_kernel_name(self, cache_sdsc_bundle_dir_name: str):
        cache_sdsc_bundle_dir = SDSCBundles.get_cache_sdsc_bundle_dir(
            cache_sdsc_bundle_dir_name
        )
        if cache_sdsc_bundle_dir is None:
            return None
        cache_kernel_name_file = cache_sdsc_bundle_dir / _cache_kernel_name_file_name
        if not cache_kernel_name_file.is_file():
            return None
        lines = cache_kernel_name_file.read_text().splitlines()
        return (
            lines[0].strip()[len(_cache_kernel_name_prefix) :]
            if lines and lines[0].startswith(_cache_kernel_name_prefix)
            else None
        )

    def _truncate_event_name(self, event_name: str):
        if not event_name:
            return None
        trunc_event_name = event_name
        if event_name.startswith(_provenance_event_prefix):
            trunc_event_name = event_name[len(_provenance_event_prefix) :]
            trunc_event_name = _trailing_seq_pattern.sub("", trunc_event_name)
            trunc_event_name = _provenance_key_pattern.sub("", trunc_event_name)
        elif (
            legacy_kernel_event_match := _legacy_kernel_event_pattern.match(event_name)
        ) is not None:
            trunc_event_name = legacy_kernel_event_match.group("op")
        return trunc_event_name

    def _apply_bundle_match(
        self, event: TraceEvent, event_name_source: str
    ) -> TraceEvent:
        event["args"]["orig_name"] = (
            event_name_source if event["name"] in event_name_source else event["name"]
        )
        trunc_event_name = self._truncate_event_name(event_name_source)
        # Strip digits from the truncated event name so the orig_name isn't overwritten if the event is matched again
        event["name"] = (
            re.sub(r"\d+", "", trunc_event_name).rstrip("_")
            if trunc_event_name is not None
            else event["name"]
        )
        return event

    def _bundle_match_by_sdsc_bundle_dir_prefix(
        self, event: TraceEvent, event_sdsc_bundle_dir_prefix: str
    ):
        is_cache = False
        sdsc_bundle_dir_names = []
        if len(event_sdsc_bundle_dir_prefix) == _CACHED_BUNDLE_DIR_PREFIX_LEN:
            is_cache = True
            sdsc_bundle_dir_names = SDSCBundles.get_cache_sdsc_bundle_dir_names()
        elif len(event_sdsc_bundle_dir_prefix) == _UNCACHED_BUNDLE_DIR_PREFIX_LEN:
            is_cache = False
            sdsc_bundle_dir_names = SDSCBundles.get_sdsc_bundle_dir_names()
        match = [
            sb_name
            for sb_name in sdsc_bundle_dir_names
            if event_sdsc_bundle_dir_prefix in sb_name
        ]
        if match:
            event_name_src = (
                self._get_cache_kernel_name(match[0]) if is_cache else match[0]
            )
            return match[0], self._apply_bundle_match(event, event_name_src)
        return None, event

    def _bundle_match_by_debug_handle(
        self, event: TraceEvent, event_debug_handles: set
    ):
        match = [
            (sb_name, is_cache)
            for is_cache, dirs_handles in (
                (False, SDSCBundles.get_sdsc_bundle_dirs_handles()),
                (True, SDSCBundles.get_cache_sdsc_bundle_dirs_handles()),
            )
            for sb_name, sb_dir_handles in dirs_handles.items()
            if sb_dir_handles == event_debug_handles
        ]
        if match:
            sb_name, is_cache = match[0]
            event_name_src = (
                self._get_cache_kernel_name(sb_name) if is_cache else sb_name
            )
            return sb_name, self._apply_bundle_match(event, event_name_src)
        return None, event

    def _bundle_match_by_legacy_path(self, event: TraceEvent):
        sdsc_bundle_name = None
        if _inductor_spyre_dir_name + "/" in event["name"]:
            sdsc_bundle_name = (
                event["name"].split(_inductor_spyre_dir_name + "/")[1].split("/")[0]
            )
        elif (
            _sdsc_bundle_mlir_file_name in event["name"]
            or _spyre_code_dir_name in event["name"]
        ):
            sdsc_bundle_name = event["name"].split("/")[0]
        else:
            sdsc_bundle_name = event["name"]
        if not sdsc_bundle_name:
            return None, event
        match = [
            sb_name
            for sb_name in SDSCBundles.get_sdsc_bundle_dir_names()
            if sb_name.startswith(sdsc_bundle_name)
        ]
        if match:
            return match[0], self._apply_bundle_match(event, match[0])
        else:
            return None, event

    def check_bundle_match(self, event: TraceEvent) -> list[TraceEvent]:
        if not self.is_acc_kernel(event):
            return [event]

        event_sdsc_bundle_dir_prefix = event["args"].get("sdsc_bundle_dir_prefix")
        debug_handles = event["args"].get("debug_handles")
        event_debug_handles = set(debug_handles) if debug_handles else set()

        bundle_match = None
        # Bundle Match by sdsc_bundle_dir_prefix
        if event_sdsc_bundle_dir_prefix is not None:
            bundle_match, event = self._bundle_match_by_sdsc_bundle_dir_prefix(
                event, event_sdsc_bundle_dir_prefix
            )
        # Bundle Match by debug_handles (also the fallback if the prefix matched no bundle)
        if bundle_match is None and event_debug_handles:
            bundle_match, event = self._bundle_match_by_debug_handle(
                event, event_debug_handles
            )
        # Bundle Match by Legacy Path
        elif (
            bundle_match is None
            and event_sdsc_bundle_dir_prefix is None
            and not event_debug_handles
        ):
            bundle_match, event = self._bundle_match_by_legacy_path(event)

        # orig_name is only set by the matchers on a successful match
        if bundle_match is not None:
            SDSCBundles.sdsc_bundle_event_match[event["args"]["orig_name"]] = (
                bundle_match
            )
        return [event]


def read_ideal_cycles(sdsc_bundle_dir: str, with_cache: bool):
    sdsc_bundle_dir_path = (
        SDSCBundles.get_cache_inductor_base_dir() / sdsc_bundle_dir
        if with_cache
        else SDSCBundles.get_inductor_base_dir() / sdsc_bundle_dir
    )
    json_path = sdsc_bundle_dir_path / _perf_dir_name / _ideal_cycles_json_file_name
    if not json_path.exists():
        return 0.00, "NA"
    with open(json_path) as f:
        entries = json.load(f)
        for entry in entries:
            if entry["sdsc_name"] == "TOTAL":
                return entry["ideal_cycles"], entry["op_category"]
        return 0.00, "NA"


def sdsc_bundle_match(event: TraceEvent, context: AbstractContext) -> list[TraceEvent]:
    """
    Get the SDSC bundle directory match for the kernel event
    """
    assert isinstance(context, SDSCBundleMatchContext)
    return context.check_bundle_match(event)
