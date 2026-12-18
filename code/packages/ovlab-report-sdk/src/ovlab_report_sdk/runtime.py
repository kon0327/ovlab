"""Read-only canonical input views and bounded report output declarations.

The contracts enforce path bounds and immutable metadata. The worker must still
mount canonical storage read-only; a Python interface is not a security sandbox.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from .validation import ReportModuleValidationError, _freeze, _identifier, _relative, _strings, _text


def _inside(root: Path, relative: str, label: str) -> Path:
    _relative(relative, label)
    target = (root / relative).resolve()
    if not target.is_relative_to(root):
        raise ReportModuleValidationError(f"{label} escapes its root")
    return target


@dataclass(frozen=True, slots=True)
class CanonicalRunView:
    category: str
    run_id: str
    schema_version: str
    root: Path
    manifest: Mapping
    metric_results: tuple[Mapping, ...] = ()

    def __post_init__(self):
        if not isinstance(self.category, str) or self.category not in {"evaluate", "train"}:
            raise ReportModuleValidationError("run category must be evaluate or train")
        _identifier(self.run_id, "run_id")
        _text(self.schema_version, "schema_version")
        root = Path(self.root).resolve()
        if not root.is_dir():
            raise ReportModuleValidationError("canonical root must be an existing directory")
        if not isinstance(self.manifest, Mapping):
            raise ReportModuleValidationError("manifest must be a mapping")
        if not isinstance(self.metric_results, (tuple, list)):
            raise ReportModuleValidationError("metric_results must be a sequence")
        results = tuple(self.metric_results)
        if any(not isinstance(result, Mapping) for result in results):
            raise ReportModuleValidationError("metric_results must contain recorded result mappings")
        object.__setattr__(self, "root", root)
        object.__setattr__(self, "manifest", _freeze(self.manifest, "canonical manifest"))
        object.__setattr__(self, "metric_results", tuple(_freeze(result, "metric result") for result in results))

    def read_bytes(self, relative_path: str) -> bytes:
        return _inside(self.root, relative_path, "canonical input path").read_bytes()


@dataclass(frozen=True, slots=True)
class ReportRequest:
    runs: tuple[CanonicalRunView, ...]
    staging: Path
    profile_id: str
    config: Mapping = field(default_factory=dict)
    output_kinds: tuple[str, ...] = ("html",)
    context: Mapping = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.runs, (tuple, list)):
            raise ReportModuleValidationError("runs must be a sequence")
        runs = tuple(self.runs)
        if any(not isinstance(run, CanonicalRunView) for run in runs):
            raise ReportModuleValidationError("runs must contain canonical views")
        if not isinstance(self.context, Mapping):
            raise ReportModuleValidationError("context must be a mapping")
        if not runs and not self.context:
            raise ReportModuleValidationError("a report requires canonical runs or a workflow context")
        if len({(run.category, run.run_id) for run in runs}) != len(runs):
            raise ReportModuleValidationError("runs contains duplicate canonical identities")
        staging = Path(self.staging).resolve()
        if not staging.is_dir():
            raise ReportModuleValidationError("staging must be a core-created directory")
        if any(staging.is_relative_to(run.root) or run.root.is_relative_to(staging) for run in runs):
            raise ReportModuleValidationError("report staging must be separate from canonical inputs")
        _identifier(self.profile_id, "profile_id")
        if not isinstance(self.config, Mapping):
            raise ReportModuleValidationError("config must be a mapping")
        object.__setattr__(self, "runs", runs)
        object.__setattr__(self, "staging", staging)
        object.__setattr__(self, "config", _freeze(self.config))
        object.__setattr__(self, "context", _freeze(self.context, "report context"))
        object.__setattr__(self, "output_kinds", _strings(self.output_kinds, "output_kinds"))
        for kind in self.output_kinds:
            _identifier(kind, "output kind")


@dataclass(frozen=True, slots=True)
class ReportFile:
    path: str
    media_type: str = "application/octet-stream"

    def __post_init__(self):
        _relative(self.path, "report file path")
        _text(self.media_type, "media_type")


@dataclass(frozen=True, slots=True)
class ReportOutput:
    files: tuple[ReportFile, ...]

    def __post_init__(self):
        if not isinstance(self.files, (tuple, list)):
            raise ReportModuleValidationError("report output must be a sequence")
        files = tuple(self.files)
        if not files or any(not isinstance(item, ReportFile) for item in files):
            raise ReportModuleValidationError("report output must contain declared files")
        if len({item.path for item in files}) != len(files):
            raise ReportModuleValidationError("report output contains duplicate paths")
        object.__setattr__(self, "files", files)

    def validate_files(self, staging: Path) -> tuple[Path, ...]:
        """Validate each declared file; core seals and publishes the inventory."""
        root = Path(staging).resolve()
        if not root.is_dir():
            raise ReportModuleValidationError("staging must be an existing directory")
        resolved = tuple(_inside(root, item.path, "report file path") for item in self.files)
        if any(not path.is_file() for path in resolved):
            raise ReportModuleValidationError("report output contains a missing or non-file entry")
        if len(set(resolved)) != len(resolved):
            raise ReportModuleValidationError("report output paths alias the same file")
        return resolved
