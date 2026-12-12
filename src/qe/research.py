"""Research runs from Python, with the provenance of every result.

Two entry points, both of which drive the engine's own CLIs:

- `export_feature_matrix` runs `qe_factor CONFIG --export-matrix STEM`
  and returns the training matrix the engine wrote.
- `run_walk_forward` runs `qe_run CONFIG` on a `walk_forward(...)` config
  and returns its windows and split settings.

**Python computes nothing the engine computes.** The feature columns, the
feature order, the labels, the split boundaries and the data digests are
read from the files the CLI wrote. A feature recomputed in pandas would
differ at warm-up edges and in NaN handling, and a model trained on it
would score on a distribution it never saw. Python only hashes files and
parses JSON and CSV.

**The CLI, not an in-process call.** The bindings cannot yet run a
research pass or a walk-forward and record the same provenance the CLIs
do, so these functions shell out until they can.

## The engine check

The CLI must be the engine the bindings were compiled against. Before
the run, `--version` must equal `qe.engine_version`. After it, the
commit the CLI wrote into its artifact must equal `qe.engine_commit`
from a clean tree. An engine that records no commit (`qe_factor` up to
v0.6.0) cannot pass the second check. Any failure raises
`EngineMismatchError`. Pass `allow_engine_mismatch=True` to accept the
run anyway. The result then has `provenance.engine_verified == False`
and still records whatever the CLI reported.

## Paths

Data paths inside a `.qe` file are relative to the directory the CLI
runs in, so both functions take `cwd` (default: the current directory)
and run the CLI there. Output paths are always passed to the CLI
explicitly, so Python never has to read them out of the config.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

import qe

__all__ = [
    "Artifact",
    "DataInput",
    "EngineIdentity",
    "EngineMismatchError",
    "EngineRunError",
    "FeatureMatrix",
    "Provenance",
    "ProvenanceError",
    "Series",
    "SplitSettings",
    "WalkForwardRun",
    "WalkForwardWindow",
    "export_feature_matrix",
    "run_walk_forward",
]

PathLike = str | os.PathLike[str]

# The `qe_factor --export-matrix` spec this module reads: `schema_version`
# 3 (engine T113.1) and the columns before the features.
_MATRIX_SCHEMA_VERSION = 3
_MATRIX_TIMES = ("available_at_ns", "label_t0_ns", "label_t1_ns")
_MATRIX_LEADING = ("ts_ns", "bar_index", "symbol", "security_id", *_MATRIX_TIMES)


class EngineMismatchError(RuntimeError):
    """The CLI is not, or cannot be shown to be, the bindings' engine."""


class EngineRunError(RuntimeError):
    """The CLI exited non-zero."""

    def __init__(self, command: Sequence[str], returncode: int, stderr: str) -> None:
        super().__init__(
            f"{pathlib.Path(command[0]).name} exited {returncode}\n"
            f"command: {' '.join(command)}\n{stderr[-4000:]}"
        )
        self.command = tuple(command)
        self.returncode = returncode
        self.stderr = stderr


class ProvenanceError(RuntimeError):
    """An artifact disagrees with its inputs, or is not the run asked for."""


@dataclasses.dataclass(frozen=True)
class Artifact:
    """A file and the sha256 of its bytes, taken by Python."""

    path: pathlib.Path
    sha256: str


@dataclasses.dataclass(frozen=True)
class EngineIdentity:
    """The engine as the CLI reported it.

    `commit` is None when the CLI's artifact records no commit.
    `tree_state` is "clean", "dirty" or "unknown".
    """

    version: str
    commit: str | None
    tree_state: str


@dataclasses.dataclass(frozen=True)
class DataInput:
    """One data input the engine reports it read.

    `file_sha256` is the sha256 of the file's bytes after the run, for a
    `file` source. It is None for a network source.
    """

    source: str
    locator: str
    resolution: str
    cache_dir: str | None
    file_sha256: str | None


@dataclasses.dataclass(frozen=True)
class Series:
    """One symbol's bars as the engine loaded and aligned them.

    `sha256` is the engine's digest of the bars and of their price basis.
    The `price_level_*` fields record the basis: 1.0 throughout means the
    vendor's prices, anything else is the as-traded level.
    """

    symbol: str
    n_bars: int
    first_ts_ns: int
    last_ts_ns: int
    sha256: str
    price_level_factor: float
    price_level_per_bar: bool
    price_level_factor_newest: float


@dataclasses.dataclass(frozen=True)
class Provenance:
    """Where a result came from.

    `record` is the engine's own provenance object, verbatim, or an empty
    mapping when the CLI wrote none. The typed fields are read from it.
    `inputs` and `series` are empty when the CLI recorded no data.
    """

    engine: EngineIdentity
    engine_verified: bool
    bindings_commit: str
    config: Artifact
    inputs: tuple[DataInput, ...]
    series: tuple[Series, ...]
    command: tuple[str, ...]
    cwd: pathlib.Path
    started_utc: str | None
    artifacts: Mapping[str, Artifact]
    record: Mapping[str, Any]


@dataclasses.dataclass(frozen=True)
class FeatureMatrix:
    """The training matrix `qe_factor --export-matrix` wrote.

    Row `i` is `(ts_ns[i], bar_index[i], symbol[i], security_id[i],
    available_at_ns[i], label_t0_ns[i], label_t1_ns[i], X[i], y[i])`, the
    columns of spec `schema_version` 3. The columns of `X` are
    `feature_order`, the order of `spec["features"]`. `y` is the forward
    return over `(label_t0_ns, label_t1_ns]`, `horizon` bars. The arrays
    are read-only.

    `security_id` is `yahoo:<TICKER>` or `file:<stem>`, not a verified
    security (`spec["identity"]["verified"]` is false).

    `available_at_ns`, `label_t0_ns` and `label_t1_ns` are int64 arrays
    of UTC nanoseconds, or all three are None: the engine leaves them
    empty for the whole export when its calendar cannot place every bar,
    and `times_unmeasured_reason` then says why. They are never filled
    in by Python.
    """

    feature_order: tuple[str, ...]
    lookbacks: tuple[int, ...]
    horizon: int
    ts_ns: np.ndarray
    bar_index: np.ndarray
    symbol: np.ndarray
    security_id: np.ndarray
    available_at_ns: np.ndarray | None
    label_t0_ns: np.ndarray | None
    label_t1_ns: np.ndarray | None
    times_unmeasured_reason: str | None
    X: np.ndarray
    y: np.ndarray
    spec: Mapping[str, Any]
    report: Mapping[str, Any]
    provenance: Provenance


@dataclasses.dataclass(frozen=True)
class SplitSettings:
    """The walk-forward split, as `results.json` records it."""

    train_ns: int
    test_ns: int
    step_ns: int
    purge_bars: int
    optimized: bool
    warmup_bars: int
    windows_short_of_warmup: int


@dataclasses.dataclass(frozen=True)
class WalkForwardWindow:
    train_start_ns: int
    train_end_ns: int
    test_start_ns: int
    test_end_ns: int
    in_sample: Mapping[str, Any]
    out_of_sample: Mapping[str, Any]
    best_params: Mapping[str, Any]
    best_score: float | None


@dataclasses.dataclass(frozen=True)
class WalkForwardRun:
    """A `walk_forward(...)` run. `results` is the whole `results.json`."""

    split: SplitSettings
    windows: tuple[WalkForwardWindow, ...]
    summary: Mapping[str, Any]
    results: Mapping[str, Any]
    provenance: Provenance


def export_feature_matrix(
    config: PathLike,
    stem: PathLike,
    *,
    cwd: PathLike | None = None,
    bin_dir: PathLike | None = None,
    allow_engine_mismatch: bool = False,
) -> FeatureMatrix:
    """Run `qe_factor CONFIG --export-matrix STEM` and read what it wrote.

    Writes `STEM.csv`, `STEM.spec.json` and the research report
    `STEM.report.json`. Relative paths are resolved against `cwd`.
    """
    run_dir = _run_dir(cwd)
    stem_path = run_dir / pathlib.Path(stem)
    outputs = {
        "csv": _suffixed(stem_path, ".csv"),
        "spec": _suffixed(stem_path, ".spec.json"),
        "report": _suffixed(stem_path, ".report.json"),
    }
    args = ["--export-matrix", str(stem_path), "--output", str(outputs["report"])]
    run = _run("qe_factor", config, args, outputs, run_dir, bin_dir, allow_engine_mismatch)
    _require_written("qe_factor", outputs.values())

    spec = json.loads(outputs["spec"].read_bytes())
    report = json.loads(outputs["report"].read_bytes())
    # The spec and the report describe one run; the spec is the one that
    # travels with the matrix, so it is the one read.
    provenance = run.finish(spec.get("provenance"), outputs)

    version = spec.get("schema_version")
    if version != _MATRIX_SCHEMA_VERSION:
        raise ProvenanceError(
            f"{outputs['spec']}: schema_version {version!r}; these bindings read "
            f"{_MATRIX_SCHEMA_VERSION}. Run the qe_factor of engine {qe.engine_version}."
        )
    feature_order = tuple(f["name"] for f in spec["features"])
    columns = tuple(spec["columns"])
    if columns != (*_MATRIX_LEADING, *feature_order, "y"):
        raise ProvenanceError(
            f"{outputs['spec']}: columns {list(columns)} are not {', '.join(_MATRIX_LEADING)}, "
            f"the features {list(feature_order)} and y"
        )
    reason = spec["available_at"]["unmeasured_reason"]
    m = _read_matrix(outputs["csv"], columns, int(spec["rows"]), times_measured=reason is None)
    return FeatureMatrix(
        feature_order=feature_order,
        lookbacks=tuple(int(f["lookback"]) for f in spec["features"]),
        horizon=int(spec["horizon"]),
        times_unmeasured_reason=reason,
        **m,
        spec=spec,
        report=report,
        provenance=provenance,
    )


def run_walk_forward(
    config: PathLike,
    results: PathLike,
    *,
    cwd: PathLike | None = None,
    bin_dir: PathLike | None = None,
    allow_engine_mismatch: bool = False,
) -> WalkForwardRun:
    """Run `qe_run CONFIG --output RESULTS` on a `walk_forward(...)` config."""
    run_dir = _run_dir(cwd)
    outputs = {"results": run_dir / pathlib.Path(results)}
    args = ["--quiet", "--output", str(outputs["results"])]
    run = _run("qe_run", config, args, outputs, run_dir, bin_dir, allow_engine_mismatch)
    if not outputs["results"].is_file():
        # qe_run up to v0.6.0 ignores --output on a walk_forward(...) config
        # and writes to the config's own output(results = ...). Its summary
        # names the file it wrote.
        m = re.search(r"^\s*Output\s+(.+?)\s*$", run.stdout, re.MULTILINE)
        if m is not None:
            outputs = {"results": run_dir / m.group(1)}
    _require_written("qe_run", outputs.values())

    doc = json.loads(outputs["results"].read_bytes())
    provenance = run.finish(doc.get("provenance"), outputs)
    strategy = doc.get("strategy", {})
    if strategy.get("name") != "walk_forward" or "walk_forward" not in doc:
        raise ProvenanceError(
            f"{run.config_path} did not run as walk_forward(...); "
            f"results.json names strategy {strategy.get('name')!r}"
        )
    p = strategy["params"]
    split = SplitSettings(
        train_ns=int(p["train_ns"]),
        test_ns=int(p["test_ns"]),
        step_ns=int(p["step_ns"]),
        purge_bars=int(p["purge_bars"]),
        optimized=bool(p["optimized"]),
        warmup_bars=int(p["warmup_bars"]),
        windows_short_of_warmup=int(p["windows_short_of_warmup"]),
    )
    windows = tuple(
        WalkForwardWindow(
            train_start_ns=int(w["train"]["start_ns"]),
            train_end_ns=int(w["train"]["end_ns"]),
            test_start_ns=int(w["test"]["start_ns"]),
            test_end_ns=int(w["test"]["end_ns"]),
            in_sample=w["in_sample_metrics"],
            out_of_sample=w["out_of_sample_metrics"],
            best_params=w["best_params"],
            best_score=w["best_score"],
        )
        for w in doc["walk_forward"]["windows"]
    )
    return WalkForwardRun(
        split=split,
        windows=windows,
        summary=doc["summary"],
        results=doc,
        provenance=provenance,
    )


@dataclasses.dataclass(frozen=True)
class _Run:
    """A finished CLI run whose artifacts have not been read yet."""

    command: tuple[str, ...]
    cwd: pathlib.Path
    config_path: pathlib.Path
    config_sha256: str
    cli_version: str
    stdout: str
    allow_engine_mismatch: bool

    def finish(
        self, record: Mapping[str, Any] | None, outputs: Mapping[str, pathlib.Path]
    ) -> Provenance:
        record = record or {}
        engine = record.get("engine", {})
        identity = EngineIdentity(
            version=engine.get("version", self.cli_version),
            commit=engine.get("git_commit"),
            tree_state=engine.get("git_tree_state", "unknown"),
        )
        verified = identity.commit == qe.engine_commit and identity.tree_state == "clean"
        if not verified and not self.allow_engine_mismatch:
            raise EngineMismatchError(_mismatch_message(identity, self.command[0]))

        reported_sha = record.get("config", {}).get("sha256")
        if reported_sha is not None and reported_sha != self.config_sha256:
            raise ProvenanceError(
                f"{self.config_path} changed while {self.command[0]} ran: it read a config "
                f"with sha256 {reported_sha}, the file on disk before the run was "
                f"{self.config_sha256}"
            )

        data = record.get("data", {})
        return Provenance(
            engine=identity,
            engine_verified=verified,
            bindings_commit=qe.engine_commit,
            config=Artifact(self.config_path, self.config_sha256),
            inputs=tuple(self._input(s) for s in data.get("specs", [])),
            series=tuple(_series(s) for s in data.get("series", [])),
            command=self.command,
            cwd=self.cwd,
            started_utc=record.get("run", {}).get("started_utc"),
            artifacts={k: Artifact(p, _sha256(p)) for k, p in outputs.items()},
            record=record,
        )

    def _input(self, spec: Mapping[str, Any]) -> DataInput:
        file_sha = None
        if spec["source"] == "file":
            file_sha = _sha256(self.cwd / spec["locator"])
        return DataInput(
            source=spec["source"],
            locator=spec["locator"],
            resolution=spec["resolution"],
            cache_dir=spec.get("cache_dir"),
            file_sha256=file_sha,
        )


def _run(
    tool: str,
    config: PathLike,
    args: Sequence[str],
    outputs: Mapping[str, pathlib.Path],
    run_dir: pathlib.Path,
    bin_dir: PathLike | None,
    allow_engine_mismatch: bool,
) -> _Run:
    binary = _find(tool, bin_dir)
    cli_version = _cli_version(binary)
    if cli_version != qe.engine_version and not allow_engine_mismatch:
        raise EngineMismatchError(
            f"{binary} is engine {cli_version}; these bindings were compiled against "
            f"{qe.engine_version}. Point bin_dir at CLIs built from the same engine, or pass "
            f"allow_engine_mismatch=True."
        )

    config_path = run_dir / pathlib.Path(config)
    config_sha = _sha256(config_path)
    # A file left by an earlier run would otherwise be read as this one's.
    for path in outputs.values():
        path.unlink(missing_ok=True)
        path.parent.mkdir(parents=True, exist_ok=True)

    command = (str(binary), str(config), *args)
    done = subprocess.run(command, cwd=run_dir, capture_output=True, text=True)
    if done.returncode != 0:
        raise EngineRunError(command, done.returncode, done.stderr)
    return _Run(
        command=command,
        cwd=run_dir,
        config_path=config_path,
        config_sha256=config_sha,
        cli_version=cli_version,
        stdout=done.stdout,
        allow_engine_mismatch=allow_engine_mismatch,
    )


def _require_written(tool: str, paths: Iterable[pathlib.Path]) -> None:
    for path in paths:
        if not path.is_file():
            raise ProvenanceError(f"{tool} exited 0 but did not write {path}")


def _mismatch_message(engine: EngineIdentity, binary: str) -> str:
    if engine.commit is None:
        what = f"records no engine commit (engine {engine.version})"
    elif engine.commit != qe.engine_commit:
        what = f"ran engine commit {engine.commit}"
    else:
        what = f"ran engine commit {engine.commit} from a {engine.tree_state} tree"
    return (
        f"{binary} {what}; these bindings were compiled from {qe.engine_commit}. "
        f"Pass allow_engine_mismatch=True to keep the result as unverified."
    )


def _series(s: Mapping[str, Any]) -> Series:
    return Series(
        symbol=s["symbol"],
        n_bars=int(s["n_bars"]),
        first_ts_ns=int(s["first_ts_ns"]),
        last_ts_ns=int(s["last_ts_ns"]),
        sha256=s["sha256"],
        price_level_factor=float(s["price_level_factor"]),
        price_level_per_bar=bool(s["price_level_per_bar"]),
        price_level_factor_newest=float(s["price_level_factor_newest"]),
    )


def _read_matrix(
    path: pathlib.Path, columns: tuple[str, ...], n_rows: int, *, times_measured: bool
) -> dict[str, np.ndarray | None]:
    """The matrix's columns by FeatureMatrix field.

    The time columns are None when the spec says they were not measured,
    and every cell must then be empty; otherwise no cell may be.
    """
    lead = len(_MATRIX_LEADING)
    ts_ns = np.empty(n_rows, dtype=np.int64)
    bar_index = np.empty(n_rows, dtype=np.int64)
    symbol = np.empty(n_rows, dtype=object)
    security_id = np.empty(n_rows, dtype=object)
    times = np.empty((n_rows, len(_MATRIX_TIMES)), dtype=object)
    X = np.empty((n_rows, len(columns) - lead - 1), dtype=np.float64)
    y = np.empty(n_rows, dtype=np.float64)
    with path.open(newline="") as f:
        reader = csv.reader(f)
        if tuple(next(reader)) != columns:
            raise ProvenanceError(f"{path}: header does not match the spec's columns")
        i = -1
        for i, row in enumerate(reader):
            if i >= n_rows:
                raise ProvenanceError(f"{path}: more rows than the spec's {n_rows}")
            ts_ns[i] = int(row[0])
            bar_index[i] = int(float(row[1]))
            symbol[i] = row[2]
            security_id[i] = row[3]
            times[i] = row[4:lead]
            # float() parses %.17g back to the same double, bit for bit.
            X[i] = [float(v) for v in row[lead:-1]]
            y[i] = float(row[-1])
    if i + 1 != n_rows:
        raise ProvenanceError(f"{path}: {i + 1} rows, the spec says {n_rows}")
    out: dict[str, np.ndarray | None] = {
        "ts_ns": ts_ns,
        "bar_index": bar_index,
        "symbol": symbol,
        "security_id": security_id,
        "X": X,
        "y": y,
    }
    for k, name in enumerate(_MATRIX_TIMES):
        cells = times[:, k]
        n_wrong = int((cells == "").sum()) if times_measured else int((cells != "").sum())
        if n_wrong:
            state = "empty" if times_measured else "filled"
            raise ProvenanceError(
                f"{path}: {name} is {state} in {n_wrong} of {n_rows} rows, but the spec says "
                f"the time columns were {'' if times_measured else 'not '}measured"
            )
        # An empty cell is null in the engine's format; reading it as 0
        # would put every row at the epoch.
        out[name] = cells.astype(np.int64) if times_measured else None
    for a in out.values():
        if a is not None:
            a.flags.writeable = False
    return out


def _cli_version(binary: pathlib.Path) -> str:
    out = subprocess.run([str(binary), "--version"], capture_output=True, text=True)
    m = re.search(r"\bv(\S+)", out.stdout)
    if out.returncode != 0 or m is None:
        raise EngineRunError((str(binary), "--version"), out.returncode, out.stderr or out.stdout)
    return m.group(1)


def _find(tool: str, bin_dir: PathLike | None) -> pathlib.Path:
    if bin_dir is not None:
        path = pathlib.Path(bin_dir) / tool
        if not path.is_file():
            raise FileNotFoundError(f"{tool} not found in {bin_dir}")
        return path.resolve()
    found = shutil.which(tool)
    if found is None:
        raise FileNotFoundError(f"{tool} not on PATH; pass bin_dir")
    return pathlib.Path(found).resolve()


def _run_dir(cwd: PathLike | None) -> pathlib.Path:
    return pathlib.Path(cwd if cwd is not None else os.getcwd()).resolve()


def _suffixed(stem: pathlib.Path, suffix: str) -> pathlib.Path:
    return stem.with_name(stem.name + suffix)


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
