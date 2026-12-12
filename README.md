# quant-engine-py

Python bindings for **quant-engine** — a C++20 backtesting engine with
struct-of-arrays bar data, a zero-allocation hot loop, and a parallel
parameter sweep harness.

**Python drives the engine; Python does not participate in it.** You
start runs and read results. There is no per-bar callback and there
will not be one: it would take the GIL ~2500 times per backtest and
allocate on every one, voiding the performance properties the engine
exists for. That is a correctness boundary, enforced by a test that
counts Python frames entered during a run — not a roadmap item.

## Install

```bash
pip install quant-engine-py
```

**The current wheel is 0.6.1, CPython 3.12, macOS 14+ on Apple
Silicon** (`cp312-cp312-macosx_14_0_arm64`). Any other Python or OS gets
no matching distribution from `pip`. There is no Linux wheel, no Intel
wheel and no source distribution: the engine is a private repository,
so it ships compiled or not at all. That is the honest answer rather
than a build that fails halfway.

The floor moved from macOS 13 (0.5.3, `cp312-cp312-macosx_13_0_arm64`)
to 14 at 0.6.0, because the engine from 0.6.0 on uses a libc++ function Apple ships from 13.3,
and a wheel tag cannot say 13.3. Building from a checkout needs Python
3.10+.

Before a release, `tools/verify-wheel.sh` installs the built wheel into
an empty venv, checks its embedded engine version and commit, and runs
the test suite against that install, including exact equity-curve and
trade-count parity with `qe_run` built from the same commit
(`tools/build-qe-run.sh`).

## Use

```python
import qe

cfg  = qe.load_qe("strategy.qe")   # evaluate a .qe config
bars = qe.load_bars(cfg)           # resolve its data specs
res  = qe.run_backtest(cfg, bars)  # .combined_equity, .per_strategy

qe.engine_version                  # the engine this was compiled against
```

`load_bars` and `MultiBarSeries.align_intersection()` cut every symbol
to the days all of them trade, and apply the engine's alignment policy
the way `qe_run` does. Any lost history logs a warning. If the common
grid keeps less than half of the longest symbol's bars, they raise
`ValueError` naming that symbol, and `align_intersection()` leaves the
series unchanged. To run on the shorter window on purpose, narrow the
config's `date_range` or drop the symbol.

Also bound: `ic_analysis`, `rolling_ic_analysis`, `long_short_backtest`,
and the metrics (`sharpe`, `sortino`, `cagr`, `max_drawdown`,
`total_return`, `kahan_sum`). Bar columns come back as **read-only
numpy views** over the engine's own buffers, not copies.

`qe.engine_version` is not cosmetic. A binding compiled against one
engine and read as though it spoke for another does not crash — it
returns subtly different numbers. Built from a source tree, the module
compares the submodule's commit at import and **raises** on a mismatch.

## Research runs

`qe.research` drives the engine's CLIs for the two runs the bindings do
not cover yet, and returns what they wrote with its provenance:

```python
from qe import research

m  = research.export_feature_matrix("factors.qe", "out/train")  # qe_factor --export-matrix
m.feature_order, m.X, m.y                    # the engine's columns, read back bit-exact
m.security_id, m.available_at_ns, m.label_t0_ns, m.label_t1_ns
wf = research.run_walk_forward("wf.qe", "out/wf.json")           # qe_run, walk_forward(...)
wf.split, wf.windows
wf.provenance.engine, wf.provenance.config, wf.provenance.series, wf.provenance.artifacts
```

The matrix is the engine's spec `schema_version` 3. A spec of any other
version is refused with `ProvenanceError`. Each row carries the
engine's `ts_ns`, `bar_index`, `symbol` and `security_id`
(`file:<stem>` or `yahoo:<TICKER>`, not a verified security). It also
carries `available_at_ns`, `label_t0_ns` and `label_t1_ns` in UTC
nanoseconds: the session close the features were known at, and the
label's interval `(t0, t1]`. When the engine's calendar cannot place
every bar, it leaves those three empty for the whole export. They then
come back as `None`, never as 0, and `m.times_unmeasured_reason` says
why.

Python computes no feature and no split. The CLI must be the engine
these bindings were compiled from: a different version is refused before
the run, a different commit after it, unless you pass
`allow_engine_mismatch=True`.

## Documentation

Everything else — the `.qe` language, factor research, walk-forward
validation, the full bound surface, the sign conventions you need
before reading a drawdown — is at:

**<https://qe.jiucheng-zang.ca/python/>**

The engine's own documentation is at **<https://qe.jiucheng-zang.ca/>**.

## License

All rights reserved. Published for use, not for redistribution.
