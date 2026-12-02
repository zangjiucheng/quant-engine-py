"""PER-242 / S4 — the bindings and `qe_run` must agree, exactly.

Every backtest fixture below goes through both `qe_run` and
`qe.run_backtest`, and the equity curve (combined AND per leg) and the
trade count must match point for point.

`qe_run` is built from the PINNED SUBMODULE, not from a developer's own
quant-engine checkout — that one is on `main` while the submodule is on
a tag, and comparing across two engines would call every version
difference a binding bug. `tools/build-qe-run.sh` does it.

Exact equality, not `approx`. The binding does no arithmetic of its own:
both sides run the same engine source, and results.json writes doubles
with enough digits to round-trip. A tolerance would hide the one kind of
defect this test exists for.

It runs against whichever `qe` is importable, which is what lets
`tools/verify-wheel.sh` point it at an INSTALLED wheel rather than the
source tree:

  QE_RUN=/path/to/qe_run      the CLI to compare against
  QE_REQUIRE_QE_RUN=1         a missing qe_run FAILS instead of skipping
"""

import json
import math
import os
import pathlib
import subprocess
import tempfile
import unittest

import qe

REPO = pathlib.Path(__file__).resolve().parents[1]
ENGINE = REPO / "extern" / "quant-engine"
QE_RUN = pathlib.Path(os.environ.get("QE_RUN", REPO / "build" / "qe_run" / "bin" / "qe_run"))
REQUIRED = os.environ.get("QE_REQUIRE_QE_RUN") == "1"

# Every `backtest(...)` fixture in the engine whose data is a local CSV.
# The `_lint` ones are warning fixtures for `qe_run --check`, and sweeps
# and walk-forward are not what `run_backtest` runs.
# `qe_run_t60_3_per_leg_data.qe` and `qe_run_t89_12_portfolio.qe` are
# left out: they declare data per leg, which `load_bars` refuses ("does
# not walk yet"), so there is no bound run to compare.
FIXTURES = [
    "tests/fixtures/qe_run_smoke.qe",
    "tests/fixtures/qe_run_columnar_equity.qe",
    "tests/fixtures/qe_run_date_range.qe",
    "tests/fixtures/qe_run_single_symbol_portfolio.qe",  # two legs
    "tests/fixtures/qe_run_sizing_drift.qe",
]


def _curve(node):
    """[(t, equity)] from either results.json equity format.

    Non-finite equity is written as JSON null; it comes back as NaN so
    it compares like the bound side does.
    """
    if "equity_ts" in node:
        pairs = zip(node["equity_ts"], node["equity_values"])
    else:
        pairs = ((p["t"], p["equity"]) for p in node["equity_curve"])
    return [(t, math.nan if e is None else e) for t, e in pairs]


def _legs(results):
    """[(curve, n_trades)] per strategy, in the order qe_run wrote them.

    A portfolio writes a `strategies` array; a single strategy writes
    one curve and one trade list at the top level, and is one leg.
    """
    if "strategies" in results:
        return [(_curve(s), len(s["trades"])) for s in results["strategies"]]
    return [(_curve(results), len(results["trades"]))]


def _bound_curve(points):
    return [(p.timestamp_ns, p.equity) for p in points]


def _same(a, b):
    return a == b or (math.isnan(a) and math.isnan(b))


class QeRunParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not QE_RUN.exists():
            msg = (
                f"{QE_RUN} not built — run tools/build-qe-run.sh. Skipping means the "
                f"bindings' agreement with the engine is unverified."
            )
            if REQUIRED:
                raise AssertionError(msg)
            raise unittest.SkipTest(msg)

        cls.runs = {}
        out = pathlib.Path(tempfile.mkdtemp(prefix="qe-parity-"))
        prev = os.getcwd()
        # Same CWD for both sides: the fixtures' `file(...)` paths are
        # relative to the engine root, so resolving them from anywhere
        # else compares two different inputs.
        os.chdir(ENGINE)
        try:
            for fx in FIXTURES:
                dst = out / (pathlib.Path(fx).stem + ".json")
                r = subprocess.run(
                    [str(QE_RUN), fx, "--output", str(dst), "--quiet"],
                    capture_output=True,
                    text=True,
                )
                if r.returncode != 0:
                    raise AssertionError(f"qe_run {fx} exited {r.returncode}\n{r.stderr[-2000:]}")
                cfg = qe.load_qe(fx)
                bound = qe.run_backtest(cfg, qe.load_bars(cfg))
                cls.runs[fx] = (json.loads(dst.read_text()), cfg, bound)
        finally:
            os.chdir(prev)

    def test_the_cli_and_the_bindings_ran_the_same_engine(self):
        # Version AND commit. A version string survives a rebuild from a
        # dirty tree or a moved tag; the commit does not.
        for fx, (cli, _, _) in self.runs.items():
            with self.subTest(fixture=fx):
                engine = cli["provenance"]["engine"]
                self.assertEqual(engine["version"], qe.engine_version)
                self.assertEqual(engine["git_commit"], qe.engine_commit)

    def test_combined_equity_is_identical_point_for_point(self):
        for fx, (cli, _, bound) in self.runs.items():
            c, b = _curve(cli), _bound_curve(bound.combined_equity)
            with self.subTest(fixture=fx):
                self.assertEqual(len(c), len(b))
                self.assertGreater(len(c), 10, "a two-point curve would pass this vacuously")
            for i, ((ct, ce), (bt, be)) in enumerate(zip(c, b)):
                with self.subTest(fixture=fx, point=i):
                    self.assertEqual(ct, bt)
                    self.assertTrue(_same(ce, be), f"{ce!r} != {be!r}")

    def test_every_leg_matches(self):
        for fx, (cli, _, bound) in self.runs.items():
            legs = _legs(cli)
            with self.subTest(fixture=fx):
                self.assertEqual(len(legs), len(bound.per_strategy))
            for k, ((c, n), leg) in enumerate(zip(legs, bound.per_strategy)):
                with self.subTest(fixture=fx, leg=k):
                    self.assertEqual(n, leg.n_trades)
                    b = _bound_curve(leg.equity_curve)
                    self.assertEqual(len(c), len(b))
                    for (ct, ce), (bt, be) in zip(c, b):
                        self.assertEqual(ct, bt)
                        self.assertTrue(_same(ce, be), f"{ce!r} != {be!r}")

    def test_trade_count_matches(self):
        total = 0
        for fx, (cli, _, bound) in self.runs.items():
            n = sum(n for _, n in _legs(cli))
            with self.subTest(fixture=fx):
                self.assertEqual(n, sum(p.n_trades for p in bound.per_strategy))
            total += n
        self.assertGreater(total, 0, "a set of no-trade runs tests nothing")

    def test_capital_matches_the_config(self):
        # results.json's `run` block carries timing, not capital, so the
        # config is the common reference for both sides.
        for fx, (cli, cfg, bound) in self.runs.items():
            with self.subTest(fixture=fx):
                self.assertEqual(cfg.capital, bound.total_capital)
                self.assertEqual(_curve(cli)[0][1], bound.total_capital)

    # ---- the provenance invariant, made mechanical ------------------

    def test_qe_run_emits_provenance_and_the_binding_does_not(self):
        """PER-226's rule, as an assertion rather than a comment.

        `provenance.hpp:41-58`: no entry point does both caller-supplied
        bars and a `RunProvenance`. `qe_run` loads from the config it
        records, so it publishes one. `run_backtest` is handed a series
        by the caller, so it must not — an artifact naming
        `data/ibkr/.../AAPL.csv` over numbers from a hand-built array is
        a forgery nothing downstream can detect.

        This test fails if someone later "helpfully" attaches
        provenance to the bound result, which is the single most likely
        way this invariant gets broken.
        """
        cli, _, bound = self.runs[FIXTURES[0]]
        self.assertIn("provenance", cli)
        self.assertIn("data", cli["provenance"])

        for attr in ("provenance", "to_json", "run_provenance"):
            self.assertFalse(
                hasattr(bound, attr),
                f"PortfolioRun grew `{attr}`. A caller-supplied-bars run must not carry "
                f"provenance — see provenance.hpp:41-58. If this is intended, the "
                f"`caller_supplied` marker and bars hash go in the C++ FIRST.",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
