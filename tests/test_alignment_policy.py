"""EPIC-99 T99.6 — the engine's alignment policy, applied by the bindings.

`align_intersection` cuts a universe to the days every member trades and
says nothing about the size of the cut. One recently-listed member
shortens the whole sample, the run succeeds, and the metrics improve
because they now cover a fraction of the requested window. The engine
answers that with `qe::io::check_alignment`: warn on any loss, refuse
past half. Every C++ caller applies it; these pin that the two binding
entry points do too, and that `qe_run` and `load_bars` refuse the same
config.

  QE_RUN=/path/to/qe_run      the CLI to compare against
  QE_REQUIRE_QE_RUN=1         a missing qe_run FAILS instead of skipping
"""

import datetime
import os
import pathlib
import subprocess
import tempfile
import unittest

import qe

REPO = pathlib.Path(__file__).resolve().parents[1]
QE_RUN = pathlib.Path(os.environ.get("QE_RUN", REPO / "build" / "qe_run" / "bin" / "qe_run"))
REQUIRED = os.environ.get("QE_REQUIRE_QE_RUN") == "1"

DAY = 86_400_000_000_000
T0 = 1_600_000_000_000_000_000
LONG = 60


def series(n, start=0):
    return qe.BarSeries.from_arrays(
        timestamps=[T0 + (start + i) * DAY for i in range(n)],
        open=[100.0 + i for i in range(n)],
        high=[101.0 + i for i in range(n)],
        low=[99.0 + i for i in range(n)],
        close=[100.5 + i for i in range(n)],
        volume=[1e6] * n,
    )


def universe(short_tail):
    """AAA over LONG sessions, BBB over only the last `short_tail` of them."""
    return qe.MultiBarSeries.from_series(
        symbols=["AAA", "BBB"], series=[series(LONG), series(short_tail, LONG - short_tail)]
    )


class AlignIntersection(unittest.TestCase):
    def test_identical_calendars_align(self):
        mb = qe.MultiBarSeries.from_series(symbols=["AAA", "BBB"], series=[series(LONG), series(LONG)])
        mb.align_intersection()
        self.assertEqual(mb.bar_count(), LONG)

    def test_a_loss_under_half_aligns(self):
        mb = universe(45)  # 25 % lost
        mb.align_intersection()
        self.assertEqual(mb.bar_count(), 45)
        self.assertEqual(len(mb.bars[0]), 45)

    def test_a_loss_over_half_is_refused(self):
        mb = universe(20)  # 67 % lost
        with self.assertRaises(ValueError) as c:
            mb.align_intersection()
        # The engine's message names the member that bound the cut, and
        # the binding entry point that refused.
        self.assertIn("'BBB'", str(c.exception))
        self.assertIn("MultiBarSeries.align_intersection", str(c.exception))

    def test_a_refusal_leaves_the_series_unaligned(self):
        # A caller who catches the error must not be left holding the
        # truncated universe the refusal exists to prevent.
        mb = universe(20)
        with self.assertRaises(ValueError):
            mb.align_intersection()
        self.assertEqual(list(mb.timestamps), [])
        self.assertEqual(len(mb.bars[0]), LONG)
        self.assertEqual(len(mb.bars[1]), 20)


def write_csv(path, n, start, missing=()):
    day0 = datetime.date(2020, 1, 1)
    lines = ["Date,Open,High,Low,Close,Adj Close,Volume"]
    for i in range(start, start + n):
        if i in missing:
            continue
        d = day0 + datetime.timedelta(days=i)
        p = 100.0 + (i % 7)
        lines.append(f"{d.isoformat()},{p:.2f},{p + 0.5:.2f},{p - 0.5:.2f},{p:.2f},{p:.2f},1000000")
    path.write_text("\n".join(lines) + "\n")


def write_config(directory, short_tail):
    """A two-symbol portfolio over local CSVs: AAA LONG days, BBB the last `short_tail`."""
    d = pathlib.Path(directory)
    write_csv(d / "AAA.csv", LONG, 0)
    write_csv(d / "BBB.csv", short_tail, LONG - short_tail)
    leg = """signal(
        entry  = close > sma(close, 3),
        exit   = close < sma(close, 3),
        symbol = "{sym}",
      )"""
    cfg = d / f"universe_{short_tail}.qe"
    cfg.write_text(f"""backtest(
  data = [file("{d / 'AAA.csv'}"), file("{d / 'BBB.csv'}")],
  strategy = portfolio(
    strategies = [{leg.format(sym='AAA')}, {leg.format(sym='BBB')}],
    weights = [0.5, 0.5],
  ),
  execution = execution(capital = 100_000),
  output = output(results = "{d / 'results.json'}"),
)
""")
    return cfg


MODEL = REPO / "extern" / "quant-engine" / "tests" / "fixtures" / "vlstm_model.json"


def write_scored_config(directory, scored):
    """`a` and `b` over LONG sessions, `b` missing one; the leg on `scored` reads a model.

    Aligning drops one bar of `a` and none of `b`: 1/60 lost, far under the
    fraction threshold, so only the engine's predict_position rule can refuse.
    The fixture model knows tickers a, b and c, hence the lowercase names.
    """
    d = pathlib.Path(directory)
    write_csv(d / "a.csv", LONG, 0)
    write_csv(d / "b.csv", LONG, 0, missing=(20,))
    position = (
        f'predict_position(model = "{MODEL}", features = [close, high, low], '
        f'feature_names = ["f0", "f1", "f2"])'
    )

    def leg(sym):
        entry = f"{position} > -2" if sym == scored else "close > sma(close, 3)"
        return f"""signal(
        entry  = {entry},
        exit   = close < sma(close, 3),
        symbol = "{sym}",
      )"""

    cfg = d / f"scored_{scored}.qe"
    cfg.write_text(f"""backtest(
  data = [file("{d / 'a.csv'}"), file("{d / 'b.csv'}")],
  strategy = portfolio(
    strategies = [{leg('a')}, {leg('b')}],
    weights = [0.5, 0.5],
  ),
  execution = execution(capital = 100_000),
  output = output(results = "{d / 'results.json'}"),
)
""")
    return cfg


class LoadBars(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory(prefix="qe-align-")
        self.addCleanup(self.dir.cleanup)

    def test_a_loss_under_half_loads(self):
        mb = qe.load_bars(qe.load_qe(str(write_config(self.dir.name, 45))))
        self.assertEqual(mb.symbols, ["AAA", "BBB"])
        self.assertEqual(mb.bar_count(), 45)

    def test_a_loss_over_half_is_refused(self):
        cfg = qe.load_qe(str(write_config(self.dir.name, 20)))
        with self.assertRaises(ValueError) as c:
            qe.load_bars(cfg)
        self.assertIn("'BBB'", str(c.exception))
        self.assertIn("load_bars", str(c.exception))


class QeRunAgrees(unittest.TestCase):
    """`qe_run` and `load_bars` take the same side of the threshold."""

    @classmethod
    def setUpClass(cls):
        if not QE_RUN.exists():
            msg = f"{QE_RUN} not built — run tools/build-qe-run.sh."
            if REQUIRED:
                raise AssertionError(msg)
            raise unittest.SkipTest(msg)

    def run_both(self, short_tail=None, scored=None):
        with tempfile.TemporaryDirectory(prefix="qe-align-") as d:
            cfg = write_config(d, short_tail) if scored is None else write_scored_config(d, scored)
            cli = subprocess.run(
                [str(QE_RUN), str(cfg), "--output", str(pathlib.Path(d) / "out.json")],
                capture_output=True,
                text=True,
            )
            try:
                qe.load_bars(qe.load_qe(str(cfg)))
                bound = None
            except ValueError as e:
                bound = str(e)
        return cli, bound

    def test_both_refuse_a_loss_over_half(self):
        cli, bound = self.run_both(20)
        self.assertNotEqual(cli.returncode, 0)
        self.assertIsNotNone(bound, "qe_run refused this universe and load_bars accepted it")
        # Same engine function, so the same sentence after the context.
        tail = bound.split(": ", 1)[1]
        self.assertIn(tail, cli.stderr + cli.stdout)

    def test_both_accept_a_loss_under_half(self):
        cli, bound = self.run_both(45)
        self.assertEqual(cli.returncode, 0, cli.stderr[-2000:])
        self.assertIsNone(bound)

    def test_both_refuse_a_dropped_bar_on_a_predict_position_leg(self):
        cli, bound = self.run_both(scored="a")
        self.assertNotEqual(cli.returncode, 0)
        self.assertIsNotNone(bound, "qe_run refused this predict_position leg and load_bars accepted it")
        self.assertIn("predict_position scores 'a'", bound)
        self.assertIn("dropped 1 of its 60 bar(s)", bound)
        tail = bound.split(": ", 1)[1]
        self.assertIn(tail, cli.stderr + cli.stdout)

    def test_both_accept_a_predict_position_leg_that_loses_no_bar(self):
        cli, bound = self.run_both(scored="b")
        self.assertEqual(cli.returncode, 0, cli.stderr[-2000:])
        self.assertIsNone(bound)


if __name__ == "__main__":
    unittest.main(verbosity=2)
