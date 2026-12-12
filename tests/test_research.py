"""`qe.research` against the real CLIs, built from the pinned submodule.

Each run copies the engine's own fixtures into a temporary directory and
runs there, because the fixtures name their data relative to the working
directory and a run must not write into the submodule.

The provenance tests change one input at a time and assert that the
field recording it moves and the others do not. A field that equals the
right constant on one run proves only that it was written once.

The CLIs come from `$QE_BIN_DIR`, default `build/qe_run/bin`, which
`tools/build-qe-run.sh` fills.
"""

import contextlib
import datetime
import hashlib
import os
import pathlib
import shutil
import sys
import tempfile
import unittest
import zoneinfo
from unittest import mock

import qe
import qe.research as research

REPO = pathlib.Path(__file__).resolve().parents[1]
ENGINE = REPO / "extern" / "quant-engine"
FIXTURES = ENGINE / "tests" / "fixtures"
BIN_DIR = pathlib.Path(os.environ.get("QE_BIN_DIR", REPO / "build" / "qe_run" / "bin"))
WF_CONFIG = "tests/fixtures/qe_run_walk_forward_baseline.qe"
WF_CONFIGURED_OUTPUT = "out/qe_run_walk_forward_baseline.json"
FACTOR_CONFIG = "tests/fixtures/qe_factor_smoke.qe"
# Real XNYS sessions 2025-09-15..2025-12-31, so the calendar places every bar.
SESSIONS_CONFIG = "tests/fixtures/qe_factor_export_v3.qe"
CALENDAR = "data/calendars/nyse_sessions_v1.json"
DAY_NS = 86_400 * 10**9

HAVE_CLIS = (BIN_DIR / "qe_run").is_file() and (BIN_DIR / "qe_factor").is_file()
SKIP_REASON = f"{BIN_DIR} has no qe_run + qe_factor; run tools/build-qe-run.sh"


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


@contextlib.contextmanager
def workdir():
    """A directory laid out like the engine repo, holding only fixtures."""
    with tempfile.TemporaryDirectory() as d:
        root = pathlib.Path(d)
        (root / "tests" / "fixtures").mkdir(parents=True)
        shutil.copytree(FIXTURES / "csv", root / "tests" / "fixtures" / "csv")
        for name in (WF_CONFIG, FACTOR_CONFIG, SESSIONS_CONFIG, "tests/fixtures/qe_run_smoke.qe"):
            shutil.copy(FIXTURES / pathlib.Path(name).name, root / name)
        (root / CALENDAR).parent.mkdir(parents=True)
        shutil.copy(ENGINE / CALENDAR, root / CALENDAR)
        yield root


def edit(path, old, new):
    text = path.read_text()
    assert text.count(old) == 1, f"{old!r} is not unique in {path}"
    path.write_text(text.replace(old, new))


def walk_forward(root, **kw):
    return research.run_walk_forward(
        WF_CONFIG, "out/wf/results.json", cwd=root, bin_dir=BIN_DIR, **kw
    )


def export(root, config=FACTOR_CONFIG, **kw):
    kw.setdefault("bin_dir", BIN_DIR)
    return research.export_feature_matrix(config, "out/matrix/train", cwd=root, **kw)


def tampered_qe_factor(root, edit):
    """A bin dir whose qe_factor is the real one, then `edit` run on the spec.

    `edit` is Python source acting on the parsed spec, bound to `spec`.
    """
    bin_dir = root / "tampered-bin"
    bin_dir.mkdir()
    script = bin_dir / "qe_factor"
    script.write_text(
        f"""#!{sys.executable} -I
import json, subprocess, sys
done = subprocess.run([{str(BIN_DIR / "qe_factor")!r}, *sys.argv[1:]])
if "--export-matrix" in sys.argv:
    path = sys.argv[sys.argv.index("--export-matrix") + 1] + ".spec.json"
    with open(path) as f:
        spec = json.load(f)
    {edit}
    with open(path, "w") as f:
        json.dump(spec, f)
sys.exit(done.returncode)
"""
    )
    script.chmod(0o755)
    return bin_dir


def et_clock(ns):
    t = datetime.datetime.fromtimestamp(ns / 1e9, zoneinfo.ZoneInfo("America/New_York"))
    return t.date(), t.strftime("%H:%M")


@unittest.skipUnless(HAVE_CLIS, SKIP_REASON)
class WalkForward(unittest.TestCase):
    def test_split_settings_are_the_configs(self):
        with workdir() as root:
            run = walk_forward(root)
        # train_window = "20d", test_window = "10d", step_window = "10d".
        self.assertEqual(run.split.train_ns, 20 * DAY_NS)
        self.assertEqual(run.split.test_ns, 10 * DAY_NS)
        self.assertEqual(run.split.step_ns, 10 * DAY_NS)
        self.assertEqual(run.split.purge_bars, 0)
        self.assertFalse(run.split.optimized)
        self.assertGreater(len(run.windows), 1)
        for w in run.windows:
            self.assertLess(w.train_end_ns, w.test_start_ns)

    def test_split_settings_and_config_hash_move_with_the_config(self):
        with workdir() as root:
            before = walk_forward(root)
            edit(root / WF_CONFIG, 'train_window = "20d"', 'train_window = "30d", purge_bars = 2')
            after = walk_forward(root)
            edited_sha = sha256(root / WF_CONFIG)
        self.assertEqual(after.split.train_ns, 30 * DAY_NS)
        self.assertEqual(after.split.purge_bars, 2)
        self.assertNotEqual(before.provenance.config.sha256, after.provenance.config.sha256)
        self.assertEqual(after.provenance.config.sha256, edited_sha)
        # Same data, so the data digests must not move.
        self.assertEqual(before.provenance.series, after.provenance.series)

    def test_data_digests_move_with_the_data(self):
        with workdir() as root:
            before = walk_forward(root)
            csv = root / "tests/fixtures/csv/short_60days.csv"
            edit(csv, "2020-02-29,124.74,125.24,124.44,124.94", "2020-02-29,124.74,125.24,124.44,124.95")
            after = walk_forward(root)
            edited_sha = sha256(csv)
        (b,), (a,) = before.provenance.series, after.provenance.series
        self.assertEqual((b.symbol, b.n_bars), (a.symbol, a.n_bars))
        self.assertNotEqual(b.sha256, a.sha256)
        (b_in,), (a_in,) = before.provenance.inputs, after.provenance.inputs
        self.assertEqual(a_in.locator, "tests/fixtures/csv/short_60days.csv")
        self.assertNotEqual(b_in.file_sha256, a_in.file_sha256)
        self.assertEqual(a_in.file_sha256, edited_sha)
        self.assertEqual(before.provenance.config.sha256, after.provenance.config.sha256)

    def test_the_engine_is_the_bindings(self):
        with workdir() as root:
            run = walk_forward(root)
        self.assertTrue(run.provenance.engine_verified)
        self.assertEqual(run.provenance.engine.commit, qe.engine_commit)
        self.assertEqual(run.provenance.engine.version, qe.engine_version)

    def test_a_different_bindings_commit_is_refused(self):
        other = "0" * 40
        with workdir() as root, mock.patch.object(qe, "engine_commit", other):
            with self.assertRaises(research.EngineMismatchError):
                walk_forward(root)
            run = walk_forward(root, allow_engine_mismatch=True)
        self.assertFalse(run.provenance.engine_verified)
        self.assertEqual(run.provenance.bindings_commit, other)
        # Still what the CLI reported, not what was expected.
        self.assertRegex(run.provenance.engine.commit, r"^[0-9a-f]{40}$")
        self.assertNotEqual(run.provenance.engine.commit, other)

    def test_a_different_engine_version_is_refused_before_running(self):
        with workdir() as root, mock.patch.object(qe, "engine_version", "0.0.1"):
            with self.assertRaises(research.EngineMismatchError):
                walk_forward(root)
            self.assertFalse((root / "out/wf/results.json").exists())
            self.assertFalse((root / WF_CONFIGURED_OUTPUT).exists())

    def test_artifacts_are_hashed_from_the_files(self):
        with workdir() as root:
            run = walk_forward(root)
            results = run.provenance.artifacts["results"]
            self.assertEqual(results.sha256, sha256(results.path))
        self.assertEqual(run.provenance.command[1], WF_CONFIG)
        self.assertEqual(run.provenance.cwd, root.resolve())

    def test_a_backtest_config_is_refused(self):
        with workdir() as root:
            with self.assertRaises(research.ProvenanceError):
                research.run_walk_forward(
                    "tests/fixtures/qe_run_smoke.qe", "out/bt.json", cwd=root, bin_dir=BIN_DIR
                )


@unittest.skipUnless(HAVE_CLIS, SKIP_REASON)
class FeatureExport(unittest.TestCase):
    def test_feature_order_is_the_configs(self):
        with workdir() as root:
            m = export(root, allow_engine_mismatch=True)
        self.assertEqual(m.feature_order, ("close_minus_sma5", "close_minus_sma10"))
        self.assertEqual(m.lookbacks, (5, 10))
        self.assertEqual(m.horizon, 1)  # the first of horizons = [1, 5]
        self.assertEqual(m.X.shape, (len(m.y), 2))
        self.assertGreater(len(m.y), 0)
        self.assertEqual(set(m.symbol), {"AAA", "BBB", "CCC", "DDD"})
        self.assertFalse(m.X.flags.writeable)

    def test_feature_order_moves_with_the_config(self):
        with workdir() as root:
            before = export(root, allow_engine_mismatch=True)
            cfg = root / FACTOR_CONFIG
            text = cfg.read_text()
            a = 'factor("close_minus_sma5",  expr = close - sma(close, 5)),'
            b = 'factor("close_minus_sma10", expr = close - sma(close, 10)),'
            cfg.write_text(text.replace(a, "@").replace(b, a).replace("@", b))
            after = export(root, allow_engine_mismatch=True)
        self.assertEqual(after.feature_order, ("close_minus_sma10", "close_minus_sma5"))
        # The same rows, with the columns swapped: each name kept its values.
        self.assertTrue((after.X[:, 0] == before.X[:, 1]).all())
        self.assertTrue((after.X[:, 1] == before.X[:, 0]).all())
        self.assertNotEqual(before.provenance.config.sha256, after.provenance.config.sha256)

    def test_y_is_the_forward_return_of_its_row(self):
        with workdir() as root:
            m = export(root, allow_engine_mismatch=True)
            rows = (root / "tests/fixtures/csv/factor_AAA.csv").read_text().splitlines()[1:]
        close = [float(r.split(",")[4]) for r in rows]
        aaa = [i for i, s in enumerate(m.symbol) if s == "AAA"]
        self.assertGreater(len(aaa), 10)
        for i in aaa:
            t = int(m.bar_index[i])
            self.assertAlmostEqual(m.y[i], close[t + 1] / close[t] - 1.0, places=12)

    def test_it_verifies_the_engine_or_refuses(self):
        """Without the override, a result always carries a verified engine.

        `qe_factor` up to v0.6.0 records no commit, so this refuses there;
        an engine that records one must match the bindings.
        """
        with workdir() as root:
            try:
                m = export(root)
            except research.EngineMismatchError:
                return
        self.assertTrue(m.provenance.engine_verified)
        self.assertEqual(m.provenance.engine.commit, qe.engine_commit)

    def test_artifacts_are_the_three_files(self):
        with workdir() as root:
            m = export(root, allow_engine_mismatch=True)
            arts = m.provenance.artifacts
            self.assertEqual(set(arts), {"csv", "spec", "report"})
            for art in arts.values():
                self.assertEqual(art.sha256, sha256(art.path))
        self.assertEqual(arts["csv"].path.name, "train.csv")

    def test_data_digests_move_with_the_data(self):
        """Needs a qe_factor that records provenance (after v0.6.0)."""
        with workdir() as root:
            before = export(root, allow_engine_mismatch=True)
            if not before.provenance.record:
                self.skipTest("this qe_factor records no provenance; it landed after v0.6.0")
            csv = root / "tests/fixtures/csv/factor_BBB.csv"
            lines = csv.read_text().splitlines(keepends=True)
            cells = lines[-1].split(",")
            cells[4] = str(float(cells[4]) + 0.01)
            lines[-1] = ",".join(cells)
            csv.write_text("".join(lines))
            after = export(root, allow_engine_mismatch=True)
        b = {s.symbol: s.sha256 for s in before.provenance.series}
        a = {s.symbol: s.sha256 for s in after.provenance.series}
        self.assertNotEqual(b["BBB"], a["BBB"])
        for sym in ("AAA", "CCC", "DDD"):
            self.assertEqual(b[sym], a[sym])
        locators = [i.locator for i in after.provenance.inputs]
        self.assertEqual(
            locators, [f"tests/fixtures/csv/factor_{s}.csv" for s in ("AAA", "BBB", "CCC", "DDD")]
        )

    def test_the_identity_and_time_columns_come_through(self):
        with workdir() as root:
            m = export(root, SESSIONS_CONFIG)
        self.assertIsNone(m.times_unmeasured_reason)
        self.assertEqual(
            set(m.security_id), {f"file:export_v3_{s}" for s in ("AAA", "BBB", "CCC", "DDD")}
        )
        for s, sid in zip(m.symbol, m.security_id):
            self.assertEqual(sid, f"file:export_v3_{s}")
        for a in (m.available_at_ns, m.label_t0_ns, m.label_t1_ns):
            self.assertEqual(a.dtype, "int64")
            self.assertFalse(a.flags.writeable)
        # Close-to-close: the label starts at the close the features were known at.
        self.assertTrue((m.label_t0_ns == m.available_at_ns).all())
        closes = set()
        for i in range(len(m.y)):
            bar_date = datetime.datetime.fromtimestamp(m.ts_ns[i] / 1e9, datetime.UTC).date()
            day, clock = et_clock(int(m.available_at_ns[i]))
            self.assertEqual(day, bar_date)
            closes.add((day.isoformat(), clock))
        self.assertIn(("2025-11-28", "13:00"), closes)  # a half day
        self.assertIn(("2025-11-26", "16:00"), closes)
        # The label ends at the close `horizon` bars later, in the same symbol.
        at = {(s, int(b)): int(t) for s, b, t in zip(m.symbol, m.bar_index, m.available_at_ns)}
        checked = 0
        for s, b, t1 in zip(m.symbol, m.bar_index, m.label_t1_ns):
            later = at.get((s, int(b) + m.horizon))
            if later is not None:
                self.assertEqual(int(t1), later)
                checked += 1
        self.assertGreater(checked, 100)

    def test_unplaceable_bars_leave_the_time_columns_missing_not_zero(self):
        # The smoke fixture is 60 calendar days from the 2020-01-01 holiday.
        with workdir() as root:
            m = export(root, allow_engine_mismatch=True)
        self.assertIsNone(m.available_at_ns)
        self.assertIsNone(m.label_t0_ns)
        self.assertIsNone(m.label_t1_ns)
        self.assertIn("2020-01-01", m.times_unmeasured_reason)
        self.assertEqual(m.security_id[0], f"file:factor_{m.symbol[0]}")

    def test_empty_time_cells_under_a_measured_spec_are_refused(self):
        with workdir() as root:
            bin_dir = tampered_qe_factor(root, 'spec["available_at"]["unmeasured_reason"] = None')
            with self.assertRaises(research.ProvenanceError):
                export(root, bin_dir=bin_dir, allow_engine_mismatch=True)

    def test_a_spec_version_it_does_not_read_is_refused(self):
        # 2 is what qe_factor up to engine v0.6.1 wrote: no identity or time columns.
        for version in (2, 4, None):
            with self.subTest(version=version), workdir() as root:
                bin_dir = tampered_qe_factor(root, f'spec["schema_version"] = {version!r}')
                with self.assertRaisesRegex(research.ProvenanceError, "schema_version"):
                    export(root, bin_dir=bin_dir, allow_engine_mismatch=True)


if __name__ == "__main__":
    unittest.main()
