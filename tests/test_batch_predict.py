from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import os
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from batch_predict import add_messages, database, run_batch


class BatchPredictionTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db = Path(self.temp.name) / "batch.db"

    def results(self):
        with database(self.db) as db:
            return db.execute("SELECT * FROM predictions ORDER BY id").fetchall()

    def test_predictions_timestamps_and_only_new_rows(self):
        add_messages([], self.db, seed_demo=True)
        self.assertEqual(run_batch(self.db), 2)
        original = self.results()
        self.assertEqual([r[1] for r in original], ["not_spam", "spam"])
        for row in original:
            self.assertEqual(datetime.fromisoformat(row[2]).tzinfo, timezone.utc)
        with patch("batch_predict.joblib.load", side_effect=AssertionError("No pending inputs")):
            self.assertEqual(run_batch(self.db), 0)
        add_messages([], self.db, seed_demo=True)
        self.assertEqual(run_batch(self.db), 0)
        add_messages(["I'll see you tomorrow."], self.db)
        self.assertEqual(run_batch(self.db), 1)
        self.assertEqual(self.results()[:2], original)

    def test_failed_write_rolls_back_entire_batch(self):
        add_messages([], self.db, seed_demo=True)
        with database(self.db) as db:
            db.execute("""CREATE TRIGGER reject_second BEFORE INSERT ON predictions
                WHEN NEW.id = 2 BEGIN SELECT RAISE(ABORT, 'test failure'); END""")
        with self.assertRaises(sqlite3.IntegrityError):
            run_batch(self.db)
        self.assertEqual(self.results(), [])
        with database(self.db) as db:
            db.execute("DROP TRIGGER reject_second")
        self.assertEqual(run_batch(self.db), 2)

    def test_overlapping_runs_do_not_duplicate_predictions(self):
        add_messages([], self.db, seed_demo=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            counts = list(pool.map(lambda _: run_batch(self.db), range(2)))
        self.assertEqual(sorted(counts), [0, 2])
        self.assertEqual(len(self.results()), 2)

    def test_blank_messages_rejected_without_inserting(self):
        with self.assertRaises(ValueError):
            add_messages(["hello", "   "], self.db)
        with database(self.db) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM input_data").fetchone()[0], 0)

    def test_scheduler_automatically_processes_later_inputs(self):
        add_messages(["Are we still meeting at six?"], self.db)
        process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve().parents[1] / "batch_predict.py"),
             "--watch", "--interval", "1"],
            env={**os.environ, "BATCH_DB_PATH": str(self.db)},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )

        def stop_worker():
            process.terminate()
            try:
                process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()

        self.addCleanup(stop_worker)

        def wait_for_count(expected):
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    self.fail(f"Scheduler exited: {process.communicate()[0]}")
                if len(self.results()) == expected:
                    return
                time.sleep(0.05)
            self.fail(f"Scheduler did not save {expected} predictions")

        wait_for_count(1)
        original = self.results()[0]
        add_messages(["URGENT! You have won a FREE prize! Call now to claim your cash reward!"], self.db)
        wait_for_count(2)
        self.assertEqual(self.results()[0], original)
        self.assertEqual(self.results()[1][1], "spam")


if __name__ == "__main__":
    unittest.main()
