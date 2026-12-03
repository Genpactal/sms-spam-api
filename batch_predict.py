"""SQLite batch inference: run once, or schedule a run every five minutes."""

import argparse
from contextlib import closing, contextmanager
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sched
import sqlite3

import joblib


ROOT = Path(__file__).resolve().parent
DB_PATH = Path(os.getenv("BATCH_DB_PATH", str(ROOT / "batch.db")))
MODEL_PATH = ROOT / "model.joblib"
DEMO_MESSAGES = [
    "Are we still meeting at six?",
    "URGENT! You have won a FREE prize! Call now to claim your cash reward!",
]


@contextmanager
def database(path=DB_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=30)) as db:
        db.execute("PRAGMA foreign_keys = ON")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS input_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                message TEXT NOT NULL CHECK (length(trim(message)) > 0)
            );
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY REFERENCES input_data(id),
                prediction TEXT NOT NULL CHECK (prediction IN ('spam', 'not_spam')),
                prediction_timestamp TEXT NOT NULL
            );
        """)
        with db:
            yield db


def add_messages(messages, db_path=DB_PATH, seed_demo=False):
    messages = [message.strip() for message in messages]
    if any(not message for message in messages):
        raise ValueError("Messages must not be empty.")
    with database(db_path) as db:
        db.execute("BEGIN IMMEDIATE")
        if seed_demo and not db.execute("SELECT 1 FROM input_data LIMIT 1").fetchone():
            messages = DEMO_MESSAGES + messages
        ids = [db.execute("INSERT INTO input_data (message) VALUES (?)", (m,)).lastrowid
               for m in messages]
    logging.info("Queued %s message(s)", len(messages))
    return ids


def run_batch(db_path=DB_PATH):
    with database(db_path) as db:
        # Serialize batch writers; commit all results together or roll them back.
        db.execute("BEGIN IMMEDIATE")
        rows = db.execute("""
            SELECT i.id, i.message FROM input_data AS i
            LEFT JOIN predictions AS p ON p.id = i.id
            WHERE p.id IS NULL ORDER BY i.id
        """).fetchall()
        if not rows:
            logging.info("No pending messages")
            return 0
        model = joblib.load(MODEL_PATH)
        labels = model.predict([message for _, message in rows])
        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        db.executemany(
            "INSERT INTO predictions (id, prediction, prediction_timestamp) VALUES (?, ?, ?)",
            [(row[0], str(label), timestamp) for row, label in zip(rows, labels, strict=True)],
        )
    logging.info("Saved %s prediction(s) at %s", len(rows), timestamp)
    return len(rows)


def get_results(db_path=DB_PATH):
    with database(db_path) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("""
            SELECT i.id, i.message, p.prediction, p.prediction_timestamp
            FROM input_data AS i LEFT JOIN predictions AS p ON p.id = i.id
            ORDER BY i.id
        """).fetchall()
    return [{**dict(row), "status": "pending" if row["prediction"] is None else "completed"}
            for row in rows]


def show_results(db_path=DB_PATH):
    print(json.dumps(get_results(db_path), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--add", action="append", default=[], metavar="MESSAGE", help="Queue a message without predicting; repeat for multiple messages")
    parser.add_argument("--seed-demo", action="store_true", help="Add sample messages only if input_data is empty")
    parser.add_argument("--show", action="store_true", help="Print inputs and predictions as JSON, then exit")
    parser.add_argument("--watch", action="store_true", help="Run now and keep running on a schedule")
    parser.add_argument("--interval", type=int, default=300, help="Seconds between completed runs (default: 300)")
    args = parser.parse_args()
    if args.interval <= 0 or any(not message.strip() for message in args.add):
        parser.error("Interval must be positive and messages must not be blank.")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.add or args.seed_demo:
        add_messages(args.add, seed_demo=args.seed_demo)
    if args.show:
        show_results()
    elif args.watch:
        scheduler = sched.scheduler()

        def scheduled_run():
            try:
                run_batch()
            except Exception:
                logging.exception("Batch failed; it will retry on the next scheduled run")
            scheduler.enter(args.interval, 1, scheduled_run)

        logging.info("Batch worker started; interval %s seconds", args.interval)
        try:
            scheduled_run()
            scheduler.run()
        except KeyboardInterrupt:
            logging.info("Batch worker stopped")
    elif not args.add:
        run_batch()


if __name__ == "__main__":
    main()
