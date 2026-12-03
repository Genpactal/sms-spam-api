import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import requests
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


class BatchInterfaceTests(unittest.TestCase):
    def test_streamlit_automatically_saves_for_scheduled_prediction(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        env = {**os.environ, "BATCH_DB_PATH": str(Path(temp.name) / "batch.db")}
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        base = f"http://127.0.0.1:{port}"

        def start_process(arguments):
            process = subprocess.Popen(
                [sys.executable, *arguments], cwd=ROOT, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )

            def stop_process():
                process.terminate()
                try:
                    process.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate()

            self.addCleanup(stop_process)
            return process

        def wait_for(condition):
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                try:
                    if condition():
                        return
                except requests.ConnectionError:
                    pass
                time.sleep(0.05)
            self.fail("Timed out waiting for the API or scheduled predictions")

        start_process(["-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", str(port)])
        wait_for(lambda: requests.get(base + "/", timeout=2).status_code == 200)
        with patch.dict(os.environ, {"API_URL": base}):
            app = AppTest.from_file(str(ROOT / "frontend.py")).run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.button), 1)
            app.button[0].click().run()
            self.assertEqual(app.warning[0].value, "Please enter a message.")
            self.assertEqual(requests.get(base + "/batch", timeout=2).json(), [])

            app.text_area[0].set_value("Are we still meeting at six?")
            app.button[0].click().run()
            self.assertEqual(app.success[0].value, "Not spam")
            self.assertFalse(app.exception)
            pending = requests.get(base + "/batch", timeout=2).json()
            self.assertEqual(len(pending), 1)
            self.assertEqual(pending[0]["status"], "pending")
            self.assertIsNone(pending[0]["prediction"])
            self.assertEqual(pending[0]["message"], "Are we still meeting at six?")
            app.run()
            self.assertEqual(len(requests.get(base + "/batch", timeout=2).json()), 1)

            app.text_area[0].set_value("URGENT! You have won a FREE prize! Call now to claim your cash reward!")
            app.button[0].click().run()
            self.assertEqual(app.error[0].value, "Spam")
            self.assertEqual(len(requests.get(base + "/batch", timeout=2).json()), 2)

            for endpoint in ["/predict", "/batch"]:
                invalid = requests.post(base + endpoint, json={"message": "  "}, timeout=2)
                self.assertEqual(invalid.status_code, 422)
            self.assertEqual(len(requests.get(base + "/batch", timeout=2).json()), 2)
            response = requests.post(base + "/batch", json={"message": "Are we still meeting at six?"}, timeout=2)
            self.assertEqual(response.status_code, 202)
            self.assertEqual(response.json(), {"id": 3, "status": "pending"})

            start_process(["batch_predict.py", "--watch", "--interval", "1"])
            wait_for(lambda: all(row["status"] == "completed" for row in requests.get(
                base + "/batch", timeout=2).json()))
            results = requests.get(base + "/batch", timeout=2).json()
            self.assertEqual([row["status"] for row in results], ["completed"] * 3)
            self.assertEqual([row["prediction"] for row in results], ["not_spam", "spam", "not_spam"])
            self.assertTrue(all(row["prediction_timestamp"] for row in results))


if __name__ == "__main__":
    unittest.main()
