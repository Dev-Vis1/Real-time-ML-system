import sys
import unittest
from pathlib import Path

from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from serving.app import app  # noqa: E402


class ServingSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_liveness_endpoint(self) -> None:
        resp = self.client.get("/health/live")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["status"], "alive")

    def test_predict_smoke(self) -> None:
        payload = {
            "user_id": "U00001",
            "merchant_id": "M00001",
            "amount": 120.0,
            "merchant_category": "grocery",
            "country": "US",
            "timestamp": "2026-06-27T10:30:00Z",
        }
        resp = self.client.post("/predict", json=payload)
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertIn("score", body)
        self.assertIn("label", body)
        self.assertIn(body["model_source"], {"mlflow", "heuristic"})

    def test_ui_page_served(self) -> None:
        resp = self.client.get("/ui")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("text/html", resp.headers.get("content-type", ""))
        self.assertIn("Transaction Fraud Detector", resp.text)


if __name__ == "__main__":
    unittest.main()
