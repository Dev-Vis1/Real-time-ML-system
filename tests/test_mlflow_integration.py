import subprocess
import sys
import shutil
import tempfile
import time
import urllib.request
from pathlib import Path
import unittest

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression


def _wait_for_server(url: str, timeout_seconds: int = 60) -> None:
    deadline = time.time() + timeout_seconds
    last_error: Exception | None = None

    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2):
                return
        except Exception as exc:  # pragma: no cover - retry loop
            last_error = exc
            time.sleep(1)

    raise RuntimeError(f"MLflow server did not become ready at {url}") from last_error


class TestMlflowIntegration(unittest.TestCase):
    def test_mlflow_server_startup_and_registration(self) -> None:
        temp_dir = tempfile.mkdtemp()
        temp_path = Path(temp_dir)
        backend_store = temp_path / "mlflow.db"
        artifact_root = temp_path / "artifacts"
        artifact_root.mkdir(parents=True, exist_ok=True)

        port = 5055
        server_cmd = [
            sys.executable,
            "-m",
            "mlflow",
            "server",
            "--backend-store-uri",
            f"sqlite:///{backend_store.as_posix()}",
            "--default-artifact-root",
            artifact_root.as_uri(),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]

        proc = subprocess.Popen(
            server_cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            cwd=temp_dir,
            text=True,
        )
        try:
            _wait_for_server(f"http://127.0.0.1:{port}")

            tracking_uri = f"http://127.0.0.1:{port}"
            mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_experiment("integration-test")

            x, y = make_classification(
                n_samples=120,
                n_features=4,
                n_informative=3,
                n_redundant=0,
                random_state=42,
            )
            model = LogisticRegression(max_iter=200)
            model.fit(x, y)

            with mlflow.start_run(run_name="mlflow-registration-test"):
                mlflow.sklearn.log_model(
                    sk_model=model,
                    artifact_path="model",
                    registered_model_name="integration-demo-model",
                )

            client = MlflowClient(tracking_uri=tracking_uri)
            registered = client.get_registered_model("integration-demo-model")
            versions = client.search_model_versions("name='integration-demo-model'")

            self.assertEqual(registered.name, "integration-demo-model")
            self.assertGreaterEqual(len(versions), 1)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=20)
            time.sleep(1)
            shutil.rmtree(temp_dir, ignore_errors=True)
