from __future__ import annotations
from pathlib import Path
from io import BytesIO
import hashlib
import joblib


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_fingerprint(path: str | Path) -> str:
    """Stable SHA-256 fingerprint of a persisted model artifact."""
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def model_fingerprint(model) -> str:
    """Stable fingerprint of fitted estimator state when no artifact file exists.

    The paper-facing Bike benchmark uses :func:`file_fingerprint` on the cached
    ``.joblib`` artifact, which remains unchanged across explainer pairs and
    prediction calls. This in-memory fallback is used by validation/tests.
    """
    buffer = BytesIO()
    joblib.dump(model, buffer, compress=0)
    return _sha256_bytes(buffer.getvalue())


def save_model(model, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: str | Path):
    return joblib.load(path)
