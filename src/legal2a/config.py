"""Every setting and path in one place. Change one with an environment variable or a line in .env."""

import os
from pathlib import Path

from dotenv import load_dotenv

# shortcut: the default root assumes an editable install (pip install -e .); set LEGAL2A_ROOT for any other layout
ROOT = Path(os.environ.get("LEGAL2A_ROOT") or Path(__file__).resolve().parents[2])
load_dotenv(ROOT / ".env")


def _env(*names: str, default: str = "") -> str:
    """First of these environment variables that is set, else the default."""
    return next((os.environ[n] for n in names if os.environ.get(n)), default)


def _path(name: str, default: str) -> Path:
    return ROOT / _env(name, default=default)


# --- data and files ---
DATASET = _env("LEGAL2A_DATASET", default="getomni-ai/ocr-benchmark")
EMBEDDINGS_DIR = _path("LEGAL2A_EMBEDDINGS_DIR", "data/embeddings")
SCHEMAS_DIR = _path("LEGAL2A_SCHEMAS_DIR", "schemas")
OUTPUTS_DIR = _path("LEGAL2A_OUTPUTS_DIR", "outputs")
TEST_PAGES_DIR = _path("LEGAL2A_TEST_PAGES_DIR", "test_docs")
CLASSIFIER = OUTPUTS_DIR / "classifier.joblib"
PREDICTIONS = OUTPUTS_DIR / "predictions.csv"
EXTRACTION_TEST = OUTPUTS_DIR / "extraction_test.csv"
APP = ROOT / "app" / "streamlit_app.py"
RESULTS = _env("LEGAL2A_RESULTS", default="results.csv")  # batch output, relative to where you run it

# --- embeddings and classifier ---
SIGLIP_MODEL = "google/siglip-base-patch16-224"  # fixed: the cached vectors were made with this model
ANGLES = (0, 90, 180, 270)  # fixed: order of the rotations in siglip_rot4.npy
SEED = 42
C = float(_env("LEGAL2A_C", default="100"))
# below this confidence a person checks the page; it is saved inside classifier.joblib, so re-run classify after a change
THRESHOLD = float(_env("LEGAL2A_THRESHOLD", default="0.80"))

# --- review rule ---
EMPTY_BELOW = float(_env("LEGAL2A_EMPTY_BELOW", default="0.30"))  # share of filled fields
APP_MAX_WAIT = float(_env("LEGAL2A_APP_MAX_WAIT", default="60"))  # seconds the app waits on a rate limit

# --- language model (any OpenAI-compatible service; Groq by default) ---
LLM_API_KEY = _env("LLM_API_KEY", "GROQ_API_KEY", "XAI_API_KEY")
LLM_MODEL = _env("LLM_MODEL", "GROK_MODEL", default="qwen/qwen3.8-27b")
LLM_BASE_URL = _env("LLM_BASE_URL", "XAI_BASE_URL", default="https://api.groq.com/openai/v1")
LLM_MAX_TOKENS = int(_env("LLM_MAX_TOKENS", default="900"))

# --- schema building ---
SCHEMA_MIN_FREQ = float(_env("LEGAL2A_SCHEMA_MIN_FREQ", default="0.5"))
SCHEMA_MIN_FIELDS = int(_env("LEGAL2A_SCHEMA_MIN_FIELDS", default="20"))
SCHEMA_MAX_FIELDS = int(_env("LEGAL2A_SCHEMA_MAX_FIELDS", default="100"))
SCHEMA_FREE_BELOW = int(_env("LEGAL2A_SCHEMA_FREE_BELOW", default="5"))


class SetupError(RuntimeError):
    """Something the user has to set up is missing; the message says what to do."""


def require(path: Path, fix: str) -> Path:
    """Return the path if it exists, else say what to do about it."""
    if not path.exists():
        raise SetupError(f"{path} not found. {fix}")
    return path
