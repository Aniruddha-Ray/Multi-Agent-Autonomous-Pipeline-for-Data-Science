"""Central configuration for the Adaptive Multi-Agent Autonomous Data
Science Pipeline.

Extracted verbatim from Notebook Cell 2 ("CELL 2 — CONFIG"). The ``Config``
dataclass's fields and defaults are unchanged from the notebook. The
module-level ``CFG`` singleton and the ``os.makedirs(...)`` call are
preserved as import-time side effects, matching the notebook exactly,
because downstream code (data loading, memory initialization, artifact
writers) depends on ``CFG.artifacts_dir`` already existing.

NOT reproduced here: the notebook's interactive
``print("Config loaded:") ...`` diagnostic loop. That was Jupyter smoke-test
output with no data or control-flow consumers elsewhere in the notebook —
see Stage E1 analysis for the explicit decision not to carry it over.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _dsn_quote(value: str) -> str:
    """Quote a value for a libpq key=value DSN, so passwords containing
    spaces, quotes or backslashes don't break the connection string."""
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _build_postgres_dsn() -> str:
    # Missing variables become empty values instead of a KeyError at import
    # time, so the API's startup check can report exactly which ones are missing.
    parts = {
        "dbname": "POSTGRES_DB", "user": "POSTGRES_USER", "password": "POSTGRES_PASSWORD",
        "host": "POSTGRES_HOST", "port": "POSTGRES_PORT",
    }
    return " ".join(f"{k}={_dsn_quote(os.environ.get(env, ''))}" for k, env in parts.items())


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACTS_DIR = str(PROJECT_ROOT / "artifacts")


@dataclass(frozen=True)
class Config:
    """Central configuration for the adaptive multi-agent pipeline.
    ...(see docstring for full field descriptions)...
    """
    random_state: int = 42
    test_size: float = 0.2
    cv_folds: int = 5
    n_optuna_trials: int = 20
    max_graph_iterations: int = 5
    high_cardinality_threshold: int = 15
    imbalance_ratio_threshold: float = 1.5
    pca_variance_threshold: float = 0.95
    overfit_gap_threshold: float = 0.12
    use_mock_llm: bool = True
    # Groq retires models over time; set GROQ_MODEL to switch without a code change.
    llm_model: str = os.environ.get("GROQ_MODEL") or "openai/gpt-oss-120b"
    database_path: str = "pipeline_memory.db"
    faiss_dim: int = 32
    uploads_dir: str = "upload_Train_Test_data"
    artifacts_dir: str = "artifacts"
    embedding_provider: str = "local"          # "local" | "openai" | "voyageai" | "gemini"
    memory_retrieval_top_k: int = 5
    memory_min_similarity: float = 0.0         # 0.0 = no threshold filtering
    memory_backend: str = "postgres"       
    postgres_dsn: str = field(default_factory=_build_postgres_dsn)
    environment: str = "development"
    debug: bool = True


CFG = Config()
ROOT_DIR = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = os.environ.get("ARTIFACT_DIRECTORY") or str(ROOT_DIR / CFG.artifacts_dir)
UPLOADS_DIR = os.environ.get("UPLOAD_DIRECTORY") or str(ROOT_DIR / CFG.uploads_dir)
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
os.makedirs(UPLOADS_DIR, exist_ok=True)
ENVIRONMENT = os.environ.get("ENVIRONMENT", "development")
DEBUG = ENVIRONMENT != "production"

CFG = Config(artifacts_dir=ARTIFACTS_DIR, uploads_dir=UPLOADS_DIR, environment=ENVIRONMENT, debug=DEBUG)