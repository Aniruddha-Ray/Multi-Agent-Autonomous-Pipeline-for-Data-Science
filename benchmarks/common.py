"""Shared config, environment and data loading. Import before anything in src/."""
import json, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS, DATA, TMP = HERE / "results", HERE / "data", HERE / "tmp"
CONFIG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
PG = {"USER": "bench", "PASSWORD": "bench", "HOST": "127.0.0.1", "PORT": "55432"}
SCHEMA_AGENT = {"PlannerDecision": "planner", "EDAObservations": "eda", "FeatureEngineeringDecision": "feature_engineering",
                "ModelRecommendation": "model_recommendation", "CriticReview": "critic"}


def setup_env(db="bench", threads=None, artifacts=None):
    """The app's .env is never read; the database is always the benchmark's own."""
    os.environ.pop("GROQ_API_KEY", None)
    os.environ.update({f"POSTGRES_{k}": v for k, v in PG.items()}, POSTGRES_DB=db, MPLBACKEND="Agg", LOG_LEVEL="WARNING")
    art = Path(artifacts or TMP / "shared"); art.mkdir(parents=True, exist_ok=True)
    os.environ.update(ARTIFACT_DIRECTORY=str(art), UPLOAD_DIRECTORY=str(art))
    if threads:
        os.environ.update({k: str(threads) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "LOKY_MAX_CPU_COUNT")})
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))


def patch_cfg(**overrides):
    """Replace the global CFG before any other src module does `from settings import CFG`."""
    from dataclasses import replace
    early = [m for m in sys.modules if m.startswith("src.") and not m.startswith("src.config")]
    assert not early, f"src modules imported before CFG was patched: {early}"
    from src.config import settings
    settings.CFG = replace(settings.CFG, **overrides)
    return settings.CFG


def assert_cfg(cfg):
    """Every loaded src module must hold the patched CFG object itself."""
    users = [n for n, m in list(sys.modules.items()) if n.startswith("src.") and hasattr(m, "CFG")]
    wrong = [n for n in users if sys.modules[n].CFG is not cfg]
    assert not wrong, f"stale CFG in {wrong}"
    need = {"src.agents.training", "src.agents.critic", "src.agents.explainability", "src.agents.dataset_analyzer", "src.core.metadata", "src.graph.build"}
    assert need <= set(users), f"CFG not checked in {need - set(users)}"
    return sorted(users)


def load_dataset(spec):
    """Returns (features, target). Categories become plain strings, as pandas reads them from a CSV."""
    import numpy as np, pandas as pd
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split
    path = DATA / f"{spec['id']}_{CONFIG['row_cap']}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    from sklearn.datasets import fetch_openml
    b = fetch_openml(data_id=spec["id"], as_frame=True, parser="auto", data_home=str(DATA / "openml"))
    X, y = b.data.copy(), b.target
    keep = y.notna(); X, y = X[keep], y[keep]
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c]):
            X[c] = X[c].astype(float)
        else:
            X[c] = X[c].astype(object).where(X[c].notna(), np.nan).map(lambda v: v if isinstance(v, float) else str(v))
    clf = spec["task"] == "classification"
    y = pd.Series(LabelEncoder().fit_transform(y.astype(str)) if clf else y.astype(float).values, index=X.index, name="target")
    if len(X) > CONFIG["row_cap"]:
        X, _, y, _ = train_test_split(X, y, train_size=CONFIG["row_cap"], random_state=CONFIG["subsample_seed"], stratify=y if clf else None)
    assert "target" not in X.columns and X.shape[1] + 1 <= CONFIG["max_columns"], (spec, X.shape)
    out = (X.reset_index(drop=True), y.reset_index(drop=True))
    DATA.mkdir(exist_ok=True); pd.to_pickle(out, path)
    return out


def split(X, y, task, seed):
    from sklearn.model_selection import train_test_split
    return train_test_split(X, y, test_size=CONFIG["holdout"], random_state=seed, stratify=y if task == "classification" else None)


def git_state():
    run = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, encoding="utf-8").stdout
    import hashlib
    diff = run("diff", "HEAD", "--", "src")
    return {"commit": run("rev-parse", "HEAD").strip(), "src_uncommitted_diff_sha": hashlib.sha1(diff.encode()).hexdigest()[:12] if diff else None}


def src_patch():
    return subprocess.run(["git", "diff", "HEAD", "--", "src"], cwd=ROOT, capture_output=True).stdout


def append(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=str) + "\n")


def read_jsonl(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []
