"""One benchmark run in its own process: python -m benchmarks.worker --system A --dataset 29 --seed 0 --out f.json"""
import argparse, json, os, shutil, time, traceback
from benchmarks.common import *


def simple_preprocessor(X):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    num = X.select_dtypes("number").columns.tolist(); cat = [c for c in X.columns if c not in num]
    return ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
                              ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=20)), cat)])


def score(model, X, y, task):
    from sklearn.metrics import f1_score, r2_score
    p = model.predict(X); p = p.ravel() if hasattr(p, "ravel") else p
    return float(f1_score(y, p, average="weighted", zero_division=0) if task == "classification" else r2_score(y, p))


class Recorder:
    """Wraps the compiled graph so the real run_pipeline() runs unchanged while each critic pass is captured."""
    def __init__(self, graph): self.graph, self.passes = graph, []
    def invoke(self, state, config=None):
        final = None
        for mode, chunk in self.graph.stream(state, config=config, stream_mode=["updates", "values"]):
            if mode == "values": final = chunk
            elif "critic_agent" in chunk:
                s = chunk["critic_agent"]; m = s["models"]; best = m["best_model_name"]
                self.passes.append({"model": m["trained_pipelines"][best], "info": {
                    "best_model": best, "candidates": list(m["candidates_evaluated"]), "trials": sum(t["n_trials"] for t in m["tuning_results"].values()),
                    "critic": s["critic"]["recommendation"], "critic_issues": list(s["critic"]["issues"]),
                    "features": {k: s["features"]["decision"][k] for k in ("imputation_strategy", "encoding_strategy", "scaling", "use_pca", "feature_selection_k", "handle_imbalance")}}})
        return final


def run_agents(a, cfg, X, y, Xt, yt, task, row):
    import psycopg2
    import src.main as app
    from sklearn.base import clone
    from benchmarks.claude_client import ClaudeCLIClient
    from dataclasses import replace
    row["cfg_checked_in"] = assert_cfg(cfg)
    deps = app.build_dependencies(replace(cfg, use_mock_llm=True))      # database, FAISS, embeddings
    row["memory_rows_at_start"] = deps["structured"].count(); assert row["memory_rows_at_start"] == 0
    llm = None                                                         # B keeps the pipeline's own rule-based mock client
    if a.system == "A": llm = deps["llm_client"] = ClaudeCLIClient({"run": a.key, "attempt": a.attempt}, Path(a.calls), a.wait_file)
    rec, build = [], app.build_pipeline_graph
    app.build_pipeline_graph = lambda **k: rec.append(Recorder(build(**k))) or rec[0]
    t = time.perf_counter()
    try:
        app.run_end_to_end(X.assign(target=y), a.key, cfg, deps, target_column="target", problem_type=task)
    finally:
        row.update(pipeline_s=time.perf_counter() - t, limit_wait_s=llm.waited if llm else 0.0, iterations=len(rec[0].passes) if rec else 0)
    row["fit_predict_s"] = row["pipeline_s"] - row["limit_wait_s"] + sum(r["latency_s"] for r in (llm.records if llm else []) if r["replayed"])
    # The hold-out is touched only here, after the pipeline has finished.
    P = rec[0].passes
    for p in P: p["info"]["holdout_score"] = score(p["model"], Xt, yt, task)
    row.update(passes=[p["info"] for p in P], score=P[-1]["info"]["holdout_score"], score_first=P[0]["info"]["holdout_score"],
               trials=sum(p["info"]["trials"] for p in P), best_model=P[-1]["info"]["best_model"],
               score_refit_on_all_dev=score(clone(P[-1]["model"]).fit(X, y), Xt, yt, task))
    deps["structured"].conn.close()


def run_lgbm(a, cfg, X, y, Xt, yt, task, row):
    import lightgbm as lgb
    from sklearn.pipeline import make_pipeline
    cls = lgb.LGBMClassifier if task == "classification" else lgb.LGBMRegressor
    t = time.perf_counter(); m = make_pipeline(simple_preprocessor(X), cls(random_state=a.seed, verbose=-1)).fit(X, y)
    row.update(fit_predict_s=time.perf_counter() - t, score=score(m, Xt, yt, task), trials=0, best_model="LightGBM")


class Prefixed:
    """Keeps each model's hyperparameters separate inside one joint study, reusing the pipeline's own search ranges."""
    def __init__(self, trial, model): self.t, self.m = trial, model
    def __getattr__(self, name): return lambda key, *a, **k: getattr(self.t, name)(f"{self.m}__{key}", *a, **k)


def run_optuna(a, cfg, X, y, Xt, yt, task, row):
    import optuna
    from sklearn.pipeline import make_pipeline
    from src.agents import training as T
    from src.agents.model_recommendation import CLASSIFICATION_MODELS, REGRESSION_MODELS
    pool = CLASSIFICATION_MODELS if task == "classification" else REGRESSION_MODELS
    def build(trial):
        name = trial.suggest_categorical("model", pool)
        return name, make_pipeline(simple_preprocessor(X), T.build_estimator(name, task, T._suggest_hyperparams(Prefixed(trial, name), name)))
    def objective(trial):
        _, m = build(trial)
        try: return T.cross_val_primary_score(m, X, y, task, cfg)
        except Exception as e: raise optuna.TrialPruned(str(e))
    t = time.perf_counter()
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg.random_state))
    study.optimize(objective, n_trials=a.trials)
    name, m = build(optuna.trial.FixedTrial(study.best_params)); m.fit(X, y)
    row.update(fit_predict_s=time.perf_counter() - t, score=score(m, Xt, yt, task), trials=len(study.trials), best_model=name, cv_score=study.best_value)


def main():
    p = argparse.ArgumentParser()
    for n in ("system", "key", "out", "calls", "db", "wait_file"): p.add_argument("--" + n)
    for n in ("dataset", "seed", "trials", "attempt"): p.add_argument("--" + n, type=int, default=0)
    a = p.parse_args()
    art = TMP / a.db
    setup_env(a.db, CONFIG["cpus_per_run"], art)
    cfg = patch_cfg(random_state=a.seed, **CONFIG["pipeline"])
    import logging, warnings; warnings.filterwarnings("ignore")
    import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)
    spec = next(d for d in CONFIG["debug"] + CONFIG["eval"] if d["id"] == a.dataset)
    row = {"status": "ok"}
    try:
        X, y = load_dataset(spec); X, Xt, y, yt = split(X, y, spec["task"], a.seed)
        row.update(n_dev=len(X), n_holdout=len(Xt), n_features=X.shape[1])
        X, Xt, y, yt = (d.reset_index(drop=True) for d in (X, Xt, y, yt))
        {"A": run_agents, "B": run_agents, "C": run_lgbm, "D": run_optuna}[a.system](a, cfg, X, y, Xt, yt, spec["task"], row)
    except BaseException as e:
        row.update(status="postponed" if type(e).__name__ in ("CallCapReached", "BenchmarkStopped") else "failed", error=f"{type(e).__name__}: {str(e)[:800]}", trace=traceback.format_exc()[-1500:])
    Path(a.out).write_text(json.dumps(row, default=float), encoding="utf-8")
    shutil.rmtree(art, ignore_errors=True)
    os._exit(0)


if __name__ == "__main__":
    main()
