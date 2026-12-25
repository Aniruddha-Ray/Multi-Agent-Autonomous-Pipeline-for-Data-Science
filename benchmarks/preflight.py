"""python -m benchmarks.preflight [cfg|llm]   Stops with an error if settings do not reach src or any agent call is not real."""
import sys, time
from benchmarks.common import *


def check_cfg():
    """Unusual settings, then proof from behaviour (not just attributes) that each part used them."""
    setup_env(artifacts=TMP / "cfgcheck")
    cfg = patch_cfg(random_state=123, cv_folds=3, n_optuna_trials=2, max_graph_iterations=2, test_size=0.25, overfit_gap_threshold=-9.0)
    import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)
    from dataclasses import replace
    from src.agents import training, critic
    from src.graph.build import build_pipeline_graph, run_pipeline
    from src.memory.embeddings import get_embedding_provider
    from src.memory.repository import MemoryRepository
    from src.memory.semantic_store import SemanticMemory
    from src.llm.client import LLMClient
    from benchmarks.worker import Recorder
    mods = assert_cfg(cfg)
    folds, real = [], training.StratifiedKFold
    training.StratifiedKFold = lambda **k: folds.append(k) or real(**k)
    class NoDb:                                  # memory is checked separately, in the real runs
        conn = None
        def run_startup_migrations(self): pass
        def all_runs(self): return []
        def count(self): return 0
        def add_run(self, *a, **k): return 1
    db, sem = NoDb(), SemanticMemory(cfg.faiss_dim)
    repo = MemoryRepository(db, sem, get_embedding_provider(cfg)); repo.set_quality = lambda *a, **k: None
    X, y = load_dataset(CONFIG["debug"][0]); X, y = X[:300], y[:300]
    g = Recorder(build_pipeline_graph(cfg=cfg, llm_client=LLMClient(replace(cfg, use_mock_llm=True)), memory_repository=repo, structured=db, semantic=sem))
    s = run_pipeline(X.assign(target=y), "cfgcheck", g, cfg, target_column="target", problem_type="classification")
    checks = {
        "training: 2 trials per model": all(t["n_trials"] == 2 for t in s["models"]["tuning_results"].values()),
        "training: 3 CV folds, seed 123": bool(folds) and all(k["n_splits"] == 3 and k["random_state"] == 123 for k in folds),
        "training: 25% internal test split": len(s["models"]["X_test"]) == 75,
        "critic: overfit threshold -9 flags every pass": s["critic"]["overfitting_detected"] is True,
        "graph routing: stops after 2 passes": len(g.passes) == 2,
    }
    print("CFG object shared by:", ", ".join(m[4:] for m in mods))
    for k, v in checks.items(): print("PASS" if v else "FAIL", k)
    if not all(checks.values()): sys.exit("CFG CHECK FAILED")


def check_llm():
    """One real call per agent, with that agent's own system prompt and a small hand-written input."""
    setup_env(); patch_cfg()
    from benchmarks.claude_client import ClaudeCLIClient, calls_used, check_login
    from src.models import agent_io as io
    import inspect, re
    from src.agents import critic, eda, feature_engineering as fe, model_recommendation as mr, planner
    print("login:", check_login())
    llm = ClaudeCLIClient({"run": f"preflight-{int(time.time())}", "attempt": 1}, RESULTS / "preflight_calls.jsonl")
    data = json.dumps({"n_rows": 200, "numerical_columns": ["hours", "sleep", "attendance"], "categorical_columns": [], "target": "passed", "problem_type": "classification",
                       "class_counts": {"1": 150, "0": 50}, "pct_missing": 0.0, "best_model": "LightGBM", "train_f1": 0.95, "best_model_metrics": {"f1": 0.93}})
    for schema, node in ((io.PlannerDecision, planner.planner_node), (io.EDAObservations, eda.eda_agent_node), (io.FeatureEngineeringDecision, fe.feature_engineering_node),
                         (io.ModelRecommendation, mr.model_recommendation_node), (io.CriticReview, critic.critic_agent_node)):
        system = eval(re.search(r"system_prompt = (\(.*?\n    \))", inspect.getsource(node), re.S).group(1))   # the string literal in src
        llm.structured_call(schema, system, data)
        r = llm.records[-1]; c = r["last_call"]
        print(f"REAL {r['agent']:21} {c['models_used']} in={r['tokens_in']} (cached {r['tokens_cached']}) out={r['tokens_out']} {r['latency_s']:.1f}s calls={r['cli_calls']} api_messages={r['api_messages']} tools={c['tools']} mcp={c['mcp_servers']} key={c['api_key_source']} limit={c['limit_status']}/{c['limit_type']} extra_usage={c['extra_usage']}", flush=True)
    print(f"Claude calls used so far: {calls_used()} of {CONFIG['llm']['max_calls']}; list-price value of these: ${sum(r['cost_usd_list'] for r in llm.records):.4f}")


if __name__ == "__main__":
    {"cfg": check_cfg, "llm": check_llm}[sys.argv[1]]()
