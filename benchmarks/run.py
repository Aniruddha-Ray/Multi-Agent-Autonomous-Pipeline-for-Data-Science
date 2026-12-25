"""Runs a phase and writes one JSON line per finished run. Safe to stop and restart: finished runs are skipped.

python -m benchmarks.run debug [--systems BCD]     the debugging dataset
python -m benchmarks.run full  [--systems ABCD]    the evaluation datasets (needs the committed, frozen benchmark)
"""
import argparse, json, subprocess, sys, time
import psutil, psycopg2
from benchmarks.common import *
from benchmarks.claude_client import calls_used

T0 = time.time()
say = lambda *m: print(f"[{(time.time() - T0) / 60:6.1f}m]", *m, flush=True)


def admin(sql):
    c = psycopg2.connect(host=PG["HOST"], port=PG["PORT"], user=PG["USER"], password=PG["PASSWORD"], dbname="bench"); c.autocommit = True
    c.cursor().execute(sql); c.close()


def prepare():
    """Start the benchmark's Postgres, check the Claude login, and keep Windows awake while this process runs."""
    from benchmarks.claude_client import check_login
    if subprocess.run(["docker", "compose", "-f", str(HERE / "docker-compose.yml"), "up", "-d"], capture_output=True).returncode:
        sys.exit("Could not start the benchmark database. Is Docker Desktop running?")
    for _ in range(60):
        try: admin("SELECT 1"); break
        except psycopg2.OperationalError: time.sleep(1)
    else: sys.exit("Benchmark database did not become ready")
    if sys.platform == "win32":
        import ctypes; ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x1)
    say("Claude login:", check_login())


class Job:
    def __init__(self, phase, system, spec, seed, attempt, trials, cores):
        self.phase, self.system, self.spec, self.seed, self.attempt, self.trials = phase, system, spec, seed, attempt, trials
        self.key = f"{phase}-{system}-{spec['id']}-{seed}"; self.db = "bench_" + self.key.replace("-", "_").lower()
        self.out, self.wait_file, self.cores = TMP / f"{self.key}.json", TMP / f"{self.key}.wait", cores
        self.calls = RESULTS / f"{phase}_calls.jsonl"

    def start(self):
        TMP.mkdir(exist_ok=True)
        for f in (self.out, self.wait_file): f.unlink(missing_ok=True)
        if self.system in "AB": admin(f"DROP DATABASE IF EXISTS {self.db} WITH (FORCE)"); admin(f"CREATE DATABASE {self.db}")
        cmd = [sys.executable, "-W", "ignore", "-m", "benchmarks.worker"]
        for k, v in dict(system=self.system, key=self.key, out=self.out, calls=self.calls, db=self.db, wait_file=self.wait_file,
                         dataset=self.spec["id"], seed=self.seed, trials=self.trials, attempt=self.attempt).items(): cmd += ["--" + k, str(v)]
        self.log = open(TMP / f"{self.key}.log", "w", encoding="utf-8")
        self.t = time.time(); self.p = subprocess.Popen(cmd, cwd=ROOT, stdout=self.log, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        psutil.Process(self.p.pid).cpu_affinity(self.cores)
        say("start", self.key); return self

    def waited(self):
        try: return float(self.wait_file.read_text() or 0)
        except (OSError, ValueError): return 0.0

    def poll(self):
        """None while running, else the result row. The time limit excludes waiting for a Claude usage limit."""
        timed_out = time.time() - self.t - self.waited() > CONFIG["timeout_s"]
        if self.p.poll() is None and not timed_out: return None
        if self.p.poll() is None:
            for c in psutil.Process(self.p.pid).children(recursive=True): c.kill()
            self.p.kill(); self.p.wait()
        wall = time.time() - self.t; self.log.close()
        if self.system in "AB": admin(f"DROP DATABASE IF EXISTS {self.db} WITH (FORCE)")
        if self.out.exists(): r = json.loads(self.out.read_text(encoding="utf-8"))
        elif timed_out: r = {"status": "failed", "error": f"Timeout: over {CONFIG['timeout_s']} s of active time"}
        else: r = {"status": "failed", "error": f"Crash: process exited with code {self.p.returncode}"}
        calls = [c for c in read_jsonl(self.calls) if c["run"] == self.key and c["attempt"] == self.attempt] if self.system == "A" else []
        tot = lambda k: sum(c.get(k, 0) for c in calls)
        llm = dict(llm_calls=len(calls), llm_calls_ok=tot("ok"), cli_calls=tot("cli_calls"), api_messages=tot("api_messages"), rejected_answers=tot("rejected_answers"),
                   tokens_in=tot("tokens_in"), tokens_cached=tot("tokens_cached"), tokens_out=tot("tokens_out"), cost_usd_list=tot("cost_usd_list"),
                   fallbacks=tot("fallback"), llm_latency_s=round(tot("latency_s"), 2))
        model = {"A": CONFIG["llm"]["model"], "B": "mock"}.get(self.system)
        return {"key": self.key, "phase": self.phase, "system": self.system, **git_state(), "llm_model": model, "dataset_id": self.spec["id"], "dataset": self.spec["name"],
                "task": self.spec["task"], "seed": self.seed, "attempt": self.attempt, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "wall_s": round(wall, 1), **llm, **r}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("phase", choices=["debug", "full"]); ap.add_argument("--systems", default="ABCD")
    a = ap.parse_args()
    if a.phase == "full":                                              # frozen: committed benchmark, and src/ exactly as saved in src_state.patch
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "benchmarks", ":!benchmarks/results", ":!benchmarks/RESULTS.md"], cwd=ROOT, capture_output=True, text=True).stdout
        if dirty: sys.exit("Commit benchmarks/ first:\n" + dirty)
        if src_patch() != (HERE / "src_state.patch").read_bytes(): sys.exit("src/ is not in the frozen state (benchmarks/src_state.patch)")
    path, se = RESULTS / f"{a.phase}.jsonl", CONFIG["seed"]
    done = {r["key"]: r for r in read_jsonl(path)}
    specs = CONFIG["debug" if a.phase == "debug" else "eval"]
    prepare()
    for s in specs: load_dataset(s)                                    # download once, before anything runs in parallel
    key = lambda sy, d: f"{a.phase}-{sy}-{d['id']}-{se}"
    todo = [(sy, d) for sy in "ABCD" for d in specs if sy in a.systems and key(sy, d) not in done]
    say(f"{len(done)} finished, {len(todo)} to do; {calls_used()} of {CONFIG['llm']['max_calls']} Claude calls used")
    n = CONFIG["cpus_per_run"]; free = [list(range(i * n, i * n + n)) for i in range(max(1, min(3, (psutil.cpu_count() - 4) // n)))]
    need = 5 * CONFIG["pipeline"]["max_graph_iterations"]              # agent calls in one A run without retries
    running, halted = [], False
    while todo or running:
        for j in list(running):
            r = j.poll()
            if r is None: continue
            running.remove(j); free.append(j.cores)
            if r["status"] == "postponed":
                say("POSTPONED", j.key, r["error"]); halted = True; append(RESULTS / "postponed.jsonl", r); continue
            append(path, r); done[r["key"]] = r
            say(r["status"].upper(), r["key"], f"score={r.get('score', float('nan')):.4f}", f"passes={r.get('iterations', '-')}", f"time={r.get('fit_predict_s', 0):.0f}s", f"calls={r['cli_calls']}", f"tokens={r['tokens_in'] + r['tokens_out']}", r.get("error", "")[:200])
            if a.phase == "full": subprocess.run([sys.executable, "-m", "benchmarks.report"], cwd=ROOT)
        for job in list(todo):
            if not free: break
            (sy, d), trials = job, 0
            a_running = sum(j.system == "A" for j in running)
            if sy == "A":                                              # every running A run keeps its calls reserved
                if halted or calls_used() + need * (a_running + 1) > CONFIG["llm"]["max_calls"]: continue
            elif a_running or (not halted and any(s == "A" for s, _ in todo) and calls_used() + need <= CONFIG["llm"]["max_calls"]): continue   # A goes first
            if sy == "D":                                              # same number of trials that A used on this dataset
                ra = done.get(key("A", d))
                if ra is None: continue
                trials = ra.get("trials") or 3 * CONFIG["pipeline"]["n_optuna_trials"] * CONFIG["pipeline"]["max_graph_iterations"]
            todo.remove(job)
            att = 1 + max([c["attempt"] for c in read_jsonl(RESULTS / f"{a.phase}_calls.jsonl") if c["run"] == key(sy, d)], default=0)
            running.append(Job(a.phase, sy, d, se, att, trials, free.pop(0)).start())
        if todo and not running:
            say(f"STOPPED: {len(todo)} runs not done; {calls_used()} of {CONFIG['llm']['max_calls']} Claude calls used. Run the same command again to resume."); break
        time.sleep(1)
    else: say("all done")


if __name__ == "__main__":
    main()
