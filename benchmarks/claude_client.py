"""LLMClient replacement that gets every answer from `claude -p` on the user's Claude login. It has no mock fallback."""
import hashlib, json, os, re, shutil, subprocess, tempfile, time
from benchmarks.common import CONFIG, RESULTS, SCHEMA_AGENT, append, read_jsonl

LLM = CONFIG["llm"]
LEDGER = RESULTS / "claude_calls.jsonl"      # one line per CLI call, written before it starts: this enforces the cap
ANSWERS = RESULTS / "claude_answers.jsonl"   # valid answers, replayed if an interrupted run is restarted


class CallCapReached(RuntimeError): """Hard cap on Claude calls: the run is postponed, not failed."""
class BenchmarkStopped(RuntimeError): """Paid usage or a different model showed up: stop, and do not blame the run."""
class InvalidAnswer(RuntimeError): """No schema-valid answer after all retries: the run fails."""


def calls_used(prefix=""): return sum(r["run"].startswith(prefix) for r in read_jsonl(LEDGER))


def cap_hit(run):
    if calls_used() >= LLM["max_calls"]: return f"{LLM['max_calls']} Claude calls used"
    if run.startswith("debug-") and calls_used("debug-") >= LLM["max_calls_debug"]: return f"{LLM['max_calls_debug']} debugging calls used"


def clean_env():
    """Drop every ANTHROPIC_*/CLAUDE* variable, so the CLI uses the stored login and never an API key."""
    env = {k: v for k, v in os.environ.items() if not re.match(r"(?i)(ANTHROPIC|CLAUDE|GROQ|POSTGRES)", k)}
    assert not any(k.upper() == "ANTHROPIC_API_KEY" for k in env)
    return env


def check_login():
    s = json.loads(subprocess.run([shutil.which("claude"), "auth", "status"], capture_output=True, text=True, encoding="utf-8", env=clean_env(), timeout=60).stdout)
    assert s.get("loggedIn") and s.get("authMethod") == "claude.ai", "claude is not signed in with a Claude subscription; run `claude auth login`"
    return {"plan": s.get("subscriptionType"), "login_expires": s.get("loginExpiresAt")}


def ask(schema, system_prompt, user_prompt):
    """One CLI call from an empty folder, without tools, settings, plugins, MCP servers or CLAUDE.md."""
    cmd = [shutil.which("claude"), "-p", "--model", LLM["model"], "--output-format", "stream-json", "--verbose",
           "--json-schema", json.dumps(schema.model_json_schema()), "--system-prompt", system_prompt, "--tools", "", "--safe-mode",
           "--setting-sources", "", "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence", "--permission-prompts", "none"]
    cwd = tempfile.mkdtemp(prefix="bench_claude_"); t = time.perf_counter()
    try:
        p = subprocess.run(cmd, input=user_prompt, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=cwd, env=clean_env(), timeout=LLM["call_timeout_s"])
        out, err = p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        out, err = "", f"no answer within {LLM['call_timeout_s']} s"
    finally:
        shutil.rmtree(cwd, ignore_errors=True)
    ev = []
    for line in out.splitlines():
        try: ev.append(json.loads(line))
        except ValueError: pass
    res = next((e for e in reversed(ev) if e.get("type") == "result"), {})
    init = next((e for e in ev if e.get("subtype") == "init"), {})
    lim = next((e.get("rate_limit_info") or {} for e in reversed(ev) if e.get("type") == "rate_limit_event"), {})
    u = res.get("usage") or {}
    text = str(res.get("result") or "") + " " + " ".join(map(str, res.get("errors") or [])) + " " + err
    info = {"latency_s": round(time.perf_counter() - t, 2), "tokens_in": u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0) + u.get("cache_read_input_tokens", 0),
            "tokens_cached": u.get("cache_read_input_tokens", 0), "tokens_out": u.get("output_tokens", 0), "cost_usd_list": res.get("total_cost_usd", 0),
            "models_used": sorted((res.get("modelUsage") or {}).keys()), "api_messages": len({e["message"].get("id") for e in ev if e.get("type") == "assistant"}),
            "tools": init.get("tools"), "mcp_servers": len(init.get("mcp_servers") or []), "api_key_source": init.get("apiKeySource"), "cli_version": init.get("claude_code_version"),
            "limit_status": lim.get("status"), "limit_type": lim.get("rateLimitType"), "limit_resets_at": lim.get("resetsAt"), "extra_usage": lim.get("isUsingOverage")}
    limited = lim.get("status") == "rejected" or (bool(res.get("is_error")) and re.search(r"(usage|session|weekly|hit your|5-hour).{0,30}limit|limit reached", text, re.I))
    return res, info, text.strip()[:600], bool(limited)


class ClaudeCLIClient:
    _real_llm_available = True

    def __init__(self, tag, log_path, wait_file=None):
        self.tag, self.log_path, self.wait_file = tag, log_path, wait_file
        self.waited, self.n, self.records = 0.0, 0, []
        self.saved = {(a["run"], a["n"], a["prompt_sha"]): a for a in read_jsonl(ANSWERS)}

    def _pause(self, resets_at):
        until = max(float(resets_at or 0) + 60, time.time() + (60 if resets_at else 1800))
        print(f"Claude usage limit reached; paused until {time.strftime('%a %H:%M', time.localtime(until))}", flush=True)
        self.waited += until - time.time()
        if self.wait_file: open(self.wait_file, "w").write(str(self.waited))
        while time.time() < until: time.sleep(20)

    def structured_call(self, schema, system_prompt, user_prompt, mock_fn=None):
        self.n += 1; agent = SCHEMA_AGENT[schema.__name__]
        sha = hashlib.sha1(json.dumps([LLM["model"], schema.model_json_schema(), system_prompt, user_prompt]).encode()).hexdigest()[:16]
        hit = self.saved.get((self.tag["run"], self.n, sha))
        if hit: return self._done(dict(hit["rec"], attempt=self.tag["attempt"], replayed=True), schema.model_validate(hit["answer"]))
        rec = {"t": time.time(), **self.tag, "n": self.n, "agent": agent, "model": LLM["model"], "cli_calls": 0, "rejected_answers": 0, "errors": [], "ok": False, "fallback": False, "replayed": False,
               "tokens_in": 0, "tokens_out": 0, "tokens_cached": 0, "cost_usd_list": 0.0, "latency_s": 0.0, "api_messages": 0}
        tries = 0
        while tries <= LLM["max_retries"]:
            if why := cap_hit(self.tag["run"]):
                append(self.log_path, dict(rec, postponed=True)); raise CallCapReached(why)
            append(LEDGER, {"t": time.time(), "run": self.tag["run"], "agent": agent}); rec["cli_calls"] += 1
            res, info, text, limited = ask(schema, system_prompt, user_prompt)
            for k in ("tokens_in", "tokens_out", "tokens_cached", "cost_usd_list", "latency_s", "api_messages"): rec[k] += info[k] or 0
            rec["last_call"] = info
            if limited: self._pause(info["limit_resets_at"]); continue        # not counted as an invalid answer
            if info["extra_usage"]: append(self.log_path, dict(rec, postponed=True)); raise BenchmarkStopped("Claude reports paid extra usage is in use")
            if any(not m.startswith(LLM["model"]) for m in info["models_used"]): append(self.log_path, dict(rec, postponed=True)); raise BenchmarkStopped(f"unexpected model {info['models_used']}")
            tries += 1
            try:
                if res.get("is_error") or not res: raise ValueError("CLI error: " + text)
                out = res.get("structured_output"); parsed = schema.model_validate(out if out is not None else json.loads(res["result"]))
                rec["ok"] = True
                append(ANSWERS, {"run": self.tag["run"], "n": self.n, "prompt_sha": sha, "answer": parsed.model_dump(), "rec": rec})
                return self._done(rec, parsed)
            except Exception as e:
                rec["rejected_answers"] += 1; rec["errors"].append(f"{type(e).__name__}: {str(e)[:400]}")
        self._done(rec, None); raise InvalidAnswer(f"{agent}: {rec['errors'][-1]}")

    def _done(self, rec, parsed):
        self.records.append(rec); append(self.log_path, rec); return parsed
