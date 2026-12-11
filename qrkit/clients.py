"""qrkit/clients.py: Qwen on the API and Claude, sharing one disk cache and one cost ledger.

Qwen bills per request, so every HTTP 200 is charged its listed price, even an empty one. Claude bills
per token. Before any paid call the guard checks the STOP file, the provider's total cap and the stage's
sub-cap (the `role`), against a worst-case estimate. Answers are cached by the request's content, so the
notebook replays every call at zero cost, and `set_cache_only(True)` makes any cache miss an error.
"""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import httpx

from . import config


class BudgetExceeded(RuntimeError):
    """A paid call would cross a cap or a stage sub-cap, so it was not sent."""


class Stopped(RuntimeError):
    """The STOP file exists, so the call was not sent."""


class CacheMiss(Stopped):
    """Cache-only mode is on and this request was never answered before."""


class QuotaExhausted(RuntimeError):
    """The account has no quota left for this model."""


class AccessDenied(RuntimeError):
    """The key is wrong, or not allowed to use this model."""


@dataclass
class Reply:
    ok: bool
    text: str
    tool_calls: list[dict]  # [{"id", "name", "arguments": dict, "raw": str}]
    model: str
    role: str
    latency_s: float  # the live call's latency, kept when the answer is replayed from the cache
    cached: bool
    cost: float  # credits for Qwen, USD for Claude; 0.0 when replayed
    attempts: int
    status: int | None
    stop_reason: str = ""
    error: str = ""
    usage: dict = field(default_factory=dict)
    reasoning: str = ""


def digest(*parts) -> str:
    """The cache key of a request: a hash of everything that defines it."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode("utf-8")).hexdigest()


class Store:
    """The answer cache and the cost ledger, in one sqlite file shared by every thread and process."""

    LEDGER_COLS = ("t", "provider", "model", "role", "run", "status", "cached", "cost", "latency_s",
                   "prompt_tokens", "completion_tokens", "cache_read_tokens", "attempts", "note")

    def __init__(self, path: Path = config.RUNS / "models.sqlite"):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False, timeout=60)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, provider TEXT, model TEXT,
                response TEXT, latency_s REAL, created TEXT);
            CREATE TABLE IF NOT EXISTS ledger (id INTEGER PRIMARY KEY AUTOINCREMENT, t REAL,
                provider TEXT, model TEXT, role TEXT, run TEXT, status INTEGER, cached INTEGER,
                cost REAL, latency_s REAL, prompt_tokens INTEGER, completion_tokens INTEGER,
                cache_read_tokens INTEGER, attempts INTEGER, note TEXT);
            """
        )
        self._db.commit()

    def get(self, key: str):
        with self._lock:
            row = self._db.execute("SELECT response, latency_s FROM cache WHERE key = ?", (key,)).fetchone()
        return (json.loads(row[0]), row[1]) if row else None

    def put(self, key: str, provider: str, model: str, response: dict, latency_s: float) -> dict:
        """Store an answer unless one is already stored, and return whichever answer the cache holds.

        Two processes can send the same request at the same moment and get different answers. The first
        one stored wins and both use it, so every run can later be replayed exactly as it happened.
        """
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock:
            self._db.execute("INSERT OR IGNORE INTO cache VALUES (?, ?, ?, ?, ?, ?)",
                             (key, provider, model, json.dumps(response), latency_s, now))
            self._db.commit()
            row = self._db.execute("SELECT response FROM cache WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0])

    def record(self, **row) -> None:
        vals = [time.time() if c == "t" else row.get(c) for c in self.LEDGER_COLS]
        with self._lock:
            self._db.execute(
                f"INSERT INTO ledger ({','.join(self.LEDGER_COLS)}) VALUES ({','.join('?' * len(vals))})", vals)
            self._db.commit()

    def spent(self, provider: str, role: str | None = None) -> float:
        q, args = "SELECT COALESCE(SUM(cost), 0) FROM ledger WHERE provider = ?", [provider]
        if role:
            q += " AND role = ?"
            args.append(role)
        with self._lock:
            return float(self._db.execute(q, args).fetchone()[0])

    def rows(self, since_id: int = 0) -> list[dict]:
        with self._lock:
            cur = self._db.execute("SELECT * FROM ledger WHERE id > ? ORDER BY id", (since_id,))
            names = [d[0] for d in cur.description]
            return [dict(zip(names, r)) for r in cur.fetchall()]


_CACHE_ONLY = False


def set_cache_only(on: bool) -> None:
    """Replay mode: every request must come from the cache, so a replay can never spend anything."""
    global _CACHE_ONLY
    _CACHE_ONLY = bool(on)


def guard(store: Store, provider: str, role: str, estimate: float) -> None:
    """Refuse a paid call when STOP exists, or when it would cross the total cap or the stage sub-cap."""
    if _CACHE_ONLY:
        raise CacheMiss(f"cache-only mode: a {provider} request for '{role}' is not in the cache")
    if config.STOP_FILE.exists():
        raise Stopped(f"{config.STOP_FILE.name} exists in the project root; move it aside to let calls through")
    total, subcaps = config.BUDGETS[provider]
    if role not in subcaps:
        raise BudgetExceeded(f"no sub-cap is set for {provider} stage '{role}'")
    if store.spent(provider) + estimate > total:
        raise BudgetExceeded(f"the {provider} cap of {total} would be crossed")
    if store.spent(provider, role) + estimate > subcaps[role]:
        raise BudgetExceeded(f"the {provider} sub-cap for '{role}' ({subcaps[role]}) would be crossed")


def _parse_arguments(raw: str) -> tuple[dict, str]:
    """Tool arguments arrive as a JSON string; tolerate a fence or an empty string."""
    s = (raw or "").strip()
    if not s:
        return {}, ""
    if s.startswith("```"):
        s = s.strip("`").removeprefix("json").strip()
    try:
        val = json.loads(s)
        return (val if isinstance(val, dict) else {"value": val}), ""
    except json.JSONDecodeError as exc:
        return {}, f"arguments are not valid JSON: {exc.msg}"


def classify_http(status: int, body: str) -> str:
    """What an HTTP error means for the next attempt."""
    low = body.lower()
    if status == 429 and any(w in low for w in ("insufficient", "balance", "quota exhausted", "quota exceeded")):
        return "quota"
    if status == 429:
        return "busy"
    if status in (401, 403):
        return "denied"
    if status in (400, 404, 413, 422):
        return "rejected"
    return "retry"


class QwenClient:
    """Streams chat completions from the Qwen endpoint, with a cap on calls in flight."""

    def __init__(self, store: Store, *, max_inflight: int = 8, transport: httpx.BaseTransport | None = None,
                 key: str | None = None):
        if key is None and transport is None:
            key = config.QWEN_KEY_FILE.read_text(encoding="utf-8").strip()  # read once, never printed
        self.store = store
        self._gate = threading.BoundedSemaphore(max_inflight)
        self._http = httpx.Client(
            base_url=config.QWEN_BASE_URL,
            headers={"Authorization": f"Bearer {key or 'test'}"},
            timeout=httpx.Timeout(connect=30, read=240, write=60, pool=600),
            limits=httpx.Limits(max_connections=max_inflight + 4),
            transport=transport,
        )

    @staticmethod
    def _fold(line: str, acc: dict) -> None:
        line = line.strip()
        if not line.startswith("data:") or line == "data: [DONE]":
            return
        chunk = json.loads(line[5:])
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            acc["reasoning"] += delta.get("reasoning_content") or ""
            acc["text"] += delta.get("content") or ""
            for tc in delta.get("tool_calls") or []:
                slot = acc["calls"].setdefault(str(tc.get("index", 0)), {"id": "", "name": "", "raw": ""})
                slot["id"] = tc.get("id") or slot["id"]
                fn = tc.get("function") or {}
                slot["name"] = fn.get("name") or slot["name"]
                slot["raw"] += fn.get("arguments") or ""
            acc["stop"] = choice.get("finish_reason") or acc["stop"]
        if chunk.get("usage"):
            acc["usage"] = chunk["usage"]

    def _once(self, body: dict) -> dict:
        acc = {"text": "", "reasoning": "", "calls": {}, "stop": "", "usage": {}}
        started = time.perf_counter()
        with self._http.stream("POST", "/chat/completions", json=body) as r:
            if r.status_code != 200:
                raise httpx.HTTPStatusError(r.read().decode("utf-8", "replace")[:600], request=r.request, response=r)
            for line in r.iter_lines():
                if time.perf_counter() - started > 900:
                    raise TimeoutError("call ran past its 900 s deadline")
                self._fold(line, acc)
        if not acc["stop"]:
            raise ConnectionError("stream ended without a finish_reason")
        acc["calls"] = [acc["calls"][k] for k in sorted(acc["calls"], key=int)]
        return acc

    @staticmethod
    def _reply(acc: dict, model: str, role: str, latency: float, cached: bool, cost: float,
               attempts: int) -> Reply:
        calls, errors = [], []
        for c in acc["calls"]:
            args, err = _parse_arguments(c["raw"])
            calls.append({"id": c["id"] or f"call_{len(calls)}", "name": c["name"], "arguments": args, "raw": c["raw"]})
            if err:
                errors.append(f"{c['name']}: {err}")
        ok = bool(acc["text"].strip() or calls)
        error = " | ".join(errors) if errors else ("" if ok else "empty reply")
        return Reply(ok, acc["text"], calls, model, role, latency, cached, cost, attempts, 200,
                     stop_reason=acc["stop"], error=error, usage=acc.get("usage") or {}, reasoning=acc["reasoning"])

    def chat(self, model: str, messages: list[dict], *, role: str, tools: list | None = None,
             thinking: bool = False, max_tokens: int = 4096, temperature: float = 0.0, draw: int = 0,
             run: str = "", max_attempts: int = 6) -> Reply:
        """One completion. `draw` separates independent samples of the same request in the cache."""
        body = {"model": model, "messages": messages, "stream": True, "stream_options": {"include_usage": True},
                "max_tokens": max_tokens, "temperature": temperature, "enable_thinking": thinking}
        if tools:
            body["tools"] = tools
        key = digest("qwen", body, draw)
        hit = self.store.get(key)
        if hit is not None:
            acc, lat = hit
            self.store.record(provider="qwen", model=model, role=role, run=run, status=200, cached=1,
                              cost=0.0, latency_s=lat, attempts=0)
            return self._reply(acc, model, role, lat, True, 0.0, 0)
        price = config.QWEN_PRICE[model]
        guard(self.store, "qwen", role, price)
        attempt, last, status = 0, "", None
        with self._gate:
            while attempt < max_attempts:
                attempt += 1
                t0 = time.perf_counter()
                try:
                    acc = self._once(body)
                except httpx.HTTPStatusError as e:
                    status = e.response.status_code
                    action = classify_http(status, str(e))
                    if action == "quota":
                        raise QuotaExhausted(str(e)[:200]) from None
                    if action == "denied":
                        raise AccessDenied(f"HTTP {status}: {str(e)[:200]}") from None
                    last = f"HTTP {status}: {str(e)[:200]}"
                    if action == "rejected":
                        break
                    time.sleep(min(60, 2 * 2 ** (attempt - 1)) * (0.5 + random.random()))
                    continue
                except (httpx.HTTPError, ConnectionError, TimeoutError, json.JSONDecodeError) as e:
                    last = f"{type(e).__name__}: {e}"
                    time.sleep(min(60, 3 * 2 ** (attempt - 1)) * (0.5 + random.random()))
                    continue
                latency = time.perf_counter() - t0
                usage = acc.get("usage") or {}
                # every HTTP 200 is billed, so it is charged before anything else can fail
                self.store.record(provider="qwen", model=model, role=role, run=run, status=200, cached=0,
                                  cost=price, latency_s=latency, attempts=attempt,
                                  prompt_tokens=usage.get("prompt_tokens"),
                                  completion_tokens=usage.get("completion_tokens"))
                reply = self._reply(acc, model, role, latency, False, price, attempt)
                if reply.ok:
                    stored = self.store.put(key, "qwen", model, acc, latency)
                    if stored != acc:  # another process stored this request first: use its answer
                        reply = self._reply(stored, model, role, latency, False, price, attempt)
                return reply
        self.store.record(provider="qwen", model=model, role=role, run=run, status=status, cached=0,
                          cost=0.0, latency_s=0.0, attempts=attempt, note=last[:200])
        return Reply(False, "", [], model, role, 0.0, False, 0.0, attempt, status, error=last or "no attempt")


class ClaudeClient:
    """Claude through the official SDK. No sampling parameters and no prefill, structured outputs for
    JSON, and no server-side fallbacks, so the model that answered is always the model named."""

    def __init__(self, store: Store, *, max_inflight: int = 4, client=None):
        self.store = store
        self._gate = threading.BoundedSemaphore(max_inflight)
        if client is None:
            import anthropic

            client = anthropic.Anthropic(api_key=config.CLAUDE_KEY_FILE.read_text(encoding="utf-8").strip(),
                                         max_retries=6)
        self._client = client

    @staticmethod
    def usd(model: str, usage: dict, batch: bool = False) -> float:
        p_in, p_out = config.CLAUDE_PRICE[model]
        cost = (usage.get("input_tokens", 0) * p_in
                + usage.get("cache_creation_input_tokens", 0) * p_in * config.CLAUDE_CACHE_WRITE
                + usage.get("cache_read_input_tokens", 0) * p_in * config.CLAUDE_CACHE_READ[model]
                + usage.get("output_tokens", 0) * p_out) / 1e6
        return cost * (config.BATCH_DISCOUNT if batch else 1.0)

    @staticmethod
    def params(model: str, system: str, messages: list[dict], *, max_tokens: int, schema: dict | None = None,
               tools: list | None = None, thinking: bool = False, cache: bool = False) -> dict:
        """The request body. With thinking off, Sonnet 5.5 takes `between_tools` and Haiku 5.5 `disabled`."""
        if thinking:
            mode = {"type": "adaptive"}
        else:
            mode = {"type": "between_tools"} if model == config.SONNET else {"type": "disabled"}
        msgs = json.loads(json.dumps(messages))
        if cache and msgs:
            last = msgs[-1]
            if isinstance(last.get("content"), str):
                last["content"] = [{"type": "text", "text": last["content"]}]
            last["content"][-1]["cache_control"] = {"type": "ephemeral"}
        out = {"effort": "high"}
        if schema is not None:
            out["format"] = {"type": "json_schema", "schema": schema}
        body = {"model": model, "messages": msgs, "max_tokens": max_tokens, "thinking": mode, "output_config": out}
        if system:  # an empty system is left out: the grader's template is the whole request, as in simple-evals
            body["system"] = system
        if tools:
            body["tools"] = tools
        return body

    def _estimate(self, model: str, params: dict, batch: bool = False) -> float:
        p_in, p_out = config.CLAUDE_PRICE[model]
        est = ((len(json.dumps(params["messages"])) + len(params.get("system", ""))) / 3.0 * p_in
               + params["max_tokens"] * p_out) / 1e6
        return est * (config.BATCH_DISCOUNT if batch else 1.0)

    def chat(self, model: str, system: str, messages: list[dict], *, role: str, run: str = "",
             max_tokens: int = 2048, schema: dict | None = None, tools: list | None = None,
             thinking: bool = False, cache: bool = False, draw: int = 0) -> Reply:
        """One message, streamed so a long answer never hits a request timeout."""
        params = self.params(model, system, messages, max_tokens=max_tokens, schema=schema, tools=tools,
                             thinking=thinking, cache=cache)
        key = digest("claude", params, draw)
        hit = self.store.get(key)
        if hit is not None:
            data, lat = hit
            self.store.record(provider="claude", model=model, role=role, run=run, status=200, cached=1,
                              cost=0.0, latency_s=lat, attempts=0)
            return self.reply(data, model, role, lat, True, 0.0)
        guard(self.store, "claude", role, self._estimate(model, params))
        import anthropic

        with self._gate:
            t0 = time.perf_counter()
            try:
                with self._client.messages.stream(**params) as stream:
                    msg = stream.get_final_message()
            except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
                raise AccessDenied(f"the Claude key was refused (HTTP {e.status_code}); nothing was charged") from None
            latency = time.perf_counter() - t0
        data = msg.model_dump(mode="json")
        usage = data.get("usage") or {}
        cost = self.usd(model, usage)
        self.store.record(provider="claude", model=model, role=role, run=run, status=200, cached=0, cost=cost,
                          latency_s=latency, attempts=1, prompt_tokens=usage.get("input_tokens"),
                          completion_tokens=usage.get("output_tokens"),
                          cache_read_tokens=usage.get("cache_read_input_tokens"),
                          note="refusal" if data.get("stop_reason") == "refusal" else "")
        reply = self.reply(data, model, role, latency, False, cost)
        if reply.ok:
            stored = self.store.put(key, "claude", model, data, latency)
            if stored != data:
                reply = self.reply(stored, model, role, latency, False, cost)
        return reply

    @staticmethod
    def reply(data: dict, model: str, role: str, latency: float, cached: bool, cost: float) -> Reply:
        text, calls, thoughts = [], [], []
        for block in data.get("content") or []:
            kind = block.get("type")
            if kind == "text":
                text.append(block.get("text") or "")
            elif kind == "tool_use":
                calls.append({"id": block.get("id"), "name": block.get("name"),
                              "arguments": block.get("input") or {}, "raw": json.dumps(block.get("input") or {})})
            elif kind == "thinking":
                thoughts.append(block.get("thinking") or "")
        body, stop = "".join(text), data.get("stop_reason") or ""
        if stop == "refusal":  # a refusal is scored as a failed turn, never replaced by another model's answer
            return Reply(False, body, calls, model, role, latency, cached, cost, 0 if cached else 1, 200,
                         stop_reason=stop, error="refusal", usage=data.get("usage") or {})
        ok = bool(body.strip() or calls)
        return Reply(ok, body, calls, model, role, latency, cached, cost, 0 if cached else 1, 200,
                     stop_reason=stop, error="" if ok else "empty reply", usage=data.get("usage") or {},
                     reasoning="".join(thoughts))

    def batch(self, model: str, items: list[tuple[str, str, list[dict]]], *, role: str, run: str = "",
              max_tokens: int = 512, schema: dict | None = None, poll_s: float = 30.0,
              deadline_s: float = 6 * 3600) -> dict[str, Reply]:
        """Many independent requests through the Batch API at half price. `items` holds
        (custom_id, system, messages). Cached items are answered from the cache and never sent."""
        out, todo = {}, []
        for cid, system, messages in items:
            params = self.params(model, system, messages, max_tokens=max_tokens, schema=schema)
            key = digest("claude", params, 0)
            hit = self.store.get(key)
            if hit is not None:
                data, lat = hit
                self.store.record(provider="claude", model=model, role=role, run=run, status=200, cached=1,
                                  cost=0.0, latency_s=lat, attempts=0, note="batch")
                out[cid] = self.reply(data, model, role, lat, True, 0.0)
            else:
                todo.append((cid, key, params))
        if not todo:
            return out
        guard(self.store, "claude", role, sum(self._estimate(model, p, batch=True) for _, _, p in todo))
        by_id = {f"r{i}": (cid, key) for i, (cid, key, _) in enumerate(todo)}
        job = self._client.messages.batches.create(
            requests=[{"custom_id": f"r{i}", "params": p} for i, (_, _, p) in enumerate(todo)])
        started = time.time()
        while True:
            job = self._client.messages.batches.retrieve(job.id)
            if job.processing_status == "ended":
                break
            if time.time() - started > deadline_s:
                raise TimeoutError(f"batch {job.id} did not end within {deadline_s} s")
            time.sleep(poll_s)
        for res in self._client.messages.batches.results(job.id):
            cid, key = by_id[res.custom_id]
            if res.result.type != "succeeded":
                self.store.record(provider="claude", model=model, role=role, run=run, status=None, cached=0,
                                  cost=0.0, latency_s=0.0, attempts=1, note=f"batch {res.result.type}")
                out[cid] = Reply(False, "", [], model, role, 0.0, False, 0.0, 1, None, error=f"batch {res.result.type}")
                continue
            data = res.result.message.model_dump(mode="json")
            usage = data.get("usage") or {}
            cost = self.usd(model, usage, batch=True)
            self.store.record(provider="claude", model=model, role=role, run=run, status=200, cached=0,
                              cost=cost, latency_s=0.0, attempts=1, prompt_tokens=usage.get("input_tokens"),
                              completion_tokens=usage.get("output_tokens"), note="batch")
            reply = self.reply(data, model, role, 0.0, False, cost)
            if reply.ok:
                self.store.put(key, "claude", model, data, 0.0)
            out[cid] = reply
        return out
