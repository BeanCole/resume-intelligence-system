"""Thin Gemini wrapper: JSON output, retry/backoff, rate limiting, on-disk cache, usage accounting.

The cache makes every run reproducible: the same (model, prompt, inputs) always maps to the
same stored response, and graders can re-run `eval` without spending API quota.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import time
from dataclasses import dataclass, field

from PIL import Image as PILImage

from . import config


@dataclass
class Image:
    data: bytes
    mime: str = "image/png"


@dataclass
class Stats:
    calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0          # latency of the original (uncached) calls
    by_tag: dict = field(default_factory=dict)

    def add(self, tag: str, usage: dict, latency: float, hit: bool):
        self.calls += 1
        self.cache_hits += int(hit)
        self.input_tokens += usage.get("input", 0)
        self.output_tokens += usage.get("output", 0)
        self.latency_s += latency
        t = self.by_tag.setdefault(tag, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "latency_s": 0.0})
        t["calls"] += 1
        t["input_tokens"] += usage.get("input", 0)
        t["output_tokens"] += usage.get("output", 0)
        t["latency_s"] = round(t["latency_s"] + latency, 3)

    def cost_usd(self) -> float:
        return (self.input_tokens * config.PRICE_INPUT_PER_M + self.output_tokens * config.PRICE_OUTPUT_PER_M) / 1e6

    def as_dict(self) -> dict:
        return {
            "model": config.GEMINI_MODEL,
            "calls": self.calls,
            "cache_hits": self.cache_hits,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "estimated_paid_cost_usd": round(self.cost_usd(), 4),
            "api_latency_s_total": round(self.latency_s, 2),
            "by_tag": self.by_tag,
        }


class EmptyResponseError(RuntimeError):
    """The model returned no text (treated as transient, retried, never cached)."""


STATS = Stats()
_client = None
_last_call = 0.0


def _get_client():
    global _client
    if _client is None:
        if not config.GEMINI_API_KEY:
            # SystemExit, so that no "except Exception" turns a missing key into an empty resume or a refusal
            raise SystemExit(
                "GEMINI_API_KEY is not set and the response is not in cache/. "
                "Copy .env.example to .env and add a key (free tier: https://aistudio.google.com/apikey)."
            )
        from google import genai
        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


def _image_digest(data: bytes) -> bytes:
    """Hash the pixels, not the file: the same image compresses to different PNG bytes on Windows and Linux."""
    img = PILImage.open(io.BytesIO(data))
    return hashlib.sha256(f"{img.mode}{img.size}".encode() + img.tobytes()).digest()


def _cache_key(tag: str, system: str, parts: list, json_mode: bool) -> str:
    h = hashlib.sha256()
    h.update(json.dumps([config.GEMINI_MODEL, tag, system, json_mode]).encode())
    for p in parts:
        if isinstance(p, Image):
            h.update(b"IMG" + _image_digest(p.data))
        else:
            h.update(b"TXT" + str(p).encode("utf-8"))
    return h.hexdigest()


def _thinking_config(types):
    budget = os.getenv("GEMINI_THINKING_BUDGET", "")
    if budget == "":
        return None
    return types.ThinkingConfig(thinking_budget=int(budget))


def generate(tag: str, system: str, parts: list, json_mode: bool = True, max_output_tokens: int = 8192) -> str:
    """Return the model text for `parts` (str | Image). Cached on disk under cache/<tag>/."""
    global _last_call
    key = _cache_key(tag, system, parts, json_mode)
    path = config.CACHE_DIR / tag / f"{key}.json"
    if path.exists():
        entry = json.loads(path.read_text(encoding="utf-8"))
        STATS.add(tag, entry.get("usage", {}), entry.get("latency_s", 0.0), hit=True)
        return entry["text"]

    client = _get_client()
    from google.genai import types

    contents = []
    for p in parts:
        if isinstance(p, Image):
            contents.append(types.Part.from_bytes(data=p.data, mime_type=p.mime))
        else:
            contents.append(types.Part.from_text(text=str(p)))
    cfg = dict(
        system_instruction=system,
        temperature=0.0,
        seed=config.SEED,
        max_output_tokens=max_output_tokens,
    )
    if json_mode:
        cfg["response_mime_type"] = "application/json"
    tc = _thinking_config(types)
    if tc is not None:
        cfg["thinking_config"] = tc

    delay = 5.0
    for attempt in range(config.GEMINI_MAX_RETRIES):
        wait = config.GEMINI_MIN_INTERVAL - (time.time() - _last_call)
        if wait > 0:
            time.sleep(wait)
        t0 = time.time()
        _last_call = t0
        try:
            resp = client.models.generate_content(
                model=config.GEMINI_MODEL, contents=contents, config=types.GenerateContentConfig(**cfg)
            )
            text = resp.text or ""
            if not text.strip():
                # Observed with gemini-3.5-flash-lite on images: finish_reason=STOP but 0 output tokens,
                # while an identical retry succeeds. Never cache an empty answer; retry instead.
                raise EmptyResponseError("EMPTY_RESPONSE from model")
            latency = time.time() - t0
            um = resp.usage_metadata
            usage = {
                "input": getattr(um, "prompt_token_count", 0) or 0,
                "output": (getattr(um, "candidates_token_count", 0) or 0) + (getattr(um, "thoughts_token_count", 0) or 0),
            }
            break
        except Exception as e:  # noqa: BLE001 - SDK raises several error types
            msg = str(e)
            # network errors (httpx.ConnectError / ReadError / timeouts: dropped Wi-Fi, DNS failure,
            # connection reset) are transient too
            network = type(e).__name__ in {"ConnectError", "ReadError", "WriteError", "RemoteProtocolError",
                                           "ConnectTimeout", "ReadTimeout", "WriteTimeout", "PoolTimeout",
                                           "ConnectionError", "TimeoutError"}
            retryable = network or any(s in msg for s in ("429", "RESOURCE_EXHAUSTED", "500", "503", "UNAVAILABLE",
                                                          "DEADLINE", "overloaded", "EMPTY_RESPONSE"))
            if not retryable or attempt == config.GEMINI_MAX_RETRIES - 1:
                raise
            m = re.search(r"retry in ([\d.]+)s", msg) or re.search(r"retryDelay['\"]?: ?['\"]?(\d+)s", msg)
            sleep = 2.0 if isinstance(e, EmptyResponseError) else (float(m.group(1)) + 1 if m else delay)
            print(f"  [llm] {tag}: retryable {type(e).__name__} ({msg[:80]}...), sleeping {sleep:.0f}s")
            time.sleep(sleep)
            delay = min(delay * 2, 60)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"text": text, "usage": usage, "latency_s": round(latency, 3),
                                "model": config.GEMINI_MODEL}, ensure_ascii=False), encoding="utf-8")
    STATS.add(tag, usage, latency, hit=False)
    return text


def parse_json(text: str):
    """Parse model output as JSON, tolerating ```json fences or leading prose."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"[\{\[].*[\}\]]", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise
