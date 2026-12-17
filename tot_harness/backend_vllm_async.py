# tot_harness/backend_vllm_async.py
"""
Async per-request vLLM backend.

Key differences from backend_vllm.VLLMBackend:
  1. One HTTP request per (parent, n-samples) instead of one request for the
     whole round. vLLM's continuous batcher co-schedules them identically on
     the GPU, but each response returns the moment its sequences finish --
     no round barrier at the HTTP layer.
  2. Per-request seeds (fixes the hardcoded seed=42 bug). Seed is derived
     deterministically from (base_seed, request tag). Scheduling-independent
     tags identify logical expansions; exact GPU reproducibility additionally
     depends on the serving configuration.
  3. Every result carries send/arrival monotonic timestamps for anytime-curve
     replay and pipeline diagnostics.

Requires: aiohttp (pip install aiohttp) -- falls back to httpx if present.
"""

import asyncio
import time
import zlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

try:
    import aiohttp
    _HTTP_LIB = "aiohttp"
except ImportError:  # pragma: no cover
    aiohttp = None
    import httpx
    _HTTP_LIB = "httpx"


@dataclass
class AsyncGenResult:
    """Per-parent generation result, GenResult-compatible plus timing."""
    texts: List[str]
    time_llm_forward_s: float               # this request's own wall time
    token_logprobs: Optional[List[Optional[List[float]]]] = None
    tokens: Optional[List[Optional[List[str]]]] = None
    # --- pipeline extras ---
    req_idx: int = -1                       # position in the round's request_map
    t_send: float = 0.0                     # time.monotonic() at POST
    t_arrival: float = 0.0                  # time.monotonic() at response parsed
    seed: Optional[int] = None
    error: Optional[str] = None
    usage_completion_tokens: Optional[int] = None

@dataclass
class AsyncChildResult:
    """
    One completed streamed choice from an n-way completion request.
    text is the COMPLETE accumulated text for that choice.
    """
    req_idx: int
    choice_idx: int
    text: str
    time_llm_forward_s: float
    token_logprobs: Optional[List[float]] = None
    tokens: Optional[List[str]] = None
    finish_reason: Optional[str] = None
    t_send: float = 0.0
    t_arrival: float = 0.0
    seed: Optional[int] = None
    error: Optional[str] = None

def derive_seed(base_seed: int, tag: str) -> int:
    """Derive a request seed; callers must supply a scheduling-independent tag."""
    return (int(base_seed) + zlib.crc32(tag.encode("utf-8"))) % (2**31 - 1)


class AsyncVLLMBackend:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "token-abc123",
        max_concurrency: int = 128,
        timeout_s: float = 600.0,
        base_seed: int = 42,
        stream_children: bool = False,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.base_seed = int(base_seed)
        self.stream_children = bool(stream_children)
        self._sem = asyncio.Semaphore(max_concurrency)
        self._session = None  # created lazily inside the running loop

    # ------------------------------------------------------------------ #
    async def _ensure_session(self):
        if _HTTP_LIB == "aiohttp":
            if self._session is None or self._session.closed:
                self._session = aiohttp.ClientSession(
                    # Each parent request gets a fresh connection; avoid reusing
                    # a socket closed by the server's idle keep-alive timeout.
                    connector=aiohttp.TCPConnector(force_close=True),
                    timeout=aiohttp.ClientTimeout(total=self.timeout_s),
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                )
        else:
            if self._session is None:
                self._session = httpx.AsyncClient(
                    timeout=self.timeout_s,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                )
        return self._session
    
    

    async def close(self):
        if self._session is not None:
            if _HTTP_LIB == "aiohttp":
                if not self._session.closed:
                    await self._session.close()
            else:
                await self._session.aclose()
            self._session = None

    # ------------------------------------------------------------------ #
    def _payload(self, prompt: str, sampling: Dict[str, Any], seed: int) -> Dict[str, Any]:
        payload = {
            "model": self.model,
            "prompt": prompt,                      # single prompt per request
            "max_tokens": int(sampling.get("max_new_tokens", sampling.get("max_tokens", 100))),
            "temperature": float(sampling.get("temperature", 1.0)),
            "top_p": float(sampling.get("top_p", 1.0)),
            "n": int(sampling.get("n", 1)),
            "seed": int(seed),
        }
        if sampling.get("return_logprobs", False):
            payload["logprobs"] = int(sampling.get("logprobs_k", 1))
        if sampling.get("stop"):
            payload["stop"] = list(sampling["stop"])
        if sampling.get("include_stop_str_in_output"):
            payload["include_stop_str_in_output"] = True
        return payload

    @staticmethod
    def _parse_choices(data: dict) -> AsyncGenResult:
        choices = data.get("choices", [])
        texts, chunk_lp, chunk_toks = [], [], []
        for c in choices:
            texts.append(c.get("text", ""))
            lp = c.get("logprobs")
            if lp is None:
                chunk_lp.append(None)
                chunk_toks.append(None)
            else:
                tlp = lp.get("token_logprobs")
                toks = lp.get("tokens")
                chunk_lp.append(tlp if isinstance(tlp, list) else None)
                chunk_toks.append(toks if isinstance(toks, list) else None)
        usage = data.get("usage") or {}
        return AsyncGenResult(
            texts=texts,
            time_llm_forward_s=0.0,  # filled by caller
            token_logprobs=chunk_lp,
            tokens=chunk_toks,
            usage_completion_tokens=usage.get("completion_tokens"),
        )

    # ------------------------------------------------------------------ #
    async def generate_one(
        self,
        req_idx: int,
        prompt: str,
        sampling: Dict[str, Any],
        seed_tag: str,
    ) -> AsyncGenResult:
        """One parent's expansion: n samples in one request, returns on completion."""
        session = await self._ensure_session()
        seed = derive_seed(self.base_seed, seed_tag)
        payload = self._payload(prompt, sampling, seed)
        url = f"{self.base_url}/v1/completions"

        async with self._sem:
            t_send = time.monotonic()
            try:
                if _HTTP_LIB == "aiohttp":
                    async with session.post(url, json=payload) as r:
                        r.raise_for_status()
                        data = await r.json(content_type=None)
                else:
                    r = await session.post(url, json=payload)
                    r.raise_for_status()
                    data = r.json()
            except Exception as e:
                t_arr = time.monotonic()
                return AsyncGenResult(
                    texts=[], time_llm_forward_s=t_arr - t_send,
                    req_idx=req_idx, t_send=t_send, t_arrival=t_arr,
                    seed=seed, error=f"{type(e).__name__}: {e}",
                )
            t_arr = time.monotonic()

        res = self._parse_choices(data)
        res.req_idx = req_idx
        res.t_send = t_send
        res.t_arrival = t_arr
        res.time_llm_forward_s = t_arr - t_send
        res.seed = seed
        return res
    async def generate_one_stream(
        self,
        req_idx: int,
        prompt: str,
        sampling: Dict[str, Any],
        seed_tag: str,
    ):
        """
        One parent's n-way expansion as ONE streaming HTTP request.

        Yields AsyncChildResult immediately when each choice gets a
        non-None finish_reason. Different choices may therefore become
        available at different times.
        """
        session = await self._ensure_session()

        seed = derive_seed(self.base_seed, seed_tag)
        payload = self._payload(prompt, sampling, seed)
        payload["stream"] = True

        url = f"{self.base_url}/v1/completions"
        n_choices = int(payload.get("n", 1))

        # Accumulate streaming deltas independently for every choice.index.
        text_buf = {i: "" for i in range(n_choices)}
        lp_buf = {i: [] for i in range(n_choices)}
        tok_buf = {i: [] for i in range(n_choices)}
        finished = set()

        def process_obj(obj):
            ready = []

            for c in obj.get("choices", []):
                idx = int(c.get("index", 0))

                if idx < 0 or idx >= n_choices:
                    continue

                text_buf[idx] += c.get("text", "") or ""

                lp = c.get("logprobs")
                if lp is not None:
                    chunk_lp = lp.get("token_logprobs")
                    chunk_toks = lp.get("tokens")

                    if isinstance(chunk_lp, list):
                        lp_buf[idx].extend(chunk_lp)

                    if isinstance(chunk_toks, list):
                        tok_buf[idx].extend(chunk_toks)

                finish_reason = c.get("finish_reason")

                if finish_reason is not None and idx not in finished:
                    finished.add(idx)
                    ready.append((idx, finish_reason))

            return ready

        async with self._sem:
            t_send = time.monotonic()

            try:
                if _HTTP_LIB == "aiohttp":
                    async with session.post(url, json=payload) as r:
                        r.raise_for_status()

                        while True:
                            raw = await r.content.readline()

                            if not raw:
                                break

                            line = raw.decode(
                                "utf-8",
                                errors="replace",
                            ).strip()

                            if not line.startswith("data:"):
                                continue

                            data_s = line[len("data:"):].strip()

                            if data_s == "[DONE]":
                                break

                            if not data_s:
                                continue

                            obj = json.loads(data_s)

                            for idx, finish_reason in process_obj(obj):
                                t_arr = time.monotonic()

                                yield AsyncChildResult(
                                    req_idx=req_idx,
                                    choice_idx=idx,
                                    text=text_buf[idx],
                                    time_llm_forward_s=t_arr - t_send,
                                    token_logprobs=(
                                        list(lp_buf[idx])
                                        if lp_buf[idx]
                                        else None
                                    ),
                                    tokens=(
                                        list(tok_buf[idx])
                                        if tok_buf[idx]
                                        else None
                                    ),
                                    finish_reason=finish_reason,
                                    t_send=t_send,
                                    t_arrival=t_arr,
                                    seed=seed,
                                )

                else:
                    async with session.stream(
                        "POST",
                        url,
                        json=payload,
                    ) as r:
                        r.raise_for_status()

                        async for line in r.aiter_lines():
                            line = line.strip()

                            if not line.startswith("data:"):
                                continue

                            data_s = line[len("data:"):].strip()

                            if data_s == "[DONE]":
                                break

                            if not data_s:
                                continue

                            obj = json.loads(data_s)

                            for idx, finish_reason in process_obj(obj):
                                t_arr = time.monotonic()

                                yield AsyncChildResult(
                                    req_idx=req_idx,
                                    choice_idx=idx,
                                    text=text_buf[idx],
                                    time_llm_forward_s=t_arr - t_send,
                                    token_logprobs=(
                                        list(lp_buf[idx])
                                        if lp_buf[idx]
                                        else None
                                    ),
                                    tokens=(
                                        list(tok_buf[idx])
                                        if tok_buf[idx]
                                        else None
                                    ),
                                    finish_reason=finish_reason,
                                    t_send=t_send,
                                    t_arrival=t_arr,
                                    seed=seed,
                                )

            except Exception as e:
                t_arr = time.monotonic()

                yield AsyncChildResult(
                    req_idx=req_idx,
                    choice_idx=-1,
                    text="",
                    time_llm_forward_s=t_arr - t_send,
                    t_send=t_send,
                    t_arrival=t_arr,
                    seed=seed,
                    error=f"{type(e).__name__}: {e}",
                )

        # If the stream ended without a finish_reason for some choice,
        # surface it explicitly instead of silently losing that child.
        for idx in range(n_choices):
            if idx not in finished:
                t_arr = time.monotonic()

                yield AsyncChildResult(
                    req_idx=req_idx,
                    choice_idx=idx,
                    text=text_buf[idx],
                    time_llm_forward_s=t_arr - t_send,
                    token_logprobs=(
                        list(lp_buf[idx])
                        if lp_buf[idx]
                        else None
                    ),
                    tokens=(
                        list(tok_buf[idx])
                        if tok_buf[idx]
                        else None
                    ),
                    t_send=t_send,
                    t_arrival=t_arr,
                    seed=seed,
                    error=(
                        f"stream ended before finish_reason "
                        f"for choice={idx}"
                    ),
                )
    
    
