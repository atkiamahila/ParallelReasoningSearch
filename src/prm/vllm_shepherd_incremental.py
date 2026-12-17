# src/prm/vllm_shepherd_incremental.py
"""
Incremental Math-Shepherd scoring over a vLLM server, for the
one-step-per-node harness.

Design
------
Each search node contributes exactly one reasoning step and therefore
exactly one step tag. The PRM score of a node is computed from ONE
request whose prompt is the cumulative token-id sequence

    ids(question) + ids(step_1 + tag) + ... + ids(step_k + tag)

with max_tokens=1: the '+'/'-' probabilities are read from the FIRST
completion token's top-logprobs (the distribution at the position after
the trailing tag). No prompt_logprobs anywhere -> fully compatible with
vLLM automatic prefix caching; the parent's blocks are reused and only
the new step is prefilled.

Aggregation is min and min is associative, so

    agg(child) = min(agg(parent), p_good(new step))

is exact (causal decoder: earlier-tag distributions are invariant to
appended text). Exactness of the *token* stream is enforced separately
by the seam checks in scripts/gate0_incremental_parity.py.

Node state protocol
-------------------
The controller stores per node (fields suggested; adapt to Node):

    node.prm_ids        List[int]   cumulative PRM-tokenizer ids incl. tags
    node.prm_step_score float       p_good of this node's step
    node.prm_agg        float       min over root..node step scores

Root: prm_ids = encode_question(question); prm_agg = +inf (identity of min).

Tokenizer-mode note
-------------------
`ids_mode` controls how cumulative ids are built:
  "concat"   ids(child) = ids(parent) + piece_ids(step)   [cache-optimal]
  "retok"    ids(child) = encode(full canonical text)     [canonical]
Run Gate 0 first; if the seam checks pass, use "concat" in production.

Canonical text layout (must match the reference scorer EXACTLY):
    f"{question} {step_1} {tag}\n{step_2} {tag}\n...\n{step_k} {tag}"
"""

import math
import os
from typing import List, Optional, Sequence, Tuple
from concurrent.futures import ThreadPoolExecutor
import requests
from transformers import AutoTokenizer

_MISS_LOGPROB = -20.0


def canonical_text(question: str, steps: Sequence[str], step_tag: str) -> str:
    """The single source of truth for the tagged-trajectory layout.
    One tag per step (per node), steps joined by newline."""
    body = "\n".join(f"{s.strip()} {step_tag}" for s in steps)
    return f"{question} {body}"


class VLLMShepherdIncremental:
    def __init__(
        self,
        model_id: str,
        base_url: Optional[str] = None,
        step_tag: str = "ки",
        good_token: str = "+",
        bad_token: str = "-",
        logprobs_k: int = 20,
        timeout_s: float = 300.0,
        ids_mode: str = "retok",
        max_workers: int = 32,
    ):
        assert ids_mode in ("concat", "retok")
        self.model_id = model_id
        self.base_url = (base_url or os.environ.get(
            "PRM_VLLM_URL", "http://127.0.0.1:18001")).rstrip("/")
        self.k = int(logprobs_k)
        self.timeout_s = float(timeout_s)
        self.step_tag = step_tag
        self.ids_mode = ids_mode
        self.max_workers = int(max_workers)

        # mirror VLLMShepherdPRM's id derivation verbatim
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)
        cand = self.tokenizer.encode(f"{good_token} {bad_token}")[1:]
        self.step_tag_id = self.tokenizer.encode(step_tag)[-1]
        self._good_id, self._bad_id = cand[0], cand[-1]
        try:
            self._good_str = self.tokenizer.decode([self._good_id])
            self._bad_str = self.tokenizer.decode([self._bad_id])
        except Exception:
            self._good_str, self._bad_str = None, None

        self._session = requests.Session()
        self.miss_count = 0
        self.request_count = 0
        self.seam_warn_count = 0

    # ------------------------------------------------------------------ #
    # id construction
    # ------------------------------------------------------------------ #
    def encode_question(self, question: str) -> List[int]:
        """Root ids. add_special_tokens=True to match the reference path,
        which tokenizes the full text with specials."""
        return self.tokenizer(question, add_special_tokens=True)["input_ids"]

    def piece_ids(self, step_text: str, is_first_step: bool) -> List[int]:
        """Ids contributed by one node under 'concat' mode.
        First step is joined to the question by a space, later steps by
        a newline -- mirrors canonical_text().

        SentencePiece caveat: encoding a fragment in isolation can differ
        from encoding it in context (dummy-prefix-space behavior). Gate 0
        quantifies this; do not trust it silently."""
        joiner = " " if is_first_step else "\n"
        frag = f"{joiner}{step_text.strip()} {self.step_tag}"
        ids = self.tokenizer(frag, add_special_tokens=False)["input_ids"]
        if ids and ids[-1] != self.step_tag_id:
            # tag must be the final token or the trailing-tag read is wrong
            self.seam_warn_count += 1
        return ids

    def child_ids(
        self,
        parent_ids: List[int],
        question: str,
        steps_through_child: Sequence[str],
    ) -> List[int]:
        if self.ids_mode == "retok":
            return self.tokenizer(
                canonical_text(question, steps_through_child, self.step_tag),
                add_special_tokens=True,
            )["input_ids"]
        is_first = len(steps_through_child) == 1
        return parent_ids + self.piece_ids(steps_through_child[-1], is_first)

    # ------------------------------------------------------------------ #
    # scoring
    # ------------------------------------------------------------------ #
    def _step_payload(self, cumulative_ids: List[int]) -> dict:
        """Identical reward-token request for synchronous and async dispatch."""
        if not cumulative_ids or cumulative_ids[-1] != self.step_tag_id:
            raise ValueError(
                "cumulative_ids must end with the step-tag token id; got "
                f"tail={cumulative_ids[-3:] if cumulative_ids else []}"
            )
        return {
            "model": self.model_id,
            "prompt": cumulative_ids,   # vLLM accepts token-id prompts
            "max_tokens": 1,
            "temperature": 0.0,
            "allowed_token_ids": [self._good_id, self._bad_id],
            "logprobs": 2,
            "return_tokens_as_token_ids": True,
            "add_special_tokens": False,
        }

    def score_step(self, cumulative_ids: List[int]) -> float:
        """One incremental PRM call: p_good at the trailing tag."""
        payload = self._step_payload(cumulative_ids)
        try:
            r = self._session.post(
                f"{self.base_url}/v1/completions", json=payload,
                timeout=self.timeout_s,
            )
        except requests.exceptions.ConnectionError:
            r = requests.post(
                    f"{self.base_url}/v1/completions",
                    json=payload,
                    timeout=self.timeout_s,
                )
        r.raise_for_status()
        return self._parse_step_response(r.json())

    async def score_step_async(self, cumulative_ids: List[int], session) -> float:
        """Use the caller's aiohttp session; no group barrier.

        The caller bounds concurrency and owns the session lifetime. HTTP,
        timeout, and malformed-score errors propagate; no fabricated scores.
        """
        async with session.post(
            f"{self.base_url}/v1/completions",
            json=self._step_payload(cumulative_ids),
        ) as response:
            response.raise_for_status()
            data = await response.json()
        return self._parse_step_response(data)

    def _parse_step_response(self, data: dict) -> float:
        self.request_count += 1
        choice = data["choices"][0]
        top = (((choice.get("logprobs") or {}).get("top_logprobs")) or [None])[0]
        if not top:
            self.miss_count += 1
            return float("nan")

        good_key = f"token_id:{self._good_id}"
        bad_key = f"token_id:{self._bad_id}"
        lp_good = top.get(good_key)
        lp_bad = top.get(bad_key)
        if lp_good is None:
            lp_good = top.get(" +")
        if lp_bad is None:
            lp_bad = top.get(" -")
        if lp_good is None or lp_bad is None:
            self.miss_count += 1
            raise RuntimeError(
                    f"Missing exact PRM reward-token logprobs: "
                    f"good={good_key}:{lp_good}, bad={bad_key}:{lp_bad}, "
                    f"available={list(top.keys())}"
                )
        m = max(lp_good, lp_bad)
        eg, eb = math.exp(lp_good - m), math.exp(lp_bad - m)
        return eg / (eg + eb)

    def score_steps_batch(self, cumulative_ids_batch: List[List[int]]) -> List[float]:
        """Score many child prefixes concurrently.

        Each child remains a separate vLLM request so APC can match/reuse
        that child's parent prefix. vLLM performs continuous batching server-side.
        """
        if not cumulative_ids_batch:
            return []

        workers = min(self.max_workers, len(cumulative_ids_batch))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(self.score_step, cumulative_ids_batch))

    def score_child(
        self,
        parent_ids: List[int],
        parent_agg: float,
        question: str,
        steps_through_child: Sequence[str],
    ) -> Tuple[List[int], float, float]:
        """Returns (child_ids, child_step_score, child_agg)."""
        ids = self.child_ids(parent_ids, question, steps_through_child)
        s = self.score_step(ids)
        agg = min(parent_agg, s) if s == s else float("nan")
        return ids, s, agg

# PRM_IMMEDIATE_PATCH_VERSION = 1
