# tot_harness/pipeline.py

"""
Producer-consumer search-round pipeline.

Two generation delivery modes:

1. stream_children=False
   One n-way request per parent. PRM starts when that whole parent
   request returns.

2. stream_children=True
   One n-way STREAMING request per parent. Each finished choice is
   exposed immediately and may enter PRM while its siblings continue
   decoding.

Selection remains round-synchronous: PHASE 3 begins only after all
generation and PRM work for the round has finished.

PRM supports both:
  - full scorer.score_batch(...)
  - incremental RETOK scorer.score_steps_batch(...)
"""

import asyncio
import math
import time

from statistics import mean
from typing import Any, Callable, Dict, List, Tuple

from tot_harness.backend_vllm_async import (
    AsyncVLLMBackend,
    AsyncGenResult,
    AsyncChildResult,
)


def _prepare_prm_item(
    req_idx: int,
    child_idx: int,
    child_text: str,
    state,
    parent_node,
    token_counter,
    is_bad_child_completion: Callable[[str], bool],
    prm_mode: str,
    incremental_scorer,
):
    """
    Prepare one completed child for PRM.

    Returns:
        generated_token_count,
        item or None

    item=None means the child is empty/bad and should not be PRM-scored.
    """
    context = parent_node.prompt + parent_node.completion

    try:
        gt = token_counter.count_generated_tokens_delta(
            context,
            child_text,
        )
    except Exception:
        gt = 0

    if gt == 0 or is_bad_child_completion(child_text):
        return gt, None

    full = context + child_text

    sol = (
        full[state.prompt_len:]
        if len(full) > state.prompt_len
        else child_text
    )

    key = (req_idx, child_idx)

    item = {
        "key": key,
        "state": state,
        "parent": parent_node,
        "chars": len(sol or ""),
        "question": state.question,
        "solution": sol,
    }

    if prm_mode == "incremental":
        if incremental_scorer is None:
            raise RuntimeError(
                "incremental pipeline requires incremental_scorer"
            )

        if parent_node.prm_ids is None or parent_node.prm_agg is None:
            raise RuntimeError(
                f"Missing incremental parent state: "
                f"problem={state.id} "
                f"parent={parent_node.node_id}"
            )

        steps = list(parent_node.prm_steps) + [child_text]

        child_ids = incremental_scorer.child_ids(
            parent_ids=parent_node.prm_ids,
            question=state.question,
            steps_through_child=steps,
        )

        plen = len(parent_node.prm_ids)

        if child_ids[:plen] != parent_node.prm_ids:
            raise RuntimeError(
                f"Incremental PRM prefix violation: "
                f"problem={state.id} "
                f"parent={parent_node.node_id} "
                f"parent_tokens={plen} "
                f"child_tokens={len(child_ids)}"
            )

        item["ids"] = child_ids

        item["incr_rec"] = {
            "ids": child_ids,
            "steps": steps,
            "parent_tokens": plen,
            "child_tokens": len(child_ids),
            "new_tokens": len(child_ids) - plen,
        }

    return gt, item


async def run_round(
    backend: AsyncVLLMBackend,
    scorer,
    token_counter,
    batch_prompts: List[str],
    request_map: List[Tuple[Any, Any]],
    sampling: Dict[str, Any],
    round_id: int,
    is_bad_child_completion: Callable[[str], bool],
    prm_microbatch_max: int = 16,
    queue_sample_period_s: float = 0.25,
    prm_mode: str = "full",
    incremental_scorer=None,
    prm_dispatch_mode: str = None,
    child_ready_callback=None,
    profile_child_readiness=False,
    child_generated_callback=None,
):
    """
    Execute one generation + PRM round.

    Returns:
        gen_results
        gen_toks_cache
        prm_score_cache
        prm_incr_cache
        prm_chars_cache
        prm_time_cache
        round_stats
    """
    if prm_mode not in ("full", "incremental"):
        raise ValueError(f"Unknown prm_mode={prm_mode}")

    if prm_mode == "incremental" and incremental_scorer is None:
        raise ValueError(
            "prm_mode='incremental' requires incremental_scorer"
        )

    if prm_dispatch_mode is None:
        prm_dispatch_mode = "immediate" if prm_mode == "incremental" else "grouped"
    if prm_dispatch_mode not in ("grouped", "immediate"):
        raise ValueError(f"Unknown prm_dispatch_mode={prm_dispatch_mode}")
    use_immediate = prm_dispatch_mode == "immediate"
    if use_immediate and prm_mode != "incremental":
        raise ValueError("Immediate PRM dispatch currently requires incremental scoring")
    if not use_immediate and int(prm_microbatch_max) < 1:
        raise ValueError("Grouped PRM microbatch limit must be positive")
    if child_ready_callback is not None and (not use_immediate or not getattr(backend, "stream_children", False)):
        raise ValueError("Partial-delivery hook requires immediate PRM and streamed children")
    if profile_child_readiness and (child_ready_callback is not None or not use_immediate
            or not getattr(backend, "stream_children", False)):
        raise ValueError("Full-wait profiling requires streamed immediate PRM without a partial-delivery callback")
    if use_immediate and not callable(getattr(incremental_scorer, "score_step_async", None)):
        raise ValueError("Immediate dispatch requires score_step_async on the incremental scorer")

    n_req = len(batch_prompts)
    n_choices = int(sampling.get("n", 1))

    use_stream = bool(
        getattr(backend, "stream_children", False)
    )

    queue: asyncio.Queue = asyncio.Queue()
    round_t0 = time.monotonic()

    # --------------------------------------------------------------
    # Final GenResult-shaped storage expected by PHASE 3.
    # --------------------------------------------------------------

    gen_results: List[Any] = [None] * n_req

    # Streaming reconstruction buffers.
    stream_texts = [
        [""] * n_choices
        for _ in range(n_req)
    ]

    stream_lp = [
        [None] * n_choices
        for _ in range(n_req)
    ]

    stream_toks = [
        [None] * n_choices
        for _ in range(n_req)
    ]

    stream_seen = [
        set()
        for _ in range(n_req)
    ]

    stream_send = [None] * n_req
    stream_done = [None] * n_req
    stream_seed = [None] * n_req
    stream_error = [None] * n_req

    # --------------------------------------------------------------
    # Pipeline caches returned to batched_controller.
    # --------------------------------------------------------------

    gen_toks_cache: Dict[Tuple[int, int], int] = {}
    prm_score_cache: Dict[Tuple[int, int], float] = {}
    prm_incr_cache: Dict[Tuple[int, int], Dict] = {}
    prm_chars_cache: Dict[Tuple[int, int], int] = {}

    # Controller-side amortized PRM wall attribution per scored child.
    prm_time_cache: Dict[Tuple[int, int], float] = {}

    prm_calls: List[Dict] = []
    prm_busy_s = 0.0

    # Availability timestamps for actual CHILD completions.
    child_arrivals_rel: List[float] = []
    child_metadata = {}

    def notify_ready(key):
        # Optional experiment hook. The normal barrier path has no subscriber.
        if child_ready_callback is None:
            return
        i, j = key
        child_ready_callback({
            **child_metadata[key], "key": key,
            "text": stream_texts[i][j],
            "token_logprobs": stream_lp[i][j], "tokens": stream_toks[i][j],
            "generated_tokens": gen_toks_cache[key],
            "prm_score": prm_score_cache.get(key),
            "incr_rec": prm_incr_cache.get(key),
            "chars": prm_chars_cache.get(key, 0),
            "prm_http_s": prm_time_cache.get(key, 0.0),
            "ready_monotonic": time.monotonic(),
        })

    # --------------------------------------------------------------
    # Producers
    # --------------------------------------------------------------

    async def produce(req_idx: int):
        state, parent = request_map[req_idx]

        from tot_harness.search_identity import request_tag
        tag = request_tag(state.id, parent)

        if use_stream:
            try:
                async for child in backend.generate_one_stream(
                    req_idx,
                    batch_prompts[req_idx],
                    sampling,
                    tag,
                ):
                    await queue.put(("child", child))

            except Exception as e:
                await queue.put(
                    (
                        "stream_error",
                        {
                            "req_idx": req_idx,
                            "error": (
                                f"{type(e).__name__}: {e}"
                            ),
                        },
                    )
                )

            finally:
                await queue.put(
                    (
                        "stream_done",
                        {
                            "req_idx": req_idx,
                            "t_done": time.monotonic(),
                        },
                    )
                )

        else:
            res = await backend.generate_one(
                req_idx,
                batch_prompts[req_idx],
                sampling,
                tag,
            )

            await queue.put(("parent_result", res))

    producer_tasks = [
        asyncio.create_task(produce(i))
        for i in range(n_req)
    ]

    # --------------------------------------------------------------
    # Queue-depth sampler
    # --------------------------------------------------------------

    queue_depth_samples: List[Tuple[float, int]] = []
    sampler_stop = asyncio.Event()

    async def sample_queue_depth():
        while not sampler_stop.is_set():
            queue_depth_samples.append(
                (
                    time.monotonic() - round_t0,
                    queue.qsize(),
                )
            )

            try:
                await asyncio.wait_for(
                    sampler_stop.wait(),
                    timeout=queue_sample_period_s,
                )
            except asyncio.TimeoutError:
                pass

    sampler_task = asyncio.create_task(sample_queue_depth())

    # --------------------------------------------------------------
    # Consumer
    # --------------------------------------------------------------

    pending_items: List[Dict] = []
    # Immediate mode starts one async request per prepared child. No local
    # admission queue, semaphore, worker count, or connection-pool cap.
    # The set tracks completion/errors and permits cancellation at round exit.
    score_tasks = set()
    ready_max = 0
    active_requests = 0
    active_max = 0
    prm_session = None

    def store_score(item, raw_score):
        if raw_score is None or not math.isfinite(float(raw_score)):
            raise RuntimeError(f"Invalid pipeline PRM score key={item['key']}: {raw_score}")
        raw_score = float(raw_score)
        key = item["key"]
        if key in prm_score_cache:
            raise RuntimeError(f"Duplicate PRM result key={key}")
        final_score = raw_score
        if prm_mode == "incremental":
            final_score = min(float(item["parent"].prm_agg), raw_score)
            rec = dict(item["incr_rec"])
            rec.update(step_score=raw_score, agg_score=final_score)
            prm_incr_cache[key] = rec
        prm_score_cache[key] = final_score
        prm_chars_cache[key] = int(item["chars"])

    async def score_one(item):
        nonlocal active_requests, active_max
        t0 = time.monotonic()
        active_requests += 1
        active_max = max(active_max, active_requests)
        try:
            raw_score = await incremental_scorer.score_step_async(item["ids"], prm_session)
            store_score(item, raw_score)
        except Exception as exc:
            raise RuntimeError(f"[pipeline/immediate] key={item['key']} PRM scoring failed: {exc}") from exc
        finally:
            active_requests -= 1
        dt = time.monotonic() - t0
        prm_time_cache[item["key"]] = dt
        prm_calls.append({
            "t_start_rel": t0 - round_t0,
            "wall_s": dt,
            "n_items": 1,
            "problem_ids": [str(item["state"].id)],
            "prm_mode": prm_mode,
            "key": list(item["key"]),
            "prompt_tokens": len(item["ids"]),
            "new_tokens": item["incr_rec"]["new_tokens"],
            "ready_wait_s": t0 - item["ready_at"],
            "arrival_to_dispatch_s": t0 - item["arrival_at"],
        })
        notify_ready(item["key"])

    def score_finished(task):
        # Wake the event consumer on every completion, including failures.
        # No scoring result waits for other scoring requests to finish.
        queue.put_nowait(("prm_done", task))

    async def flush_prm():
        """
        Score all currently pending children, in microbatches.

        Producers continue running because blocking scorer calls are moved
        to worker threads.
        """
        nonlocal prm_busy_s

        while pending_items:
            items = pending_items[:prm_microbatch_max]
            del pending_items[:prm_microbatch_max]

            t0 = time.monotonic()

            if prm_mode == "full":
                qs = [
                    item["question"]
                    for item in items
                ]

                ss = [
                    item["solution"]
                    for item in items
                ]

                try:
                    scores = await asyncio.to_thread(
                        scorer.score_batch,
                        qs,
                        ss,
                    )
                except Exception as e:
                    raise RuntimeError(
                        f"[pipeline/full] PRM scoring failed: {e}"
                    ) from e

            else:
                ids_batch = [
                    item["ids"]
                    for item in items
                ]

                try:
                    scores = await asyncio.to_thread(
                        incremental_scorer.score_steps_batch,
                        ids_batch,
                    )
                except Exception as e:
                    raise RuntimeError(
                        f"[pipeline/incremental] "
                        f"PRM scoring failed: {e}"
                    ) from e

            dt = time.monotonic() - t0
            prm_busy_s += dt

            if len(scores) != len(items):
                raise RuntimeError(
                    f"Pipeline PRM batch length mismatch: "
                    f"scores={len(scores)} "
                    f"items={len(items)}"
                )

            total_chars = sum(
                max(1, int(item["chars"]))
                for item in items
            )

            for item, raw_score in zip(items, scores):
                store_score(item, raw_score)
                key = item["key"]

                # Same basic amortized attribution idea as the old
                # Phase 2.5 path, but now per PRM microbatch.
                weight = max(1, int(item["chars"]))

                prm_time_cache[key] = (
                    dt * weight / total_chars
                )

            prm_calls.append(
                {
                    "t_start_rel": t0 - round_t0,
                    "wall_s": dt,
                    "n_items": len(items),
                    "ready_wait_sum_s": sum(t0 - item["ready_at"] for item in items),
                    "arrival_to_dispatch_sum_s": sum(t0 - item["arrival_at"] for item in items),
                    "problem_ids": sorted(
                        {
                            str(item["state"].id)
                            for item in items
                        }
                    ),
                    "prm_mode": prm_mode,
                }
            )

    def prepare_complete_child(
        req_idx: int,
        child_idx: int,
        child_text: str,
        arrival_at: float,
    ):
        nonlocal ready_max
        if (req_idx, child_idx) in gen_toks_cache:
            raise RuntimeError(f"Duplicate generated child key={(req_idx, child_idx)}")
        state, parent = request_map[req_idx]

        gt, item = _prepare_prm_item(
            req_idx=req_idx,
            child_idx=child_idx,
            child_text=child_text,
            state=state,
            parent_node=parent,
            token_counter=token_counter,
            is_bad_child_completion=is_bad_child_completion,
            prm_mode=prm_mode,
            incremental_scorer=incremental_scorer,
        )

        gen_toks_cache[(req_idx, child_idx)] = gt
        if child_generated_callback is not None:
            child_generated_callback(dict(key=(req_idx, child_idx), text=child_text,
                generated_tokens=gt, arrival_monotonic=arrival_at))
        if child_ready_callback is not None:
            from tot_harness.search_identity import child_key, expansion_ordinal, request_tag
            child_metadata[(req_idx, child_idx)] = {
                "rng_key": child_key(parent, expansion_ordinal(parent), child_idx),
                "expansion_ordinal": expansion_ordinal(parent),
                "seed_tag": request_tag(state.id, parent),
                "request_seed": stream_seed[req_idx],
                "arrival_monotonic": arrival_at,
                "send_monotonic": stream_send[req_idx],
                "source_round_start_monotonic": round_t0,
            }

        if item is not None:
            item["ready_at"] = time.monotonic()
            item["arrival_at"] = arrival_at
            if use_immediate:
                task = asyncio.create_task(score_one(item))
                score_tasks.add(task)
                task.add_done_callback(score_finished)
            else:
                pending_items.append(item)
                ready_max = max(ready_max, len(pending_items))
        elif child_ready_callback is not None:
            # Invalid/empty children are delivered once for normal bookkeeping.
            notify_ready((req_idx, child_idx))

    async def consume():
        done_producers = 0

        while done_producers < n_req or score_tasks:
            first_event = await queue.get()
            events = [first_event]

            # Give other producers one event-loop turn to enqueue siblings
            # that completed at nearly the same time.
            if not use_immediate:
                await asyncio.sleep(0)

            # Immediate dispatch processes one arrival and yields to HTTP requests.
            # Grouped mode retains the fixed 32-event collection control.
            while len(events) < (1 if use_immediate else 32):
                try:
                    events.append(queue.get_nowait())
                except asyncio.QueueEmpty:
                    break

            for kind, obj in events:

                # --------------------------------------------------
                # Old pipelined path: entire n-way parent arrived.
                # --------------------------------------------------
                if kind == "parent_result":
                    res: AsyncGenResult = obj

                    done_producers += 1
                    gen_results[res.req_idx] = res

                    if res.error is not None:
                        print(
                            f"[pipeline] request "
                            f"{res.req_idx} failed: "
                            f"{res.error}"
                        )
                        continue

                    for j, child_text in enumerate(
                        list(res.texts)
                    ):
                        child_arrivals_rel.append(
                            res.t_arrival - round_t0
                        )

                        prepare_complete_child(
                            res.req_idx,
                            j,
                            child_text,
                            res.t_arrival,
                        )
                        if use_immediate:
                            await asyncio.sleep(0)

                # --------------------------------------------------
                # New path: ONE streamed sibling finished.
                # --------------------------------------------------
                elif kind == "child":
                    child: AsyncChildResult = obj
                    req_idx = child.req_idx

                    if stream_send[req_idx] is None:
                        stream_send[req_idx] = child.t_send
                        stream_seed[req_idx] = child.seed

                    if child.error is not None:
                        stream_error[req_idx] = child.error
                        print(
                            f"[pipeline/stream] "
                            f"request={req_idx} "
                            f"choice={child.choice_idx} "
                            f"error={child.error}"
                        )
                        continue

                    j = int(child.choice_idx)

                    if j < 0 or j >= n_choices:
                        raise RuntimeError(
                            f"Invalid streamed choice index "
                            f"req={req_idx} choice={j} "
                            f"n={n_choices}"
                        )

                    stream_texts[req_idx][j] = child.text
                    stream_lp[req_idx][j] = child.token_logprobs
                    stream_toks[req_idx][j] = child.tokens
                    stream_seen[req_idx].add(j)

                    child_arrivals_rel.append(
                        child.t_arrival - round_t0
                    )

                    # THIS IS THE KEY CHANGE:
                    # PRM item enters the queue as soon as this sibling
                    # finishes, without waiting for remaining siblings.
                    prepare_complete_child(
                        req_idx,
                        j,
                        child.text,
                        child.t_arrival,
                    )

                elif kind == "prm_done":
                    score_tasks.remove(obj)
                    obj.result()  # Propagate scoring errors immediately.

                elif kind == "stream_error":
                    req_idx = int(obj["req_idx"])
                    stream_error[req_idx] = obj["error"]

                    print(
                        f"[pipeline/stream] "
                        f"request={req_idx} "
                        f"error={obj['error']}"
                    )

                elif kind == "stream_done":
                    req_idx = int(obj["req_idx"])

                    stream_done[req_idx] = float(
                        obj["t_done"]
                    )

                    done_producers += 1

                else:
                    raise RuntimeError(
                        f"Unknown pipeline queue event: {kind}"
                    )

            if use_immediate:
                await asyncio.sleep(0)

            # Grouped baseline only. Immediate requests never await a group join.
            if pending_items:
                await flush_prm()

        # Safety: nothing should remain, but flush if it does.
        if pending_items:
            await flush_prm()

    try:
        if use_immediate:
            import aiohttp
            prm_session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=incremental_scorer.timeout_s),
                # Avoid reusing a keep-alive socket closed by the PRM server.
                connector=aiohttp.TCPConnector(limit=0, limit_per_host=0, force_close=True),
            )
        consumer_task = asyncio.create_task(consume())
        tasks = producer_tasks + [consumer_task]
        # Observe scoring failures immediately, even while generation continues.
        await asyncio.gather(*tasks)
    finally:
        # Also runs on scoring failure, producer failure, and cancellation.
        cleanup_tasks = producer_tasks + list(score_tasks)
        if "consumer_task" in locals():
            cleanup_tasks.append(consumer_task)
        for task in cleanup_tasks:
            if not task.done():
                task.cancel()
        try:
            await asyncio.gather(*cleanup_tasks, return_exceptions=True)
        finally:
            sampler_stop.set()
            try:
                await sampler_task
            finally:
                if prm_session is not None:
                    await prm_session.close()

    # Overlapping HTTP latencies are NOT elapsed stage time. Use the union
    # of active call intervals, and report summed request time separately.
    prm_request_sum_s = sum(c["wall_s"] for c in prm_calls)
    busy_end = 0.0
    prm_busy_s = 0.0
    for call in sorted(prm_calls, key=lambda c: c["t_start_rel"]):
        start = call["t_start_rel"]
        end = start + call["wall_s"]
        prm_busy_s += max(0.0, end - max(start, busy_end))
        busy_end = max(busy_end, end)
    if use_immediate and prm_request_sum_s > 0:
        # Controller accounting stays amortized wall time, not sum latency.
        for key in prm_time_cache:
            prm_time_cache[key] *= prm_busy_s / prm_request_sum_s

    # --------------------------------------------------------------
    # Reconstruct normal AsyncGenResult objects for PHASE 3.
    # --------------------------------------------------------------

    if use_stream:
        for req_idx in range(n_req):
            t_send = (
                stream_send[req_idx]
                if stream_send[req_idx] is not None
                else round_t0
            )

            t_arr = (
                stream_done[req_idx]
                if stream_done[req_idx] is not None
                else time.monotonic()
            )

            err = stream_error[req_idx]

            if (
                len(stream_seen[req_idx]) != n_choices
                and err is None
            ):
                err = (
                    f"stream completed with "
                    f"{len(stream_seen[req_idx])}/"
                    f"{n_choices} finished choices"
                )

            gen_results[req_idx] = AsyncGenResult(
                texts=list(stream_texts[req_idx]),
                time_llm_forward_s=t_arr - t_send,
                token_logprobs=list(stream_lp[req_idx]),
                tokens=list(stream_toks[req_idx]),
                req_idx=req_idx,
                t_send=t_send,
                t_arrival=t_arr,
                seed=stream_seed[req_idx],
                error=err,
                usage_completion_tokens=None,
            )

    round_t1 = time.monotonic()
    if profile_child_readiness:
        errors = [r.error for r in gen_results if r is not None and r.error]
        if errors or len(gen_toks_cache) != n_req * n_choices:
            raise RuntimeError(f"Incomplete profiling round {round_id}: {errors}; "
                               f"resolved {len(gen_toks_cache)}/{n_req*n_choices} children")
        for i, result in enumerate(gen_results):
            result.source_children = [dict(source_round_id=round_id,
                source_req_idx=i, source_child_idx=j) for j in range(n_choices)]
    round_wall = round_t1 - round_t0

    parent_done_rel = sorted(
        (
            r.t_arrival - round_t0
            for r in gen_results
            if r is not None
        )
    )

    child_arrivals_rel = sorted(
        child_arrivals_rel
    )

    last_generation_done_rel = (
        parent_done_rel[-1]
        if parent_done_rel
        else 0.0
    )

    round_stats = {
        "round_wall_s": round_wall,
        "num_requests": n_req,
        "stream_children": use_stream,
        "prm_dispatch_mode": prm_dispatch_mode,
        "prm_active_max": active_max if use_immediate else None,
        "prm_ready_queue_max": ready_max,
        "prm_request_sum_s": prm_request_sum_s,
        "prm_arrival_to_dispatch_sum_s": (
            sum(c.get("arrival_to_dispatch_sum_s", c.get("arrival_to_dispatch_s", 0.0))
                for c in prm_calls)
        ),
        "prm_ready_wait_sum_s": (
            sum(c.get("ready_wait_sum_s", c.get("ready_wait_s", 0.0)) for c in prm_calls)
        ),
        "prm_microbatch_max": None if use_immediate else int(prm_microbatch_max),
        "arrival_drain_max": 1 if use_immediate else 32,

        # CHILD availability -- this is what matters for streaming.
        "child_arrival_ts_rel_sorted": child_arrivals_rel,
        "first_child_arrival_rel_s": (
            child_arrivals_rel[0]
            if child_arrivals_rel
            else None
        ),
        "last_child_arrival_rel_s": (
            child_arrivals_rel[-1]
            if child_arrivals_rel
            else None
        ),

        # Preserve old names for your existing analysis scripts.
        "arrival_ts_rel_sorted": child_arrivals_rel,
        "first_arrival_rel_s": (
            child_arrivals_rel[0]
            if child_arrivals_rel
            else None
        ),
        "last_arrival_rel_s": (
            child_arrivals_rel[-1]
            if child_arrivals_rel
            else None
        ),

        # Whole n-way request completion.
        "parent_done_ts_rel_sorted": parent_done_rel,
        "last_generation_done_rel_s": last_generation_done_rel,

        # PRM timing.
        "prm_busy_s": prm_busy_s,
        "prm_calls": prm_calls,

        # Only PRM work that remains after all generation has finished.
        "prm_tail_s": max(
            0.0,
            round_wall - last_generation_done_rel,
        ),

        "prm_share_serialized_equiv": (
            prm_busy_s / round_wall
            if round_wall > 0
            else None
        ),

        # PRM contention.
        "queue_depth_samples": queue_depth_samples,
        "queue_depth_max": max(
            (d for _, d in queue_depth_samples),
            default=0,
        ),
        "queue_depth_mean": (
            mean(
                [
                    d
                    for _, d in queue_depth_samples
                ]
            )
            if queue_depth_samples
            else 0.0
        ),

        "per_request": [
            {
                "req_idx": r.req_idx,
                "t_send_rel": r.t_send - round_t0,
                "t_arrival_rel": r.t_arrival - round_t0,
                "gen_wall_s": r.time_llm_forward_s,
                "seed": r.seed,
                "n_children": len(r.texts),
                "error": r.error,
            }
            for r in gen_results
            if r is not None
        ],
    }

    if profile_child_readiness:
        # Keyed PRM intervals already reconstruct child arrival and readiness.
        # Add only the missing clock anchor; do not duplicate per-child events.
        round_stats["source_round_start_monotonic"] = round_t0

    return (
        gen_results,
        gen_toks_cache,
        prm_score_cache,
        prm_incr_cache,
        prm_chars_cache,
        prm_time_cache,
        round_stats,
    )


def run_round_sync(*args, **kwargs):
    return asyncio.run(
        _round_with_cleanup(*args, **kwargs)
    )


async def _round_with_cleanup(
    backend,
    *args,
    **kwargs,
):
    try:
        return await run_round(
            backend,
            *args,
            **kwargs,
        )
    finally:
        # asyncio.run creates a fresh loop for each round, therefore the
        # session must not survive that loop.
        await backend.close()

# PRM_IMMEDIATE_PATCH_VERSION = 1
