
import argparse
import math

import yaml

import json

import os

import torch

import time

from transformers import AutoTokenizer
#from src.prm.genprm_verifier import GenPRMVerifier

#from tot_harness.backend_vllm import VLLMBackend
from tot_harness.embedder_backend import VLLMEmbedder
from tot_harness.backend_vllm import VLLMBackend as VLLMBackend
from tot_harness.batched_controller import run_batched_tot
from tot_harness.voting import ALL_METHODS
from tot_harness.scorer_prm import PRMScorer 
from src.prm.vllm_shepherd_incremental import VLLMShepherdIncremental

# A simple wrapper if you don't have a specific TokenCounter class

class SimpleTokenCounter:

    def __init__(self, model_name, strict=False):

        try:

            self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

        except Exception as exc:

            if strict:
                raise RuntimeError(f"Profiling requires the generator tokenizer: {model_name}") from exc

            print("Warning: Could not load specific tokenizer. using 'gpt2' as fallback.")
            self.tokenizer = AutoTokenizer.from_pretrained("gpt2")


    def count_generated_tokens_delta(self, prompt, completion):

        return len(self.tokenizer.encode(completion, add_special_tokens=False))

    def count_prompt_tokens(self, prompt: str) -> int:
        return len(self.tokenizer.encode(prompt, add_special_tokens=False)) 


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--vllm_url", default="http://127.0.0.1:18000")

    parser.add_argument("--batch_problems", type=int, default=15, help="Concurrent problems")

    parser.add_argument("--batch_width", type=int, default=4, help="Nodes per problem per step")

    parser.add_argument("--metrics_url", default=None, help="Prometheus /metrics endpoint (e.g. http://127.0.0.1:18000/metrics). ""If not set, will use --vllm_url + '/metrics'.")
    parser.add_argument("--budget_new_tokens", type=int, default=12000,
                    help="Override dpts_config.max_new_tokens for budget sweeps")

    parser.add_argument("--budget_seconds", type=float, default=None,
                    help="Per-problem wall-clock cap; 0 explicitly disables it")
    parser.add_argument("--stopping_rule", choices=["legacy", "dpts_confidence", "dpts_relaxed", "candidate_count"], default="legacy",
                    help="dpts_confidence: compare selected-parent PRM with best completed-candidate PRM before expansion")
    parser.add_argument("--stop_min_candidates", type=int, default=20,
                    help="Minimum completed candidates before confidence stopping is eligible; not a candidate cap")
    parser.add_argument("--stop_score_margin", type=float, default=0.02,
                    help="dpts_relaxed only: absolute PRM gap allowed after the candidate minimum")
    parser.add_argument("--profile_max_rounds", type=int, default=0,
                    help="Explicit workload safety limit in completed rounds; 0 disables")
    parser.add_argument("--parent_pending_gate", choices=["off", "on"], default="off",
                    help="Prototype one-expansion-in-flight gate; full-wait profiling uses off")
    parser.add_argument("--profile_child_readiness", action="store_true",
                    help="Link existing keyed PRM timings to committed children on the native full-wait path")

    parser.add_argument("--disable_metrics", action="store_true",help="Disable vLLM /metrics polling (avoid 503 during warmup)")
    parser.add_argument("--dataset_path", default=None,
                    help="Override dataset slice_path from config")
    parser.add_argument("--embed_url", default=None)
    parser.add_argument("--embed_model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--model_id", default=None,
                    help="Override generator model_id from config")
    parser.add_argument("--branch_width", type=int, default=2)
    parser.add_argument(
                    "--adaptive_locality_overlap_target",
                    type=float,
                    default=0.8,
                    help="Target overlap for adaptive locality control. Default: 0.8.",
                )
    parser.add_argument("--discover_width", type=int, default=None)
    parser.add_argument("--discover_branching", type=int, default=None)
    parser.add_argument("--diversify_width", type=int, default=None)
    parser.add_argument("--diversify_branching", type=int, default=None)
    parser.add_argument(
        "--pipelined",
        action="store_true",
        help="Per-request async generation with PRM scoring overlapped inside each round",
    )
    parser.add_argument(
        "--pipeline_max_concurrency",
        type=int,
        default=128,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base seed; per-request seeds are derived from it",
    )
    parser.add_argument(
        "--prm_mode",
        choices=["full", "incremental"],
        default="full",
    ) 
    parser.add_argument(
        "--prm_url",
        default=os.environ.get("PRM_VLLM_URL", "http://127.0.0.1:18001"),
    )

    parser.add_argument(
        "--prm_incremental_workers",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--node_boundary",
        choices=["step", "token"],
        default="step",
        help="How one tree node is terminated",
    )

    parser.add_argument(
        "--node_tokens",
        type=int,
        default=100,
        help="Per-node generation cap when --node_boundary token",
    )
    parser.add_argument(
        "--stream_children",
        action="store_true",
        help="Stream finished n-way choices to the pipeline as soon as each finishes",
    )


    parser.add_argument("--max_problems", type=int, default=50)
    parser.add_argument("--prm_dispatch_mode", choices=["grouped", "immediate"], default=None)
    parser.add_argument("--early_round_close_fraction", type=float, default=0.0,
        help="0: existing barrier; (0,1]: opt-in scored-fraction close with straggler carry-over")
    parser.add_argument("--online_rule_engine", action="store_true",
        help="Use the persistent executor, including for the matched full-wait baseline")
    parser.add_argument("--rule1", action="store_true", help="Exact certificate for the comparator selected by --rule1_mode")
    parser.add_argument("--rule1_mode", choices=["controller","prm"],default="controller",
        help="prm: shared new-child PRM gate; controller disagreement is measured, not forbidden")
    parser.add_argument("--refill_mode",choices=["round","incremental"],default="round",
        help="incremental: admit a PRM prefix fitting free B-child slots using Rule 1 or Rule 2")
    parser.add_argument("--resource_cap",type=int,default=0,
        help="Outstanding children through PRM readiness; 0 derives max phase W*B, the minimum supported cap")
    parser.add_argument("--rule2", action="store_true", help="Empirical risk heuristic for --rule1_mode; not an exact bound")
    parser.add_argument("--rule2_delta", type=float, default=0.5,
        help="PRM mode: estimated boundary-crossing count budget; 0 disables Rule 2")
    args = parser.parse_args()
    if args.prm_dispatch_mode is None:
        args.prm_dispatch_mode = "immediate" if args.prm_mode == "incremental" else "grouped"
    if args.max_problems < 1:
        parser.error("--max_problems must be positive")
    if args.stop_min_candidates < 1:
        parser.error("--stop_min_candidates must be positive")
    if not math.isfinite(args.stop_score_margin) or not 0 <= args.stop_score_margin <= 1:
        parser.error("--stop_score_margin must be finite and in [0, 1]")
    if args.profile_max_rounds < 0:
        parser.error("--profile_max_rounds must be nonnegative")
    if args.profile_max_rounds and args.stopping_rule == "legacy":
        parser.error("--profile_max_rounds is only for confidence profiling")
    if args.budget_seconds is not None and (not math.isfinite(args.budget_seconds) or args.budget_seconds < 0):
        parser.error("--budget_seconds must be finite and nonnegative; 0 disables it")
    if args.budget_seconds == 0 and args.stopping_rule not in ("dpts_confidence", "dpts_relaxed", "candidate_count"):
        parser.error("An uncapped run requires --stopping_rule dpts_confidence")
    if args.prm_dispatch_mode == "immediate" and (args.prm_mode != "incremental" or not args.pipelined):
        parser.error("--prm_dispatch_mode immediate requires --pipelined --prm_mode incremental")
    if not math.isfinite(args.early_round_close_fraction) or not 0 <= args.early_round_close_fraction <= 1:
        parser.error("--early_round_close_fraction must be between 0 and 1")
    if args.early_round_close_fraction and (
            args.batch_problems != 1 or not args.stream_children
            or args.prm_dispatch_mode != "immediate"
            or args.budget_seconds is None or not math.isfinite(args.budget_seconds)
            or args.budget_seconds <= 0):
        parser.error("Early-close prototype requires --batch_problems 1 --stream_children, immediate incremental PRM, and positive --budget_seconds")
    if 0 < args.early_round_close_fraction < 1 and args.parent_pending_gate == "off":
        parser.error("Gate-off is supported for full wait only; fractional carry-over needs submission-time expansion reservations first")
    if args.stopping_rule in ("dpts_confidence", "dpts_relaxed") and args.early_round_close_fraction:
        parser.error("Confidence stopping is currently supported on the native full-wait path (fraction 0)")
    if args.profile_child_readiness and (not args.pipelined or not args.stream_children
            or args.prm_dispatch_mode != "immediate" or args.early_round_close_fraction or args.disable_metrics):
        parser.error("Readiness profiling requires metrics, native full wait, --pipelined --stream_children and immediate incremental PRM")
    if not math.isfinite(args.rule2_delta) or args.rule2_delta < 0:
        parser.error("--rule2_delta must be finite and nonnegative")
    if args.resource_cap < 0:
        parser.error("--resource_cap must be nonnegative")
    if args.refill_mode == 'incremental' and args.rule1_mode != 'prm':
        parser.error("Incremental refill requires --rule1_mode prm")
    args.online_rule_engine = args.online_rule_engine or args.rule1 or args.rule2
    if args.online_rule_engine and (not args.pipelined or not args.stream_children
            or args.prm_mode != "incremental" or args.prm_dispatch_mode != "immediate"
            or args.batch_problems != 1 or args.parent_pending_gate != "off"
            or args.early_round_close_fraction or args.profile_child_readiness):
        parser.error("Online rules require one problem, streamed immediate incremental PRM, gate off, and no fraction/profile hook")
    if args.online_rule_engine and args.stopping_rule != "candidate_count":
        parser.error("This online smoke test requires --stopping_rule candidate_count")


    # Load Config

    EXP_ROOT = os.environ.get("EXP_ROOT", ".")

    config_path = os.path.join(EXP_ROOT, os.environ.get("PRM_CONFIG", "configs/contract/dpts_match.yaml"))

    

    # Load raw yaml

    raw_cfg = yaml.safe_load(open(config_path))
    dataset_cfg = raw_cfg["dataset"].copy()
    if args.dataset_path is not None:
        dataset_cfg["slice_path"] = args.dataset_path

    




    cfg = {
        "pipeline": {
            "prm_dispatch_mode": args.prm_dispatch_mode,
            "early_round_close_fraction": args.early_round_close_fraction,
            "parent_pending_gate": args.parent_pending_gate == "on",
            "profile_child_readiness": args.profile_child_readiness,
            "online_rule_engine": args.online_rule_engine,
            "rule1": args.rule1, "rule2": args.rule2, "rule2_delta": args.rule2_delta,
            "rule1_mode": args.rule1_mode,
            "refill_mode": args.refill_mode,"resource_cap": args.resource_cap,
        },

        "dpts_config": {

            "tree_width": args.batch_width,

            "tree_depth": raw_cfg.get("max_depth", 64),

            "max_rollout": 20, # Legacy summary field; the controller does not enforce this cap.

            "max_step_time": (float(args.budget_seconds) if args.budget_seconds is not None else 5000.0),

            "max_new_tokens": int(args.budget_new_tokens) if args.budget_new_tokens is not None else 3000,

            "voting_method": "all",

            "branch_width": args.branch_width,
            "pre_candidate_branch_width": args.branch_width,
            "post_candidate_branch_width": args.branch_width,

            "num_branch": raw_cfg.get("sampling", {}).get("n", 4),
            "depth_bonus_mode": "until_first_candidate", "alpha_depth": 0.8, 
            "priority_mode": "prm_nll_hybrid",
            "nll_lambda": 0.0,
            "nll_norm_mode": "welford_global",
            "nll_token_filter_mode": "math_tokens",
            "logprobs_required": False,
            "post_candidate_branch_width": 1,
            "max_expansions_per_node": 20,
            "post_candidate_sampling_enabled": False,
            "post_candidate_sampling_top_m": 10,
            "post_candidate_sampling_tau": 0.3,
            "locality_penalty_enabled": False,
            "locality_penalty_lambda": 0.3,
            "locality_penalty_anchor_depth": 5,
            "locality_penalty_recent_k": 1,
            "depth_guardrail_enabled": False,
            "depth_guardrail_delta": 3,
            "depth_guardrail_use_first_candidate": False,
            "adaptive_locality_enabled": True,
            "adaptive_locality_top_m": int(os.environ.get("SEARCH_TOP_M", "10")),
            "adaptive_locality_lambda_init": 0.2,
            "adaptive_locality_lambda_min": 0.0,
            "adaptive_locality_lambda_max": 1.0,
            "adaptive_locality_eta_up": 0.1,
            "adaptive_locality_eta_down": 0.05,
            "adaptive_locality_overlap_target": 0.8,

            "adaptive_depth_enabled": True,
            "adaptive_depth_mu_init": 0.2,
            "adaptive_depth_mu_min": 0.0,
            "adaptive_depth_mu_max": 1.0,
            "adaptive_depth_eta_up": 0.1,
            "adaptive_depth_eta_down": 0.05,

            "adaptive_branching_enabled": False,
            "adaptive_branch_probe_m0": 2,
            "adaptive_branch_mmax": 4,
            "adaptive_branch_tau": 1.5,
            "adaptive_branch_top_r": 2,
            "adaptive_branch_embed_truncate_chars": 800,

            "early_stop_dpts_style_enabled": False,
            "early_stop_t_star": 10,
            "early_stop_lambda_es": 0.8,
            "candidate_confidence_stop_enabled": args.stopping_rule in ("dpts_confidence", "dpts_relaxed"),
            "candidate_confidence_min_candidates": args.stop_min_candidates,
            "candidate_count_target": args.stop_min_candidates if args.stopping_rule == "candidate_count" else 0,
            "candidate_confidence_margin": args.stop_score_margin if args.stopping_rule == "dpts_relaxed" else 0.0,
            "profile_max_rounds": args.profile_max_rounds,
            "discover_width": args.discover_width if args.discover_width is not None else args.batch_width,
            "diversify_width": args.diversify_width if args.diversify_width is not None else args.batch_width,
            "discover_branching": (
                     args.discover_branching
                     if args.discover_branching is not None
                     else args.branch_width
                    ),
            "diversify_branching": (args.diversify_branching if args.diversify_branching is not None else args.branch_width ), 




        },

        "llm_config": {

            "temperature": 1,

            "top_p": 0.9,

            "max_new_tokens": 200, #safety cap now
            "stop": ["\n## Step"],

            **raw_cfg.get("generator", {}) # Override with yaml if present

        },

        "prm": raw_cfg["prm"],

        "dataset": dataset_cfg

    }

    if args.node_boundary == "step":
        # Current step-wise behavior.
        cfg["llm_config"]["max_new_tokens"] = 200
        cfg["llm_config"]["stop"] = ["\n## Step"]
        cfg["llm_config"]["include_stop_str_in_output"] = False

    elif args.node_boundary == "token":
        # Old token-boundary behavior.
        cfg["llm_config"]["max_new_tokens"] = int(args.node_tokens)
        cfg["llm_config"]["stop"] = []
        cfg["llm_config"]["include_stop_str_in_output"] = False

    print(
        f"[NODE BOUNDARY] mode={args.node_boundary} "
        f"max_new_tokens={cfg['llm_config']['max_new_tokens']} "
        f"stop={cfg['llm_config']['stop']}",
        flush=True,
    )

    print(f"[STOP] rule={args.stopping_rule} min_candidates={args.stop_min_candidates} "
          f"margin={cfg['dpts_config']['candidate_confidence_margin']} max_rounds={args.profile_max_rounds} "
          f"seconds_cap={cfg['dpts_config']['max_step_time'] or 'disabled'} "
          f"pending_parent_gate={args.parent_pending_gate}")

    overlap_target = float(args.adaptive_locality_overlap_target)
    cfg["dpts_config"]["adaptive_locality_overlap_target"] = overlap_target
    print(
            f"[CONFIG] adaptive_locality_overlap_target={overlap_target} "
            f"dpts_config={cfg['dpts_config'].get('adaptive_locality_overlap_target')} ",
            flush=True,
        )

    embedder = None
    need_embedder = (
        cfg["dpts_config"].get("adaptive_branching_enabled", False)
    )

    if need_embedder:
        embed_url = args.embed_url or args.vllm_url
        embedder = VLLMEmbedder(base_url=embed_url, model=args.embed_model)
        print(f"[EMBED] enabled url={embed_url} model={args.embed_model}")
    else:
        print("[EMBED] disabled")

    # Setup Backend (vLLM)

    model_id = args.model_id if args.model_id is not None else raw_cfg["generator"]["model_id"]
    cfg["llm_config"]["model_id"] = model_id

    backend = VLLMBackend(base_url=args.vllm_url, model=model_id)
    async_backend = None

    if getattr(args, "pipelined", False):
        from tot_harness.backend_vllm_async import AsyncVLLMBackend

        async_backend = AsyncVLLMBackend(
            base_url=args.vllm_url,
            model=model_id,
            max_concurrency=int(
                getattr(args, "pipeline_max_concurrency", 128)
            ),
            stream_children=bool(
                getattr(args, "stream_children", False)
            ),  
            base_seed=int(getattr(args, "seed", 42)),
        )

        print(
            "[PIPELINE] pipelined rounds enabled "
            "(per-request seeds, PRM overlap)"
        )


    # Setup Scorer (PRM)
    prm_cfg = cfg["prm"]

    prm_backend = prm_cfg.get(
        "backend",
        "math_shepherd",
    )

    if prm_backend == "math_shepherd_http":
        from tot_harness.scorer_prm_http import HFPRMHTTPClient

        scorer = HFPRMHTTPClient(
            base_url=args.prm_url,
        )

        print(
            f"[PRM] backend=math_shepherd_http "
            f"url={args.prm_url}",
            flush=True,
        )

    else:
        prm_device = prm_cfg.get(
            "device",
            "cuda:0",
        )

        scorer = PRMScorer(
            backend=prm_backend,
            prm_model_id=prm_cfg["model_id"],
            device=prm_device,
            prm_dtype=prm_cfg["prm_dtype"],
            step_tag=prm_cfg["step_tag"],
            good_token=prm_cfg["good_token"],
            bad_token=prm_cfg["bad_token"],
            aggregation=prm_cfg.get(
                "aggregation",
                "min",
            ),
            mini_step=False,
            prm_batch_size=int(
                prm_cfg.get(
                    "prm_batch_size",
                    8,
                )
            ),
        )
        print(
            f"[PRM] backend={prm_backend} "
            f"model={prm_cfg['model_id']}",
            flush=True,
        )


    incremental_scorer = None

    if args.prm_mode == "incremental":
        aggregation = prm_cfg.get("aggregation", "min")
        if aggregation != "min":
            raise ValueError(
                f"Incremental PRM currently requires aggregation='min'; got {aggregation!r}"
            )

        incremental_scorer = VLLMShepherdIncremental(
            model_id=prm_cfg["model_id"],
            base_url=args.prm_url,
            step_tag=prm_cfg.get("step_tag", "ки"),
            good_token=prm_cfg.get("good_token", "+"),
            bad_token=prm_cfg.get("bad_token", "-"),

            # Gate 0 result: concat failed 416/416 seams.
            ids_mode="retok",

            max_workers=args.prm_incremental_workers,
        )

        print(
            "[PRM] mode=incremental "
            "ids_mode=retok "
            f"url={args.prm_url} "
            f"good_id={incremental_scorer._good_id} "
            f"bad_id={incremental_scorer._bad_id} "
            f"workers={args.prm_incremental_workers}",
            flush=True,
        )
    else:
        print("[PRM] mode=full", flush=True)

    verifier = None
    vcfg = cfg["dpts_config"].get("verifier", {}) or {}
    if vcfg.get("enabled", False):
        v_device = vcfg.get("device", "cuda:1")
        verifier = GenPRMVerifier(
                model_id=vcfg["model_id"],
                device=v_device,
                dtype=vcfg.get("dtype", "bfloat16"),
                
            )
        print(f"[VERIFIER] enabled model={vcfg['model_id']} samples_per_candidate={vcfg.get('samples_per_candidate', 3)}")
    else:
        print("[VERIFIER] disabled")

    # --- NEW: TOKEN COUNTER ---

    token_counter = SimpleTokenCounter(model_id, strict=args.profile_child_readiness or args.online_rule_engine)


    # --- NEW: TRACE LOG FILE ---

    # This file is for the DETAILED step-by-step trace (events like expand, dead_child, etc.)

    out_dir = os.environ.get("TOT_OUT_DIR", os.path.join(EXP_ROOT, "runlogs"))

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "resolved_config.json"), "w") as resolved_f:
        json.dump({"args": vars(args), "cfg": cfg}, resolved_f, indent=2)

    

    timestamp = time.strftime("%Y%m%d_%H%M%S")

    trace_file_path = os.path.join(out_dir, f"batched_trace_{timestamp}.jsonl")

    log_f = open(trace_file_path, "w")

    print(f"Detailed traces will be streamed to: {trace_file_path}")

    metrics_url = None if args.disable_metrics else (args.metrics_url or (args.vllm_url.rstrip("/") + "/metrics"))

    agg_path = os.path.join(out_dir, f"result_aggregated_{timestamp}.jsonl")
    agg_f = open(agg_path, "w")
    agg_stats = {m: {"total_samples": 0, "correct_samples": 0, "no_match_samples": 0} for m in ALL_METHODS}

    batch_metrics_f = None
    if not args.disable_metrics:
        batch_metrics_path = os.path.join(out_dir, f"batch_metrics_{timestamp}.jsonl")
        batch_metrics_f = open(batch_metrics_path, "w")
        print(f"Batch metrics traces will be streamed to: {batch_metrics_path}")
        print(f"Using metrics URL: {metrics_url}")
    else:
        print("[METRICS] disabled")

    
    #Load Dataset
    TARGET_IDS = [
    "2","5","8","12","13","15","16","22","23","24","26","37","44","51","52",
    "65","79","74","84","85","96","97","101","102","103","104","105","109",
    "110","111","124","127","130","140","139","144","146","150","151","152",
    "155","157","163","165","169","171","174","176","180","185"
    ]

    TARGET_SET = set(TARGET_IDS)
    slice_path = os.path.join(EXP_ROOT, cfg["dataset"]["slice_path"])

    problems = []

    with open(slice_path) as f:

        for line in f:
            problems.append(json.loads(line))
            #obj = json.loads(line)
            #if obj.get("id") in TARGET_SET:
                #problems.append(obj)

    problems = problems[:args.max_problems]


    # RUN BATCHED SEARCH

    print(f"Starting Batch Search: {args.batch_problems} concurrent problems...")

    

    # Run the controller

    # Note: run_batched_tot now returns a list of summary dictionaries (not just state objects)

    summaries = run_batched_tot(

        backend=backend,

        scorer=scorer,

        token_counter=token_counter,

        problems=problems,

        cfg=cfg,

        log_f=log_f, # Passing the file handle
        agg_f=agg_f,
        agg_stats=agg_stats,

        batch_problems=args.batch_problems,
        batch_metrics_f=batch_metrics_f,
        metrics_url=metrics_url,
        async_backend=async_backend,
        verifier=verifier,
        embedder=embedder,
        incremental_scorer=incremental_scorer,
        prm_mode=args.prm_mode,

    )

    

    # Close the trace log

    log_f.close()
    if batch_metrics_f is not None:
        batch_metrics_f.close()
    

    # --- SAVE FINAL SUMMARIES ---

    # This matches your request to keep the final summary saving

    out_file = os.path.join(out_dir, f"batched_run_summary_{timestamp}.jsonl")

    

    print(f"Search complete. Saving summaries to {out_file}...")

    with open(out_file, "w") as f:

        for summary in summaries:

            # We are writing the summary dict returned by the new controller

            # It already contains id, question, final_answer, is_correct, etc.

            f.write(json.dumps(summary) + "\n")

    
    report = {}
    for m in ALL_METHODS:
        total = agg_stats[m]["total_samples"]
        corr = agg_stats[m]["correct_samples"]
        no_match = agg_stats[m]["no_match_samples"]
        acc = (corr / total) if total else 0.0
        report[m] = {
                "accuracy": acc,
                "total_samples": total,
                "correct_samples": corr,
                "no_match_samples": no_match,
            }
    print(json.dumps(report, indent=4))
    agg_f.close()
    # Optional: Print simple stats to console

    correct = sum(1 for s in summaries if s.get("is_correct"))

    total = len(summaries)

    print(f"\nFinal Results: {correct}/{total} ({(correct/total)*100:.1f}%) Correct")


if __name__ == "__main__":

    main()

# PRM_IMMEDIATE_PATCH_VERSION = 1
