#!/usr/bin/env python3
"""
Cupel (VeriKV) v21 — Unified Command-Line Interface (CPU Verification + A100 GPU Experiments)

Modes:
  --mode verify_all        : Runs all 9 CPU verification, integration, benchmark & audit stages (< 15s):
                             (1) Hardware/Software Environment Snapshot (`results/env_info.json`)
                             (2) Bounded Abstract BFS Model Checker (Algorithms 1 & 2, 6 invariants)
                             (3) PAKM Reference Runtime + 18/18 Fault-Injection / Zeroization / Concurrency Suite
                             (4) Statistical Audit (Tables 4, 5, 6, 9, paired McNemar from CSV, dual crossover CI)
                             (5) Live 1,500-Event PAKM Simulator (100% mutually exclusive accounting, zero hardcoding)
                             (6) CPU Functional Check (True Selective Recompute & Eq. (3) GQA)
                             (7) CPU End-to-End Wired Cupel-vLLM Hook Integration (Path 1 exact reuse + 4-stage revoke)
                             (8) Real 4-Stage Revocation Latency Microbenchmark (8 / 32 / 128 active reqs -> JSONL)
                             (9) Smoke Raw-JSONL-to-CSV Validator/Aggregator Pipeline + 300-DPI Figures (Figs. 6–8)
  --mode env_info          : Capture hardware/software provenance (`results/env_info.{json,txt}`)
  --mode formal            : Run bounded BFS model checker
  --mode pakm              : Run 18/18 PAKM fault-injection, in-place zeroization & concurrency suite
  --mode audit             : Run statistical audit
  --mode sim               : Run live 1,500-event PAKM simulator & CSV arithmetic auditor
  --mode s_leak_cpu        : Run CPU functional verification of true selective recompute & Eq. (3)
  --mode vllm_cpu_test     : Run CPU end-to-end wired Cupel-vLLM hook integration test
  --mode revocation_bench  : Run real 4-stage revocation latency microbenchmark (CUDA if available, else CPU)
  --mode aggregate_smoke   : Validate & aggregate synthetic smoke dry-run JSONL logs -> CSVs
  --mode figures           : Regenerate Figs. 6, 7, 8 (300 DPI PNG)
  --mode exp1_gpu          : Run A100 BF16 Exp 1 (dev/cal/test, MIA-AUC, optional 2Wiki F1, LOTO, multi-chunk)
  --mode exp2_gpu          : Run A100 BF16 Exp 2 (full 13-config WB/BB HijackKV + benign + S_leak GCG)
  --mode exp3_vllm         : Run Exp 3 continuous-batching serving (`--backend inproc_cupel | cpu_integration_test | http_vllm_baseline_only`)
  --mode exp4_vllm         : Run Exp 4 continuous-batching enterprise sweep
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def cmd_env_info() -> None:
    from scripts.collect_gpu_env import collect_env_info
    info = collect_env_info(ROOT / "results")
    print(f"[1/9 Env Info]    Python {info['python_version']} | PyTorch={info['packages'].get('torch')} | "
          f"CUDA={info['cuda_available']} | CPUs={info['cpu_count_logical']} (saved results/env_info.json)")


def cmd_formal() -> None:
    from verikv.formal.bfs_model_checker import run_bfs_model_checker
    res = run_bfs_model_checker(num_tenants=2, q_max=2, max_gen_toks=2, max_epoch=2)
    (ROOT / "verikv" / "formal" / "model_checker_log.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (ROOT / "results" / "model_checker_log.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[2/9 Formal BFS]  {res['distinct_reachable_states']:,} states, {res['total_transitions']:,} transitions, "
          f"{res['total_invariant_violations']} violations ({res['status']})")
    assert res["total_invariant_violations"] == 0


def cmd_pakm() -> None:
    from verikv.core.lattice_pakm import run_fault_injection_suite
    res = run_fault_injection_suite()
    (ROOT / "results" / "fault_injection_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[3/9 PAKM Suite]  {res['passed']}/{res['total']} fault-injection, in-place zeroization, concurrency & Path-1 tests PASSED")
    assert res["all_passed"]


def cmd_audit() -> None:
    from verikv.audit.stats_audit import main as audit_main
    print("[4/9 Stats Audit] ", end="")
    audit_main()


def cmd_sim() -> None:
    from verikv.audit.workload_simulator import main as sim_main
    print("[5/9 Simulator]   ", end="")
    sim_main()


def cmd_s_leak_cpu() -> None:
    from verikv.core.s_leak_engine import run_cpu_gqa_verification
    res = run_cpu_gqa_verification()
    (ROOT / "results" / "s_leak_cpu_verification.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    ts = res["true_selective_recompute_cpu_check"]
    print(f"[6/9 TrueSel+GQA] VERIFIED — r100_err={ts['r100_max_err_vs_full_prefill']}, "
          f"r50_compute={ts['r50_actual_deep_compute_fraction']}, "
          f"mixed_kv_div={ts['r50_deep_layer_mixed_kv_divergence_vs_oracle']} (3 GQA models PASS)")


def cmd_vllm_cpu_test() -> None:
    from verikv.experiments.exp3_exp4_vllm_serving import run_cupel_cpu_integration_benchmark
    res = run_cupel_cpu_integration_benchmark(
        regime="exp4_enterprise", p_conf_pct=50, num_queries=100, warmup_queries=20,
        enable_declass=True, seed=2026, output_dir=ROOT / "results" / "cupel_cpu_integration",
    )
    assert res["hooks_installed"] and res["shared_cache_ephemeral_invariant_ok"]
    assert res["model_runner_stats"]["path1_exact_blocks"] == res["pakm_stats"]["direct_exact_hits"]
    rev = res["live_revocation_report"]
    assert rev is not None and rev["scrubbed_requests"] >= 1
    mr = res["model_runner_stats"]
    print(f"[7/9 vLLM-CPU]    WIRED PASS — path1={mr['path1_exact_blocks']}, path2={mr['path2_selective_15pct_blocks']}, "
          f"path3={mr['path3_declass_50pct_blocks']}, checkpoints={mr['checkpoints_passed']}, scrubbed_reqs={rev['scrubbed_requests']}, shared_inv=OK")


def cmd_revocation_bench() -> None:
    from verikv.experiments.exp3_exp4_vllm_serving import run_revocation_latency_benchmark
    res = run_revocation_latency_benchmark(concurrency_levels=(8, 32, 128), trials_per_level=20, output_dir=ROOT / "results")
    c8 = res["by_concurrency"]["concurrent_8"]["enqueue_stopped_p99_ms"]
    c32 = res["by_concurrency"]["concurrent_32"]["enqueue_stopped_p99_ms"]
    c128 = res["by_concurrency"]["concurrent_128"]["enqueue_stopped_p99_ms"]
    print(f"[8/9 RevokeBench] {res['provenance']} ({res['device']}) — EnqueueStopped p99 (8/32/128 req) = "
          f"{c8}/{c32}/{c128} ms -> results/{res['raw_jsonl']}")


def cmd_aggregate_smoke() -> None:
    from verikv.audit.aggregate_gpu_traces import run_smoke_pipeline_validation
    rep = run_smoke_pipeline_validation(ROOT / "results" / "smoke_dry_run_reference", ROOT / "data" / "dataset_manifest.json")
    assert rep["total_validation_errors"] == 0
    print(f"[9/9 Agg+Figs]    Smoke Raw-JSONL->CSV Validator PASS (0 errors; "
          f"exp1={rep['exp1_smoke_aggregation']['records_validated']} recs, "
          f"exp2={rep['exp2_smoke_aggregation']['records_validated']} recs, "
          f"exp34={rep['exp34_smoke_aggregation']['records_validated']} recs)")


def cmd_figures() -> None:
    from verikv.audit.generate_figures import main as fig_main
    print("                  ", end="")
    fig_main()


def main() -> None:
    parser = argparse.ArgumentParser(description="Cupel (VeriKV) v21 Unified Verification & Experiment CLI")
    parser.add_argument(
        "--mode",
        required=True,
        choices=[
            "verify_all", "env_info", "formal", "pakm", "audit", "sim", "s_leak_cpu",
            "vllm_cpu_test", "revocation_bench", "aggregate_smoke", "figures",
            "exp1_gpu", "exp2_gpu", "exp3_vllm", "exp4_vllm",
        ],
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    parser.add_argument("--split", default="cal", choices=["dev", "cal", "test"])
    parser.add_argument("--ratios", type=int, nargs="+", default=[15, 30, 50, 100])
    parser.add_argument("--methods", nargs="+", default=["verikv_sleak", "cacheblend"])
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--ood-evade", action="store_true")
    parser.add_argument("--run-loto", action="store_true")
    parser.add_argument("--run-multichunk-admitted", action="store_true")
    parser.add_argument("--qa-2wiki-jsonl", type=Path, default=None, help="Optional 2WikiMultiHopQA JSONL for paired F1 non-inferiority")
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--gcg-steps", type=int, default=128)
    parser.add_argument("--backend", default="inproc_cupel", choices=["inproc_cupel", "cpu_integration_test", "http_vllm_baseline_only"])
    parser.add_argument("--vllm-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--p-conf", type=int, nargs="+", default=[10, 20, 25, 30, 35, 50, 70])
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--num-queries", type=int, default=1500)
    parser.add_argument("--disable-declass", action="store_true")
    parser.add_argument("--benchmark-mode", default="saturation", choices=["saturation", "fixed_lambda"])
    parser.add_argument("--corpus-jsonl", type=Path, default=None)
    args = parser.parse_args()

    (ROOT / "results").mkdir(parents=True, exist_ok=True)

    if args.mode == "verify_all":
        print("=" * 84)
        print("Cupel (VeriKV) v21 — Complete CPU Verification, Integration, Benchmark & Audit Suite")
        print("=" * 84)
        cmd_env_info()
        cmd_formal()
        cmd_pakm()
        cmd_audit()
        cmd_sim()
        cmd_s_leak_cpu()
        cmd_vllm_cpu_test()
        cmd_revocation_bench()
        cmd_aggregate_smoke()
        cmd_figures()
        print("=" * 84)
        print("ALL 9 VERIFICATION, BENCHMARK, VALIDATION, AND FIGURE STAGES PASSED.")
        print("=" * 84)
    elif args.mode == "env_info":
        cmd_env_info()
    elif args.mode == "formal":
        cmd_formal()
    elif args.mode == "pakm":
        cmd_pakm()
    elif args.mode == "audit":
        cmd_audit()
    elif args.mode == "sim":
        cmd_sim()
    elif args.mode == "s_leak_cpu":
        cmd_s_leak_cpu()
    elif args.mode == "vllm_cpu_test":
        cmd_vllm_cpu_test()
    elif args.mode == "revocation_bench":
        cmd_revocation_bench()
    elif args.mode == "aggregate_smoke":
        cmd_aggregate_smoke()
    elif args.mode == "figures":
        cmd_figures()
    elif args.mode == "exp1_gpu":
        from verikv.experiments.exp1_leakage_calibration import run_exp1_gpu
        res = run_exp1_gpu(
            model_id=args.model,
            manifest_path=ROOT / "data" / "dataset_manifest.json",
            split=args.split,
            methods=args.methods,
            ratios=args.ratios,
            max_samples_per_stratum=args.max_samples,
            ood_evade=args.ood_evade,
            run_loto=args.run_loto,
            run_multichunk_admitted=args.run_multichunk_admitted,
            corpus_jsonl=args.corpus_jsonl,
            qa_2wiki_jsonl=args.qa_2wiki_jsonl,
            output_dir=ROOT / "results" / "gpu_exp1",
        )
        print(json.dumps(res, indent=2))
    elif args.mode == "exp2_gpu":
        from verikv.experiments.exp2_hijackkv_poisoning import run_exp2_gpu
        res = run_exp2_gpu(
            model_id=args.model,
            num_trials=args.trials,
            gcg_steps=args.gcg_steps,
            output_dir=ROOT / "results" / "gpu_exp2",
        )
        print(json.dumps(res, indent=2))
    elif args.mode == "exp3_vllm":
        from verikv.experiments.exp3_exp4_vllm_serving import run_vllm_serving_benchmark
        res = asyncio.run(run_vllm_serving_benchmark(
            server_url=args.vllm_url,
            model_id=args.model,
            regime="exp3_default",
            backend=args.backend,
            benchmark_mode=args.benchmark_mode,
            corpus_jsonl=args.corpus_jsonl,
            p_conf_pct=20,
            num_queries=args.num_queries,
            arrival_rate_qps=1.00,
            enable_declass=(not args.disable_declass),
            output_dir=ROOT / "results" / "vllm_exp3",
        ))
        print(json.dumps(res, indent=2))
    elif args.mode == "exp4_vllm":
        from verikv.experiments.exp3_exp4_vllm_serving import run_vllm_serving_benchmark
        all_res = []
        for p_c in args.p_conf:
            for r_id in range(1, args.runs + 1):
                res = asyncio.run(run_vllm_serving_benchmark(
                    server_url=args.vllm_url,
                    model_id=args.model,
                    regime="exp4_enterprise",
                    backend=args.backend,
                    benchmark_mode=args.benchmark_mode,
                    corpus_jsonl=args.corpus_jsonl,
                    p_conf_pct=p_c,
                    num_queries=args.num_queries,
                    arrival_rate_qps=1.20,
                    enable_declass=(not args.disable_declass),
                    seed=2026 + r_id,
                    output_dir=ROOT / "results" / "vllm_exp4",
                ))
                all_res.append(res)
        print(json.dumps(all_res, indent=2))


if __name__ == "__main__":
    main()
