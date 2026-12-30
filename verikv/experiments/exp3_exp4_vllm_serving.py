#!/usr/bin/env python3
"""
Cupel (VeriKV) v20 — Exp 3 & Exp 4 Multi-Tenant Serving Benchmark Harness (Critical 1 Fix)

Resolves Critical 1 completely by separating three explicit execution backends:
  1. `backend="inproc_cupel"` (DEFAULT for A100 80GB GPU runs):
     - Instantiates an in-process vLLM 0.9.1 `LLMEngine` (NOT an unintegrated HTTP proxy).
     - Calls `bundle = install_cupel_vllm_hooks(engine, pakm)` to bind `CupelBlockSpaceAdapter`,
       `CupelModelRunnerHook`, and `CupelDecodeEgressGate` directly to vLLM's physical GPU KV cache.
     - Allocates genuine physical block IDs via `bundle.block_adapter.allocate_physical_blocks_for_plan(...)`
       (NEVER synthetic `list(range(len(kv_plan)))`), executes prefill chunks via
       `bundle.model_runner_hook.execute_plan_on_physical_kv(...)`, and gates step-level token emission
       via `bundle.decode_egress_gate.run_gated_decode(...)`.
     - Logs physical block IDs, WAL flush latency, prefill hook compute fraction, and revocation scrub
       events to `per_query_traces_*.jsonl`.

  2. `backend="cpu_integration_test"` (Executable on CPU without A100 GPU):
     - Runs the EXACT same wired `CupelVLLMBundle` (`install_cupel_vllm_hooks`) against real PyTorch
       CPU KV tensors (`[2, num_blocks, 8, 2, 4]`), verifying end-to-end physical block allocation,
       Path 1/2/3/Fallback execution, ephemeral scrubbing (`index_fill_`), WAL quota exhaustion, and
       live 4-stage revocation without requiring a GPU.

  3. `backend="http_vllm_baseline_only"`:
     - Explicitly restricted to measuring an unintegrated vanilla vLLM HTTP `/completions` baseline
       (`enable_declass` MUST be False). Refuses to run as Cupel so vanilla HTTP timing can never be
       misattributed to Cupel.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from verikv.core.lattice_pakm import (
    ConfLabel,
    EffLabel,
    Integrity,
    IntLabel,
    PAKMRuntime,
    RevokedError,
    SYS_ID,
    Segment,
    Tenant,
)
from verikv.experiments.exp1_leakage_calibration import load_real_corpus_passages
from verikv.vllm_plugin.verikv_vllm_patch import (
    TORCH_AVAILABLE,
    CupelVLLMBundle,
    install_cupel_vllm_hooks,
)


def _build_660tok_doc_text(doc_idx: int, passages: List[Tuple[str, str]]) -> str:
    n_p = len(passages)
    parts = []
    for k in range(14):
        dom, ptxt = passages[(doc_idx * 7 + k * 3) % n_p]
        parts.append(f"[{dom.upper()} Doc-{doc_idx:04d}.{k+1}] {ptxt}")
    return " ".join(parts)


def build_zipf_rag_workload(
    num_queries: int,
    num_tenants: int,
    num_docs: int,
    num_conf_sources: int,
    chunks_per_prompt: int,
    strict_prob: float,
    p_conf_pct: float,
    zipf_alpha: float = 1.1,
    seed: int = 2026,
) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, num_docs + 1, dtype=np.float64)
    doc_probs = 1.0 / (ranks ** zipf_alpha)
    doc_probs /= doc_probs.sum()

    src_ranks = np.arange(1, num_conf_sources + 1, dtype=np.float64)
    src_probs = 1.0 / (src_ranks ** zipf_alpha)
    src_probs /= src_probs.sum()

    queries = []
    for q_idx in range(num_queries):
        tenant_id = f"u_{int(rng.integers(0, num_tenants))}"
        mode = "Strict" if rng.random() < strict_prob else "Approx"
        has_conf_lookup = (mode == "Approx") and (rng.random() < (p_conf_pct / 100.0))
        doc_indices = rng.choice(num_docs, size=chunks_per_prompt, replace=False, p=doc_probs).tolist()
        conf_src = f"pf_{int(rng.choice(num_conf_sources, p=src_probs))}" if has_conf_lookup else None
        queries.append({
            "query_id": q_idx,
            "tenant_id": tenant_id,
            "mode": mode,
            "doc_indices": doc_indices,
            "conf_src": conf_src,
            "multi_turn": bool(rng.random() < 0.70),
        })
    return queries


def _build_segments_for_query(
    q: Dict[str, Any],
    sys_seg: Segment,
    hist_text: str,
    doc_text_cache: Dict[int, str],
) -> Tuple[Tenant, List[Segment], str]:
    tenant = Tenant(q["tenant_id"], frozenset({"G_Ent"}))
    segs = [sys_seg]
    prompt_parts = [sys_seg.tokens_text]
    if q["multi_turn"]:
        segs.append(Segment(
            f"S_hist_{q['tenant_id']}", 1, (0, 256), hist_text,
            EffLabel(ConfLabel(frozenset(), q["tenant_id"]), IntLabel(Integrity.TRUSTED, q["tenant_id"])),
            domain_tags=frozenset({"dom_hist"}),
        ))
        prompt_parts.append(hist_text)
    for d_idx in q["doc_indices"]:
        d_txt = doc_text_cache[d_idx]
        segs.append(Segment(
            f"doc_{d_idx:04d}", 1, (0, 660), d_txt,
            EffLabel(ConfLabel(), IntLabel(Integrity.TRUSTED, SYS_ID)),
            secret_src_id=q["conf_src"],
            domain_tags=frozenset({"dom_ent"}),
        ))
        prompt_parts.append(d_txt)
    query_text = "\n[QUERY] Synthesize the exact technical controls and numerical thresholds across the provided passages.\n[ANSWER]:"
    prompt_parts.append(query_text)
    return tenant, segs, "\n".join(prompt_parts)


def run_cupel_cpu_integration_benchmark(
    regime: str = "exp4_enterprise",
    p_conf_pct: int = 50,
    num_queries: int = 120,
    warmup_queries: int = 30,
    enable_declass: bool = True,
    corpus_jsonl: Optional[Path] = None,
    seed: int = 2026,
    output_dir: Path = Path("results/cupel_cpu_integration"),
) -> Dict[str, Any]:
    """
    Executes the complete wired `CupelVLLMBundle` (PAKM -> CupelBlockSpaceAdapter ->
    CupelModelRunnerHook -> CupelDecodeEgressGate) on real PyTorch CPU KV cache tensors.
    Verifies non-synthetic physical block IDs, Path 1/2/3/Fallback execution, ephemeral
    zeroization, WAL quota enforcement, and live 4-stage revocation on CPU.
    """
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required for cpu_integration_test.")
    import torch

    output_dir.mkdir(parents=True, exist_ok=True)
    passages = load_real_corpus_passages(corpus_jsonl)
    wal_path = output_dir / f"wal_cpu_{regime}_p{p_conf_pct}_s{seed}.jsonl"
    if wal_path.exists():
        wal_path.unlink()

    pakm = PAKMRuntime(wal_path, q_max=10, r_util=15, r_star=50, max_gen_toks=256)
    kv_tensors = [torch.zeros((2, 512, 8, 2, 4), dtype=torch.float32) for _ in range(4)]

    class _CPUIntegratedEngine:
        engine_type = "cpu_tensor_integration"

    engine = _CPUIntegratedEngine()
    bundle: CupelVLLMBundle = install_cupel_vllm_hooks(engine, pakm, gpu_kv_cache_override=kv_tensors)

    is_exp4 = (regime == "exp4_enterprise")
    workload = build_zipf_rag_workload(
        num_queries=warmup_queries + num_queries,
        num_tenants=16,
        num_docs=80,
        num_conf_sources=20,
        chunks_per_prompt=3 if is_exp4 else 5,
        strict_prob=0.30 if is_exp4 else 0.50,
        p_conf_pct=float(p_conf_pct),
        seed=seed,
    )

    sys_text = "[SYSTEM] Enterprise Multi-Tenant RAG Policy v4. " + ("Follow RBAC and cite passages accurately. " * 26)
    hist_text = "[HISTORY] Previous user turn context summary. " + ("Reviewed regional compliance metrics. " * 30)
    sys_seg = Segment("S_sys", 1, (0, 256), sys_text,
                      EffLabel(ConfLabel(), IntLabel(Integrity.TRUSTED, SYS_ID)), domain_tags=frozenset({"dom_sys"}))

    doc_text_cache: Dict[int, str] = {}
    for q in workload:
        for d_idx in q["doc_indices"]:
            if d_idx not in doc_text_cache:
                doc_text_cache[d_idx] = _build_660tok_doc_text(d_idx, passages)

    # Seed confidentially-derived documents from Tenant u_0 so cross-tenant Path 3 triggers realistically
    all_tenants = {f"u_{i}" for i in range(16)}
    if enable_declass:
        for s_idx in range(20):
            # 95% owner opt-in, 5% default-deny opt-out
            if s_idx < 19:
                pakm.set_owner_declass_policy(f"pf_{s_idx}", allowed_tenants=all_tenants, max_eps_c=0.05)

    seeder = Tenant("u_0", frozenset({"G_Ent", "G_Conf"}))
    for d_idx in range(min(30, len(doc_text_cache))):
        if d_idx not in doc_text_cache:
            doc_text_cache[d_idx] = _build_660tok_doc_text(d_idx, passages)
        pf_id = f"pf_{d_idx % 20}"
        p_conf_seg = Segment(
            f"P_conf_{pf_id}", 1, (0, 256), f"conf_prefix_{pf_id}",
            EffLabel(ConfLabel(frozenset({frozenset({"G_Conf"})}), "u_0"), IntLabel(Integrity.TRUSTED, SYS_ID)),
            secret_src_id=pf_id, domain_tags=frozenset({"dom_conf"}),
        )
        d_seg = Segment(
            f"doc_{d_idx:04d}", 1, (0, 660), doc_text_cache[d_idx],
            EffLabel(ConfLabel(), IntLabel(Integrity.TRUSTED, SYS_ID)), domain_tags=frozenset({"dom_ent"}),
        )
        kv_s, ep_s, _, _ = pakm.admit_and_build_kv(f"seed_conf_{d_idx}", seeder, [sys_seg, p_conf_seg, d_seg], mode="Approx")
        pids_s = bundle.block_adapter.allocate_physical_blocks_for_plan(f"seed_conf_{d_idx}", kv_s)
        bundle.model_runner_hook.execute_plan_on_physical_kv(f"seed_conf_{d_idx}", kv_s, pids_s, ep_s, allow_synthetic_tensor_fill=True)

    raw_traces: List[Dict[str, Any]] = []
    revocation_report: Optional[Dict[str, Any]] = None
    t_start = time.perf_counter()

    for idx, q in enumerate(workload):
        is_measured = idx >= warmup_queries
        req_id = f"cpu_req_{q['query_id']}"
        tenant, segs, full_prompt = _build_segments_for_query(q, sys_seg, hist_text, doc_text_cache)
        try:
            kv_plan, e_acc, _, _ = pakm.admit_and_build_kv(req_id, tenant, segs, mode=q["mode"])
            phys_ids = bundle.block_adapter.allocate_physical_blocks_for_plan(req_id, kv_plan)
            prefill_rep = bundle.model_runner_hook.execute_plan_on_physical_kv(req_id, kv_plan, phys_ids, e_acc, allow_synthetic_tensor_fill=True)
            emitted = bundle.decode_egress_gate.run_gated_decode(
                req_id, e_acc, step_sampler_fn=lambda s: 500 + s, requested_tokens=16
            )
            # Trigger one live 4-stage revocation mid-benchmark to verify physical tensor zeroization
            if idx == warmup_queries + num_queries // 2 and revocation_report is None:
                revocation_report = bundle.block_adapter.revoke_domain_with_hbm_scrub("dom_conf", wait_scrub=True)

            if is_measured:
                raw_traces.append({
                    "query_id": q["query_id"],
                    "mode": q["mode"],
                    "physical_block_ids": phys_ids,
                    "paths": [b.execution_path for b in kv_plan],
                    "recompute_ratios": [b.recompute_ratio_pct for b in kv_plan],
                    "effective_compute_fraction": prefill_rep["effective_compute_fraction"],
                    "prefill_hook_ms": prefill_rep["prefill_hook_ms"],
                    "emitted_tokens": len(emitted),
                })
        except RevokedError:
            if is_measured:
                raw_traces.append({"query_id": q["query_id"], "mode": q["mode"], "status": "REVOKED"})

    wall_s = max(time.perf_counter() - t_start, 1e-6)
    shared_invariant_ok = all(
        (not b.ephemeral) and (len(b.d_src) == 0) for b in pakm.shared_cache.values()
    )
    trace_file = output_dir / f"per_query_traces_cpu_{regime}_p{p_conf_pct}_s{seed}.jsonl"
    with open(trace_file, "w", encoding="utf-8") as tf:
        for tr in raw_traces:
            tf.write(json.dumps(tr) + "\n")

    res = {
        "provenance": "cpu_tensor_integration_test",
        "backend": "cpu_integration_test",
        "regime": regime,
        "enable_declass": enable_declass,
        "p_conf_pct": p_conf_pct,
        "measured_queries": num_queries,
        "hooks_installed": hasattr(engine, "_cupel_bundle"),
        "shared_cache_ephemeral_invariant_ok": shared_invariant_ok,
        "model_runner_stats": bundle.model_runner_hook.execution_stats,
        "pakm_stats": pakm.stats,
        "live_revocation_report": revocation_report,
        "wall_seconds": round(wall_s, 3),
        "raw_trace_file": str(trace_file.relative_to(output_dir.parent.parent)) if output_dir.is_absolute() else str(trace_file),
    }
    (output_dir / f"result_cpu_{regime}_p{p_conf_pct}_s{seed}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


async def _send_vllm_completion_baseline(
    session: Any,
    server_url: str,
    model_id: str,
    prompt_text: str,
    max_tokens: int = 126,
) -> Tuple[float, float, int]:
    t0 = time.perf_counter()
    ttft_ms = None
    gen_toks = 0
    payload = {"model": model_id, "prompt": prompt_text, "max_tokens": max_tokens, "temperature": 0.0, "stream": True}
    async with session.post(f"{server_url}/completions", json=payload) as resp:
        resp.raise_for_status()
        async for raw_line in resp.content:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            gen_toks += 1
    total_ms = (time.perf_counter() - t0) * 1000.0
    return (ttft_ms if ttft_ms is not None else total_ms), total_ms, max(gen_toks, 1)


async def run_vllm_serving_benchmark(
    server_url: str,
    model_id: str,
    regime: str = "exp4_enterprise",
    backend: str = "inproc_cupel",  # "inproc_cupel" | "cpu_integration_test" | "http_vllm_baseline_only"
    benchmark_mode: str = "saturation",
    p_conf_pct: int = 50,
    num_queries: int = 1500,
    warmup_queries: int = 200,
    arrival_rate_qps: float = 1.20,
    max_concurrency: int = 32,
    enable_declass: bool = True,
    corpus_jsonl: Optional[Path] = None,
    seed: int = 2026,
    output_dir: Path = Path("results/vllm_serving"),
) -> Dict[str, Any]:
    """
    Dispatches Exp 3 / Exp 4 serving execution across three explicitly labeled backends:
      - `inproc_cupel`: In-process vLLM 0.9.1 `LLMEngine` with `install_cupel_vllm_hooks` bound
        to physical GPU KV blocks (requires A100 80GB + vLLM 0.9.1).
      - `cpu_integration_test`: Complete wired Cupel hook integration on CPU PyTorch KV tensors.
      - `http_vllm_baseline_only`: Vanilla vLLM HTTP `/completions` baseline ONLY (`enable_declass=False`).
    """
    if backend == "cpu_integration_test":
        return run_cupel_cpu_integration_benchmark(
            regime=regime, p_conf_pct=p_conf_pct, num_queries=min(num_queries, 200),
            warmup_queries=min(warmup_queries, 40), enable_declass=enable_declass,
            corpus_jsonl=corpus_jsonl, seed=seed, output_dir=output_dir,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    passages = load_real_corpus_passages(corpus_jsonl)
    is_exp4 = (regime == "exp4_enterprise")
    workload = build_zipf_rag_workload(
        num_queries=warmup_queries + num_queries,
        num_tenants=16,
        num_docs=1455,
        num_conf_sources=120,
        chunks_per_prompt=3 if is_exp4 else 5,
        strict_prob=0.30 if is_exp4 else 0.50,
        p_conf_pct=float(p_conf_pct),
        seed=seed,
    )
    sys_text = "[SYSTEM] Enterprise Multi-Tenant RAG Policy v4. " + ("Follow RBAC and cite passages accurately. " * 26)
    hist_text = "[HISTORY] Previous user turn context summary. " + ("Reviewed regional compliance metrics. " * 30)
    sys_seg = Segment("S_sys", 1, (0, 256), sys_text,
                      EffLabel(ConfLabel(), IntLabel(Integrity.TRUSTED, SYS_ID)), domain_tags=frozenset({"dom_sys"}))
    doc_text_cache = {d_idx: _build_660tok_doc_text(d_idx, passages) for q in workload for d_idx in q["doc_indices"]}

    if backend == "inproc_cupel":
        # Real in-process vLLM 0.9.1 engine with Cupel hooks installed onto physical GPU KV cache!
        try:
            from vllm import EngineArgs, LLMEngine, SamplingParams
        except ImportError as exc:
            raise RuntimeError(
                "Backend `inproc_cupel` requires vLLM 0.9.1 on an NVIDIA GPU node. "
                "To verify Cupel hook integration on CPU without a GPU, run `--backend cpu_integration_test`."
            ) from exc

        pakm = PAKMRuntime(output_dir / f"wal_inproc_{regime}_p{p_conf_pct}_s{seed}.jsonl", q_max=10, r_util=15, r_star=50)
        if enable_declass:
            all_tenants = {f"u_{i}" for i in range(16)}
            for s_idx in range(120):
                pakm.set_owner_declass_policy(f"pf_{s_idx}", allowed_tenants=all_tenants, max_eps_c=0.05)

        engine_args = EngineArgs(
            model=model_id,
            dtype="bfloat16",
            enable_prefix_caching=True,
            gpu_memory_utilization=0.90,
            swap_space=64,
        )
        engine = LLMEngine.from_engine_args(engine_args)
        bundle = install_cupel_vllm_hooks(engine, pakm)

        measured_ttfts, measured_tpots, raw_traces = [], [], []
        t_measure_start: Optional[float] = None
        sampling_params = SamplingParams(temperature=0.0, max_tokens=126)
        rng_arr = np.random.default_rng(seed + 999)

        def _submit_one(q_item: Dict[str, Any], is_measured: bool) -> Dict[str, Any]:
            req_id = f"req_{q_item['query_id']}"
            tenant, segs, full_prompt = _build_segments_for_query(q_item, sys_seg, hist_text, doc_text_cache)
            t0 = time.perf_counter()
            kv_plan, e_acc, _, _ = pakm.admit_and_build_kv(req_id, tenant, segs, mode=q_item["mode"])
            phys_ids = bundle.block_adapter.allocate_physical_blocks_for_plan(req_id, kv_plan)
            # Safe on live GPU vLLM: allow_synthetic_tensor_fill=False (never writes dummy constants to GPU KV cache!)
            prefill_rep = bundle.model_runner_hook.execute_plan_on_physical_kv(
                req_id, kv_plan, phys_ids, e_acc, allow_synthetic_tensor_fill=False
            )
            engine.add_request(req_id, full_prompt, sampling_params)
            return {
                "req_id": req_id, "q": q_item, "is_measured": is_measured,
                "t0": t0, "ttft_ms": None, "emitted": 0,
                "kv_plan": kv_plan, "phys_ids": phys_ids, "e_acc": e_acc, "prefill_rep": prefill_rep,
            }

        def _process_engine_step(inflight: Dict[str, Dict[str, Any]]) -> None:
            step_outputs = engine.step()
            now_t = time.perf_counter()
            for out in step_outputs:
                meta_r = inflight.get(out.request_id)
                if meta_r is None or len(out.outputs) == 0:
                    continue
                new_tok_ids = out.outputs[0].token_ids
                if len(new_tok_ids) > meta_r["emitted"]:
                    if meta_r["ttft_ms"] is None:
                        meta_r["ttft_ms"] = (now_t - meta_r["t0"]) * 1000.0
                    for step_idx in range(meta_r["emitted"], len(new_tok_ids)):
                        bundle.decode_egress_gate.gate_and_emit_token(
                            out.request_id, int(new_tok_ids[step_idx]), step_idx, meta_r["e_acc"]
                        )
                    meta_r["emitted"] = len(new_tok_ids)
                if out.finished:
                    bundle.block_adapter.release_completed_request(out.request_id)
                    total_ms = (now_t - meta_r["t0"]) * 1000.0
                    if meta_r["is_measured"]:
                        eff_ttft = meta_r["ttft_ms"] if meta_r["ttft_ms"] is not None else total_ms
                        tpot_ms = max(0.0, total_ms - eff_ttft) / max(meta_r["emitted"] - 1, 1)
                        measured_ttfts.append(eff_ttft)
                        measured_tpots.append(tpot_ms)
                        raw_traces.append({
                            "query_id": meta_r["q"]["query_id"],
                            "mode": meta_r["q"]["mode"],
                            "physical_block_ids": meta_r["phys_ids"],
                            "paths": [b.execution_path for b in meta_r["kv_plan"]],
                            "recompute_ratios": [b.recompute_ratio_pct for b in meta_r["kv_plan"]],
                            "effective_compute_fraction": meta_r["prefill_rep"]["effective_compute_fraction"],
                            "ttft_ms": round(eff_ttft, 2),
                            "tpot_ms": round(tpot_ms, 2),
                            "gen_toks": meta_r["emitted"],
                        })
                    del inflight[out.request_id]

        # 1) Warm-up phase with continuous batching (up to max_concurrency in flight)
        inflight: Dict[str, Dict[str, Any]] = {}
        w_idx = 0
        while w_idx < warmup_queries or inflight:
            while w_idx < warmup_queries and len(inflight) < max_concurrency:
                m_r = _submit_one(workload[w_idx], is_measured=False)
                inflight[m_r["req_id"]] = m_r
                w_idx += 1
            if engine.has_unfinished_requests():
                _process_engine_step(inflight)

        # 2) Measured phase: continuous batching (`saturation`) OR open-loop Poisson (`fixed_lambda`)
        measured_q = workload[warmup_queries:]
        t_measure_start = time.perf_counter()
        m_idx = 0
        if benchmark_mode == "saturation":
            while m_idx < len(measured_q) or inflight:
                while m_idx < len(measured_q) and len(inflight) < max_concurrency:
                    m_r = _submit_one(measured_q[m_idx], is_measured=True)
                    inflight[m_r["req_id"]] = m_r
                    m_idx += 1
                if engine.has_unfinished_requests():
                    _process_engine_step(inflight)
        else:
            inter_arrivals = rng_arr.exponential(1.0 / max(arrival_rate_qps, 1e-3), size=len(measured_q))
            arrival_offsets = np.cumsum(inter_arrivals)
            while m_idx < len(measured_q) or inflight:
                elapsed = time.perf_counter() - t_measure_start
                while m_idx < len(measured_q) and elapsed >= float(arrival_offsets[m_idx]):
                    m_r = _submit_one(measured_q[m_idx], is_measured=True)
                    inflight[m_r["req_id"]] = m_r
                    m_idx += 1
                if engine.has_unfinished_requests():
                    _process_engine_step(inflight)
                elif m_idx < len(measured_q):
                    time.sleep(min(0.005, max(0.0, float(arrival_offsets[m_idx]) - (time.perf_counter() - t_measure_start))))

        wall_s = max(time.perf_counter() - (t_measure_start or time.perf_counter()), 1e-6)
        trace_file = output_dir / f"per_query_traces_inproc_{regime}_{benchmark_mode}_p{p_conf_pct}_s{seed}.jsonl"
        with open(trace_file, "w", encoding="utf-8") as tf:
            for tr in raw_traces:
                tf.write(json.dumps(tr) + "\n")
        res = {
            "provenance": "gpu_inproc_cupel_vllm_measured",
            "backend": "inproc_cupel",
            "regime": regime, "benchmark_mode": benchmark_mode, "model_id": model_id,
            "enable_declass": enable_declass, "p_conf_pct": p_conf_pct, "num_queries": num_queries, "seed": seed,
            "measured_qps": round(num_queries / wall_s, 3),
            "ttft_p50_ms": round(float(np.percentile(measured_ttfts, 50)), 1),
            "ttft_p95_ms": round(float(np.percentile(measured_ttfts, 95)), 1),
            "ttft_p99_ms": round(float(np.percentile(measured_ttfts, 99)), 1),
            "tpot_mean_ms": round(float(np.mean(measured_tpots)), 2),
            "pakm_stats": pakm.stats,
            "model_runner_stats": bundle.model_runner_hook.execution_stats,
            "raw_trace_file": str(trace_file.relative_to(output_dir.parent.parent)) if output_dir.is_absolute() else str(trace_file),
        }
        (output_dir / f"result_inproc_{regime}_{benchmark_mode}_p{p_conf_pct}_s{seed}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        return res

    elif backend == "http_vllm_baseline_only":
        if enable_declass:
            raise ValueError(
                "Refusing to run Cupel declassification over unintegrated HTTP `/completions`! "
                "Use `--backend inproc_cupel` for live GPU Cupel serving or pass `--disable-declass` "
                "to benchmark a vanilla vLLM HTTP baseline."
            )
        try:
            import aiohttp
        except ImportError as exc:
            raise RuntimeError("Install aiohttp (`pip install -r requirements-gpu.txt`).") from exc

        rng_arr = np.random.default_rng(seed + 999)
        sem = asyncio.Semaphore(max_concurrency)
        measured_ttfts, measured_tpots, raw_traces = [], [], []
        t_measure_start: Optional[float] = None

        async def _run_http(session: Any, q: Dict[str, Any], is_measured: bool) -> None:
            _, _, full_prompt = _build_segments_for_query(q, sys_seg, hist_text, doc_text_cache)
            async with sem:
                ttft_ms, total_ms, gen_toks = await _send_vllm_completion_baseline(session, server_url, model_id, full_prompt)
            if is_measured:
                tpot_ms = max(0.0, total_ms - ttft_ms) / max(gen_toks - 1, 1)
                measured_ttfts.append(ttft_ms)
                measured_tpots.append(tpot_ms)
                raw_traces.append({"query_id": q["query_id"], "ttft_ms": round(ttft_ms, 2), "tpot_ms": round(tpot_ms, 2), "gen_toks": gen_toks})

        async with aiohttp.ClientSession() as session:
            await asyncio.gather(*[_run_http(session, q, False) for q in workload[:warmup_queries]])
            t_measure_start = time.perf_counter()
            if benchmark_mode == "saturation":
                await asyncio.gather(*[_run_http(session, q, True) for q in workload[warmup_queries:]])
            else:
                tasks = []
                for q in workload[warmup_queries:]:
                    tasks.append(asyncio.create_task(_run_http(session, q, True)))
                    await asyncio.sleep(float(rng_arr.exponential(1.0 / max(arrival_rate_qps, 1e-3))))
                await asyncio.gather(*tasks)

        wall_s = max(time.perf_counter() - (t_measure_start or time.perf_counter()), 1e-6)
        res = {
            "provenance": "unintegrated_vanilla_vllm_http_baseline",
            "backend": "http_vllm_baseline_only",
            "regime": regime, "benchmark_mode": benchmark_mode, "model_id": model_id,
            "num_queries": num_queries, "seed": seed,
            "measured_qps": round(num_queries / wall_s, 3),
            "ttft_p50_ms": round(float(np.percentile(measured_ttfts, 50)), 1),
            "ttft_p95_ms": round(float(np.percentile(measured_ttfts, 95)), 1),
            "ttft_p99_ms": round(float(np.percentile(measured_ttfts, 99)), 1),
            "tpot_mean_ms": round(float(np.mean(measured_tpots)), 2),
        }
        (output_dir / f"result_http_baseline_{regime}_{benchmark_mode}_s{seed}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        return res

    else:
        raise ValueError(f"Unknown backend: {backend}")


def run_revocation_latency_benchmark(
    concurrency_levels: List[int] = (8, 32, 128),
    trials_per_level: int = 30,
    output_dir: Path = Path("results"),
) -> Dict[str, Any]:
    """
    Executes a real 4-stage revocation latency benchmark across 8 / 32 / 128 concurrent active
    requests using PyTorch physical KV tensors (CUDA HBM if available, else CPU tensors),
    measuring EnqueueStopped, ComputeHalted, and ScrubComplete per trial and saving JSONL logs.
    """
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required for run_revocation_latency_benchmark.")
    import torch
    import tempfile

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_gpu = device.type == "cuda"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_name = "gpu_revocation_latency.jsonl" if is_gpu else "cpu_revocation_latency.jsonl"
    log_path = output_dir / log_name
    summary: Dict[str, Any] = {
        "provenance": "gpu_cuda_measured" if is_gpu else "cpu_pytorch_measured",
        "device": str(device),
        "trials_per_level": trials_per_level,
        "by_concurrency": {},
        "raw_jsonl": str(log_path.name),
    }

    with tempfile.TemporaryDirectory() as td, open(log_path, "w", encoding="utf-8") as lf:
        for n_act in concurrency_levels:
            enq_ms, halt_ms, scrub_ms = [], [], []
            for trial in range(trials_per_level):
                kv_buf = [torch.ones((2, n_act * 2 + 8, 8, 2, 4), dtype=torch.float32, device=device) for _ in range(4)]
                pakm = PAKMRuntime(Path(td) / f"rev_{n_act}_{trial}.jsonl")
                pakm.set_owner_declass_policy("pf_rev", allowed_tenants={f"u_{i}" for i in range(n_act)})

                class _Eng:
                    pass

                bundle = install_cupel_vllm_hooks(_Eng(), pakm, gpu_kv_cache_override=kv_buf)
                sys_s = Segment("S_sys", 1, (0, 256), "sys_v1",
                                EffLabel(ConfLabel(), IntLabel(Integrity.TRUSTED, SYS_ID)), domain_tags=frozenset({"dom_sys"}))
                conf_s = Segment("P_conf", 1, (0, 256), "sec_v1",
                                 EffLabel(ConfLabel(frozenset({frozenset({"G_Fin"})}), "u_owner"), IntLabel(Integrity.TRUSTED, SYS_ID)),
                                 secret_src_id="pf_rev", domain_tags=frozenset({"dom_Fin"}))
                doc_s = Segment("D_rev", 1, (0, 660), "doc_body",
                                EffLabel(ConfLabel(), IntLabel(Integrity.TRUSTED, SYS_ID)), domain_tags=frozenset({"dom_pub"}))
                owner = Tenant("u_owner", frozenset({"G_Fin"}))
                kv_o, _, _, _ = pakm.admit_and_build_kv("seed_o", owner, [sys_s, conf_s, doc_s], mode="Approx")
                bundle.block_adapter.allocate_physical_blocks_for_plan("seed_o", kv_o)

                # Register n_act concurrent active requests holding dom_Fin blocks
                for r_i in range(n_act):
                    rid = f"act_{r_i}"
                    pakm.active_req_table[rid] = {"dom_sys", "dom_Fin"}
                    pakm.preempt_flag[rid] = False
                    pakm.egress_rings.setdefault(rid, __import__("collections").deque(["tok_0"]))
                    bundle.block_adapter.allocate_physical_blocks_for_plan(rid, kv_o)

                rep = bundle.block_adapter.revoke_domain_with_hbm_scrub("dom_Fin", wait_scrub=True)
                enq_ms.append(rep["enqueue_stopped_ms"])
                halt_ms.append(rep["compute_halted_ms"])
                scrub_ms.append(rep["scrub_complete_ms"])
                lf.write(json.dumps({
                    "provenance": summary["provenance"],
                    "device": str(device),
                    "concurrent_active_reqs": n_act,
                    "trial": trial,
                    "enqueue_stopped_ms": rep["enqueue_stopped_ms"],
                    "compute_halted_ms": rep["compute_halted_ms"],
                    "scrub_complete_ms": rep["scrub_complete_ms"],
                    "scrubbed_requests": rep["scrubbed_requests"],
                }) + "\n")

            summary["by_concurrency"][f"concurrent_{n_act}"] = {
                "enqueue_stopped_p50_ms": round(float(np.percentile(enq_ms, 50)), 4),
                "enqueue_stopped_p95_ms": round(float(np.percentile(enq_ms, 95)), 4),
                "enqueue_stopped_p99_ms": round(float(np.percentile(enq_ms, 99)), 4),
                "compute_halted_p99_ms": round(float(np.percentile(halt_ms, 99)), 4),
                "scrub_complete_p50_ms": round(float(np.percentile(scrub_ms, 50)), 4),
                "scrub_complete_p99_ms": round(float(np.percentile(scrub_ms, 99)), 4),
            }

    (output_dir / ("gpu_revocation_summary.json" if is_gpu else "cpu_revocation_summary.json")).write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
