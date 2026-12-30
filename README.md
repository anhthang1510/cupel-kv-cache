# Cupel: Risk-Screened Causal Provenance for Shared LLM KV Caches

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch 2.7.0](https://img.shields.io/badge/PyTorch-2.7.0-ee4c2c.svg)](https://pytorch.org/)
[![vLLM 0.9.1](https://img.shields.io/badge/vLLM-0.9.1-6f42c1.svg)](https://github.com/vllm-project/vllm)
[![CUDA 12.6](https://img.shields.io/badge/CUDA-12.6-76b900.svg)](https://developer.nvidia.com/cuda-toolkit)
[![Artifact: v20](https://img.shields.io/badge/Artifact-v20-brightgreen.svg)](#)

Official reproducibility and verification artifact package for:

> **Repair Is Not Declassification: Risk-Screened Causal Provenance for Shared LLM KV Caches**  
> **Authors:** Vo Anh Thang, Nguyen Quoc Anh, Nguyen Nhu Quynh  
> **Affiliation:** Faculty of Information Security, Posts and Telecommunications Institute of Technology (PTIT), Hanoi, Vietnam  

---

## 1. Overview

**Cupel** is a risk-screened causal provenance and leakage-aware selective recomputation framework for multi-tenant LLM serving. It enforces:

- **Separated Confidentiality & Integrity Control:** Distinguishes utility repair on vetted clean base chunks (Path 2: $r_{\text{util}} = 15\%$, ranked by layer-2 post-attention $\Delta KV^{(2)}$) from data-owner-authorized confidentiality screening (Path 3: $r^* = 50\%$, ranked by the $S_{\text{leak}}$ proxy, offline-screened via exact i.i.d. subgroup Bonferroni Clopper–Pearson bounds at $m = 24$, $\text{FWER} \le 0.05$).
- **Ephemeral Non-Proliferation & Fail-Closed Monotonic Quotas:** Marks declassified roots and post-declassification suffixes strictly request-local ($D_{\text{src}}(c) = \emptyset$ across the entire shared prefix cache) and enforces lock-ordered (`epoch_rwlock -> quota_mtx`), outside-lock `fsync` WAL quotas ($Q_{\max} = 10$).
- **Four-Stage DMA-Decoupled Revocation:** Executes `RevokeLinearized -> EnqueueStopped -> ComputeHalted -> ScrubComplete` with verified in-place physical KV tensor zeroization (`index_fill_`) and a 256-token/turn decode cap.

> **Package Naming Note:** For backward compatibility with earlier review scripts, the internal Python module namespace remains `verikv.*`, exporting unified `Cupel*` primary classes alongside `VeriKV*` aliases and identical CLI entry points (`cupel_cli.py` and `verikv_cli.py`).

---

## 2. System Requirements & Pinned Configurations

The artifact supports two execution tracks: **Track A (CPU-Only Verification)** runs in under 10 seconds on a standard laptop/workstation, while **Track B (Full GPU Evaluation)** reproduces live BF16 LLM extraction, GCG cache poisoning, and vLLM serving benchmarks on an A100 node.

### 2.1 Hardware & Software Specifications

| Component | Track A: CPU Verification (`verify_all`) | Track B: Full GPU Evaluation (`exp1_gpu`–`exp4_vllm`) |
| :--- | :--- | :--- |
| **GPU** | None required | 1× NVIDIA A100 80GB SXM4 (BF16 native) |
| **CPU** | Any x86_64 / ARM64 (≥ 4 cores) | 2× Intel Xeon Platinum 8462Y+ (or ≥ 16 cores) |
| **Host RAM** | ≥ 4 GiB | ≥ 256 GiB DRAM (64 GiB Host KV Offload Pool) |
| **Storage** | ≥ 500 MB free | ≥ 150 GB free NVMe SSD (model weights + JSONL traces + WAL `fsync`) |
| **OS** | Linux / macOS / Windows (WSL2) | Ubuntu 24.04 LTS |
| **Python** | 3.10 – 3.12 (tested on 3.11) | 3.11 (pinned) |
| **PyTorch / CUDA** | PyTorch CPU (`>=2.2`, for `T15`/`T17`/`vllm_cpu_test`) | PyTorch `2.7.0` + CUDA `12.6` |
| **Serving / Kernels** | Not required | vLLM `0.9.1`, Triton `>=3.2.0`, Transformers `>=4.49.0` |
| **Estimated Runtime** | `< 10 seconds` | ~4–12 hours (full 3-model Exp 1–4 sweep on 1× A100 80GB) |

### 2.2 Target Models & BF16 KV-Cache Memory Footprint (GPU Track)

| Model ID (Hugging Face) | Layers ($L$) | Heads ($H_q / H_{kv}$) | GQA Group | HBM KV Pool | Host Offload | Approx. Disk (BF16) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `meta-llama/Llama-3.1-8B-Instruct`\* | 32 | 32 / 8 | 4 | 54 GiB | 64 GiB | ~16 GB |
| `Qwen/Qwen2.5-7B-Instruct` | 28 | 28 / 4 | 7 | 24 GiB | 64 GiB | ~15 GB |
| `Qwen/Qwen2.5-14B-Instruct` | 48 | 40 / 8 | 5 | 40 GiB | 64 GiB | ~29 GB |

*\*`Llama-3.1-8B-Instruct` is a gated Hugging Face repository; export `HF_TOKEN` before running GPU experiments.*

---

## 3. Repository Structure

```text
Cupel_v22_Artifact_Package/
├── cupel_cli.py                      # Unified CLI entry point (CPU verify + GPU experiments)
├── verikv_cli.py                     # Backward-compatible CLI alias
├── requirements.txt                  # Core CPU audit & plotting dependencies
├── requirements-gpu.txt              # Pinned A100 80GB BF16 stack (PyTorch 2.7.0, vLLM 0.9.1)
├── Dockerfile                        # Container build for the artifact
├── CITATION.cff                      # Citation metadata
├── LICENSE
├── configs/
│   ├── cpu_verify.yaml               # Bounded BFS, fault-injection & bootstrap config
│   └── a100_80gb_bf16.yaml           # Pinned A100 hardware, model, and Exp 1-4 parameters
├── verikv/
│   ├── core/
│   │   ├── lattice_pakm.py           # PAKM-APRF dual lattice, WAL quota, 4-stage revocation, 17-test suite
│   │   └── s_leak_engine.py          # Layer-by-layer selective recompute, S_leak (Eq. 3), Triton epilogue, LOTO
│   ├── vllm_plugin/
│   │   └── verikv_vllm_patch.py      # CupelBlockSpaceAdapter, CupelModelRunnerHook, CupelDecodeEgressGate
│   ├── formal/
│   │   ├── VeriKV.tla                # Formal TLA+ specification (Algorithms 1 & 2)
│   │   ├── VeriKV.cfg                # Bounded TLC model configuration
│   │   ├── bfs_model_checker.py      # Standalone explicit-state BFS verifier (6 safety invariants)
│   │   └── model_checker_log.json    # Model checker output log
│   ├── experiments/
│   │   ├── exp1_leakage_calibration.py   # Split-sample calibration/held-out, F1 NI, MIA-AUC, LOTO, multi-chunk
│   │   ├── exp2_hijackkv_poisoning.py    # 13-config WB/BB HijackKV, benign false-rejection, S_leak-aware GCG
│   │   └── exp3_exp4_vllm_serving.py     # In-process vLLM serving (`inproc_cupel`), CPU integration, HTTP baseline
│   └── audit/
│       ├── stats_audit.py            # Exact CP UCBs (m=24), CSV paired McNemar, dual crossover CI
│       ├── workload_simulator.py     # Live 1,500-event PAKM simulator & CSV arithmetic auditor
│       ├── aggregate_gpu_traces.py   # Aggregates raw GPU traces into CSVs and validation report
│       └── generate_figures.py       # 300-DPI figure reproduction (Figs. 6, 7, 8)
├── tests/
│   └── test_cupel_suite.py           # Test suite
├── scripts/
│   ├── collect_gpu_env.py            # Collects GPU/software environment info
│   └── run_all_a100.sh               # Runs all A100 experiments end to end
├── docs/
│   └── gpu_log_schemas/              # JSON schemas for GPU experiment output logs
├── data/                             # Disjoint 2,300-ID manifest (SHA-256) & manuscript reference CSVs
├── env/                              # A100 environment info template
├── exp1_gpu/                         # Exp 1 GPU traces and summaries (calibration / held-out)
├── exp2_gpu/                         # Exp 2 HijackKV GPU results and traces
├── exp3_exp4_serving/                # Exp 3/4 in-process vLLM serving results, traces, and WALs
├── revocation/                       # GPU revocation latency logs and summary
├── aggregated_check/                 # Aggregated CSVs and validation report from GPU traces
├── results/                          # CPU verification logs and reference artifacts
│   ├── cupel_cpu_integration/        # CPU integration run (Exp 4 enterprise)
│   └── smoke_dry_run_reference/      # Smoke-run reference logs and aggregated CSVs
└── figures/                          # Generated 300-DPI publication PNGs
```