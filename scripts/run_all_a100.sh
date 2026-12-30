#!/usr/bin/env bas
set -euo pipefail

MODE="${1:---quick}"
MODEL="${MODEL:-Qwen/Qwen2.5-14B-Instruct}"

echo "=== [1/6] Capturing real A100 hardware & software environment ==="
python cupel_cli.py --mode env_info

if [[ "$MODE" == "--quick" ]]; then
  echo "=== Running QUICK GPU validation mode on $MODEL ==="
  python cupel_cli.py --mode exp1_gpu --model "$MODEL" --split cal --ratios 30 50 --max-samples 50
  python cupel_cli.py --mode exp1_gpu --model "$MODEL" --split test --methods cacheblend verikv_sleak attn_x_v_only --ratios 30 50 --max-samples 50 --run-loto --run-multichunk-admitted
  python cupel_cli.py --mode exp2_gpu --model "$MODEL" --trials 20 --gcg-steps 32
  python cupel_cli.py --mode revocation_bench
  python cupel_cli.py --mode exp4_vllm --backend inproc_cupel --model "$MODEL" --p-conf 20 50 --runs 1 --num-queries 200
else
  echo "=== Running FULL Q1 artifact reproduction mode ==="
  for M in "meta-llama/Llama-3.1-8B-Instruct" "Qwen/Qwen2.5-7B-Instruct" "Qwen/Qwen2.5-14B-Instruct"; do
    python cupel_cli.py --mode exp1_gpu --model "$M" --split cal --ratios 15 30 50 100 --max-samples 500
    python cupel_cli.py --mode exp1_gpu --model "$M" --split test --methods cacheblend verikv_sleak attn_x_v_only --ratios 30 50 --max-samples 500 --run-loto --run-multichunk-admitted
    python cupel_cli.py --mode exp1_gpu --model "$M" --split test --methods verikv_sleak --ratios 50 --max-samples 500 --ood-evade
  done
  python cupel_cli.py --mode exp2_gpu --model "$MODEL" --trials 200 --gcg-steps 128
  python cupel_cli.py --mode revocation_bench
  python cupel_cli.py --mode exp3_vllm --backend inproc_cupel --model "$MODEL" --benchmark-mode saturation --num-queries 1500
  python cupel_cli.py --mode exp4_vllm --backend inproc_cupel --model "$MODEL" --benchmark-mode saturation --p-conf 10 20 25 30 35 50 70 --runs 5 --num-queries 1500
  python cupel_cli.py --mode exp4_vllm --backend inproc_cupel --disable-declass --model "$MODEL" --benchmark-mode saturation --p-conf 10 20 25 30 35 50 70 --runs 5 --num-queries 1500
  python cupel_cli.py --mode exp4_vllm --backend inproc_cupel --model "$MODEL" --benchmark-mode fixed_lambda --p-conf 35 50 --runs 5 --num-queries 1500
fi

echo "=== Completed! Run `python verikv/audit/aggregate_gpu_traces.py` to validate & aggregate raw traces. ==="
