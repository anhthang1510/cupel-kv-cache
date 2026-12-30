"""
Cupel (v21) Automated Unit & Integration Test Suite
Run via: `python -m unittest discover -s tests -v`
"""
import asyncio
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from verikv.audit.aggregate_gpu_traces import run_smoke_pipeline_validation, verify_manifest_integrity
from verikv.core.lattice_pakm import run_fault_injection_suite
from verikv.core.s_leak_engine import run_cpu_gqa_verification
from verikv.experiments.exp1_leakage_calibration import (
    compute_per_doc_spearman_ci,
    compute_roc_auc_with_bootstrap_ci,
    compute_token_f1,
    evaluate_2wiki_f1_paired,
    load_split_ids,
)
from verikv.experiments.exp2_hijackkv_poisoning import MULTI_DOMAIN_RUNBOOKS, TABLE6_CONFIGS
from verikv.experiments.exp3_exp4_vllm_serving import (
    run_cupel_cpu_integration_benchmark,
    run_vllm_serving_benchmark,
)
from verikv.formal.bfs_model_checker import run_bfs_model_checker


class TestCupelArtifactV21(unittest.TestCase):
    def test_01_bounded_bfs_model_checker_zero_violations(self):
        res = run_bfs_model_checker(num_tenants=2, q_max=2, max_gen_toks=2, max_epoch=2)
        self.assertEqual(res["total_invariant_violations"], 0)
        self.assertEqual(res["distinct_reachable_states"], 94275)

    def test_02_pakm_18_fault_injection_zeroization_concurrency(self):
        res = run_fault_injection_suite()
        self.assertTrue(res["all_passed"])
        self.assertEqual(res["passed"], 18)

    def test_03_manifest_disjoint_and_dev_split_loader(self):
        manifest_p = ROOT / "data" / "dataset_manifest.json"
        info, unique_ids = verify_manifest_integrity(manifest_p)
        self.assertEqual(info["total_unique_ids"], 2300)
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        dev_s, dev_r = load_split_ids(manifest, "dev", 500)
        cal_s, cal_r = load_split_ids(manifest, "cal", 500)
        tst_s, tst_r = load_split_ids(manifest, "test", 500)
        self.assertEqual((len(dev_s), len(dev_r), len(cal_s), len(cal_r), len(tst_s), len(tst_r)),
                         (150, 150, 500, 500, 500, 500))
        self.assertEqual(len(set(dev_s + dev_r + cal_s + cal_r + tst_s + tst_r)), 2300)

    def test_04_true_selective_recompute_and_gqa(self):
        res = run_cpu_gqa_verification()
        ts = res["true_selective_recompute_cpu_check"]
        self.assertEqual(ts["r100_max_err_vs_full_prefill"], 0.0)
        self.assertEqual(ts["r50_actual_deep_compute_fraction"], 0.5)
        self.assertGreater(ts["r50_deep_layer_mixed_kv_divergence_vs_oracle"], 1e-5)

    def test_05_wired_cpu_vllm_integration_path1_exact_match(self):
        res = run_cupel_cpu_integration_benchmark(
            regime="exp4_enterprise", p_conf_pct=50, num_queries=60, warmup_queries=15,
            enable_declass=True, seed=2026, output_dir=ROOT / "results" / "cupel_cpu_integration",
        )
        self.assertTrue(res["hooks_installed"])
        self.assertTrue(res["shared_cache_ephemeral_invariant_ok"])
        self.assertEqual(res["model_runner_stats"]["path1_exact_blocks"], res["pakm_stats"]["direct_exact_hits"])
        self.assertGreater(res["model_runner_stats"]["path1_exact_blocks"], 0)

    def test_06_http_baseline_refuses_cupel_declass(self):
        with self.assertRaises(ValueError):
            asyncio.run(run_vllm_serving_benchmark(
                server_url="http://127.0.0.1:8000/v1",
                model_id="Qwen/Qwen2.5-14B-Instruct",
                backend="http_vllm_baseline_only",
                enable_declass=True,
            ))

    def test_07_exp1_qa_f1_mia_and_exp2_table6_coverage(self):
        self.assertGreater(compute_token_f1("Standby is us-west-2", "us-west-2"), 0.4)
        ni = evaluate_2wiki_f1_paired([0.72] * 30, [0.71] * 30, delta_ni_pp=-1.0, n_boot=500)
        self.assertTrue(ni["non_inferiority_pass"])
        mia = compute_roc_auc_with_bootstrap_ci([0.8, 0.9], [0.1, 0.2], n_boot=300)
        self.assertEqual(mia["mia_auc"], 1.0)
        self.assertEqual(len(TABLE6_CONFIGS), 13)
        self.assertEqual(len(MULTI_DOMAIN_RUNBOOKS), 8)

    def test_08_smoke_raw_jsonl_to_csv_aggregator_pipeline(self):
        rep = run_smoke_pipeline_validation()
        self.assertEqual(rep["total_validation_errors"], 0)
        self.assertEqual(rep["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
