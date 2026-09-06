"""CPU regression checks for scientific workload and result integrity."""
import copy
import csv
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import benchmark_4jpy_block_shot_scaling as bench


class ScalingTests(unittest.TestCase):
    def test_connected_seven_qubits_remain_one_block(self):
        terms = []
        for q in range(6):
            label = ["I"] * 7
            label[6-q] = label[5-q] = "Z"
            terms.append(("".join(label), 1))
        groups, local = bench.exact_blocks(7, bench.canonicalize(terms))
        self.assertEqual(groups, [list(range(7))])
        self.assertEqual(len(local[0]), 6)

    def test_cancellation_noncontiguous_components_and_identity(self):
        terms = bench.canonicalize([
            ("IIII", 3), ("IZIZ", 2), ("ZIZI", 5),
            ("ZZII", 7), ("ZZII", -7), ("IIZI", 1e-20)])
        groups, local = bench.exact_blocks(4, terms)
        self.assertEqual(groups, [[0, 2], [1, 3]])
        self.assertEqual(sum(len(x) for x in local), len(terms))
        self.assertIn(["II", 3.0], local[0])
        self.assertNotIn(["II", 3.0], local[1])
        self.assertIn(["IZ", 1e-20], local[1])

    def test_invalid_hamiltonian_rejected(self):
        for term in [("X", 1), ("Z", complex(1, 1)), ("Z", float("nan"))]:
            with self.assertRaises(ValueError):
                bench.canonicalize([term])

    def test_full_matrix_has_one_run_per_setting(self):
        cases = list(bench.trials())
        self.assertEqual(bench.SHOT_COUNTS, (1000000, 2000000, 4000000, 8000000))
        self.assertEqual(bench.GPU_COUNTS, (1, 2, 4, 8))
        self.assertEqual(len(cases), 48)
        self.assertEqual(len(set(cases)), 48)
        self.assertEqual(bench.CONFIGURATION_COUNT, 48)
        self.assertEqual(bench.TRIAL_COUNT, 48)
        self.assertEqual(bench.REPEATS, 1)
        self.assertEqual({r for _, _, _, r in cases}, {0})
        self.assertEqual(cases, list(bench.trials()))
        self.assertEqual(bench.EVALUATIONS, 10)
        self.assertEqual(bench.shot_counts(1000, 3), [334, 333, 333])
        for shots in bench.SHOT_COUNTS:
            for gpus in bench.GPU_COUNTS:
                counts = bench.shot_counts(shots, gpus)
                self.assertEqual(sum(counts), shots)
                self.assertLessEqual(max(counts)-min(counts), 1)

    def test_weak_efficiency_is_not_same_shot_acceleration(self):
        rows = [dict(block=0, shots=s, gpus=p, completed_repeats=1,
                     mean_s_per_eval=t) for s, p, t in
                [(1000000, 1, 10), (8000000, 1, 10), (8000000, 8, 10)]]
        bench.scaling_metrics(rows)
        last = rows[-1]
        self.assertEqual(last["weak_efficiency"], 1)
        self.assertEqual(last["scaled_shot_throughput_gain"], 8)
        self.assertEqual(last["same_shot_speedup"], 1)
        self.assertEqual(last["strong_efficiency"], .125)
        rows[1]["completed_repeats"] = 0
        bench.scaling_metrics(rows)
        self.assertIsNone(last["same_shot_speedup"])
        self.assertEqual(last["weak_efficiency"], 1)

    def test_old_thousand_shot_diagonal_is_not_new_weak_scaling(self):
        rows = [dict(block=0, shots=s, gpus=p, completed_repeats=1,
                     mean_s_per_eval=10) for s, p in [(1000, 1), (8000, 8)]]
        bench.scaling_metrics(rows)
        self.assertTrue(all(r["weak_efficiency"] is None for r in rows))

    def test_eight_million_shot_native_trace(self):
        log = "shared diagonal sampling: 69 terms, 8000000 total shots, 8 physical GPU shot shards\n"
        log += "\n".join(f"worker {i}: CUDA device {i}, 1000000 shots, 69 shared terms"
                         for i in range(8))
        evidence = bench.backend_trace(log, 8, 8000000, 69)
        self.assertEqual([w["shots"] for w in evidence["workers"]], [1000000]*8)
        with self.assertRaises(ValueError):
            bench.backend_trace(log.replace("1000000 shots", "1000 shots", 1), 8, 8000000, 69)

    def test_native_trace_must_confirm_shots_not_terms(self):
        log = "shared diagonal sampling: 69 terms, 1000 total shots, 3 physical GPU shot shards\n"
        log += "\n".join(f"worker {i}: CUDA device {i}, {s} shots, 69 shared terms"
                         for i, s in enumerate([334, 333, 333]))
        evidence = bench.backend_trace(log, 3, 1000, 69)
        self.assertEqual(sum(w["shots"] for w in evidence["workers"]), 1000)
        for wrong in (log.replace("334 shots", "333 shots"),
                      log.replace("CUDA device 2", "CUDA device 1"),
                      "Hamiltonian batch: 69 terms, 3 persistent physical GPU workers"):
            with self.assertRaises(ValueError):
                bench.backend_trace(wrong, 3, 1000, 69)

    def test_idle_guard_rejects_foreign_process_and_handles_stale_utilization(self):
        pool = [{"uuid": "GPU-test"}]
        with patch.object(bench.subprocess, "run", return_value=types.SimpleNamespace(
                stdout="GPU-test, 1234\n")):
            with self.assertRaisesRegex(RuntimeError, "busy"):
                bench.require_idle(pool)
        with patch.object(bench.subprocess, "run", return_value=types.SimpleNamespace(stdout="")), \
             patch.object(bench, "gpu_query", side_effect=[
                 [{"uuid": "GPU-test", "utilization.gpu": "10", "memory.used": "0"}],
                 [{"uuid": "GPU-test", "utilization.gpu": "0", "memory.used": "0"}]]), \
             patch.object(bench.time, "sleep"):
            bench.require_idle(pool)

    def test_one_logical_qpu_group_and_fixed_primary(self):
        with patch.dict(os.environ, {"VQE_VISIBLE_GPUS": "0,1,2,3,4,5,6,7",
                                     "CUDAQ_MPS_HBATCH_MODE": "replay"}):
            pool = bench.gpu_pool_tokens()
            self.assertEqual(pool[0], "7")
            env = bench.child_environment(["GPU-seven", "GPU-six"])
            self.assertEqual(env["CUDAQ_MQPU_NGPUS"], "1")
            self.assertEqual(env["CUDAQ_MPS_HBATCH_GROUPS"], "0,1")
            self.assertEqual(env["CUDAQ_MPS_HBATCH_MODE"], "copy")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-seven,GPU-six")

    def test_summary_plots_and_partial_baseline_exclusion(self):
        # An ideal synthetic matrix tests analysis, not GPU performance.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            saved = dict(workload_sha256="synthetic",
                         workload={"blocks": [{}, {}, {}]},
                         identity={"provenance": {"files": {"shots_plugin": {"sha256": "test"}}}})
            experiment = dict(identity_sha256="test", hardware=[{"uuid": str(i)} for i in range(8)])
            for block in range(3):
                bench.write_json(root / "references" / f"block_{block}" / "result.json",
                                 {"energies": [0]*10})

            def synthetic_result(directory, job, block):
                duration = job["shots"]/1000000/job["gpus"]
                return dict(actual_evaluations=10, evaluation_phase_wall_s=10*duration,
                            seconds_per_energy_evaluation=duration, warmup_wall_s=0.1,
                            driver={"process_wall_s": 10*duration+1}, energy_rmse=0,
                            energy_errors=[0]*10,
                            shots_per_gpu=bench.shot_counts(job["shots"], job["gpus"]))

            with patch.object(bench, "completed", side_effect=synthetic_result):
                self.assertEqual(bench.summarize(root, saved, experiment, plots=True), 48)
            summary = bench.read_json(root / "summary.json")
            self.assertEqual(len(summary["rows"]), 48)
            self.assertEqual(len(summary["status"]), 48)
            for row in summary["rows"]:
                self.assertEqual(row["same_shot_speedup"], row["gpus"])
                self.assertIsNone(row["repeat_stddev_s"])
                self.assertIsNone(row["ci95_low_s"])
                self.assertIsNone(row["ci95_high_s"])
                if row["shots"] == row["gpus"]*1000000:
                    self.assertEqual(row["weak_efficiency"], 1)
                else:
                    self.assertIsNone(row["weak_efficiency"])
            for name in ("matrix_summary.tsv", "weak_scaling_summary.tsv", "trial_summary.tsv",
                         "REPORT.md", "weak_scaling.png", "weak_scaling.pdf", "timing_matrix.png"):
                self.assertGreater((root / name).stat().st_size, 0)
            with (root / "weak_scaling_summary.tsv").open() as stream:
                weak = list(csv.DictReader(stream, delimiter="\t"))
            self.assertEqual(len(weak), 12)
            self.assertEqual({(int(r["gpus"]), int(r["shots"])) for r in weak},
                             {(1, 1000000), (2, 2000000), (4, 4000000), (8, 8000000)})
            self.assertIn("48/48; one run of 10 timed evaluations", (root / "REPORT.md").read_text())
            self.assertIn("t(1,1000000)/t(P,1000000P)", (root / "REPORT.md").read_text())

            def partial(directory, job, block):
                if (job["block"], job["shots"], job["gpus"], job["repeat"]) == (0, 1000000, 1, 0):
                    return None
                return synthetic_result(directory, job, block)

            with patch.object(bench, "completed", side_effect=partial):
                self.assertEqual(bench.summarize(root, saved, experiment), 47)
            rows = bench.read_json(root / "summary.json")["rows"]
            self.assertTrue(all(r["weak_efficiency"] is None for r in rows
                                if r["block"] == 0 and r["shots"] == 1000000*r["gpus"]))

    def test_worker_exactly_ten_calls_and_resume_integrity(self):
        # Exercise the real worker/control flow with a CPU CUDA-Q test double.
        # These synthetic artifacts exist only in a TemporaryDirectory.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plugin = root / "cudaq/lib/libnvqir-tensornet-mps-mqpu-shots.so"
            plugin.parent.mkdir(parents=True)
            plugin.write_text("CPU test plugin placeholder")
            parameters = [[float(i)] * 250 for i in range(10)]
            block = dict(parameters=parameters, parameters_sha256=bench.digest(parameters),
                         terms=[["I"*25, 1.0]], hamiltonian_sha256="test-hamiltonian",
                         parameter_count=250, term_count=1, num_qubits=25)
            saved = dict(workload={"blocks": [block]},
                         identity={"provenance": {"files": {"shots_plugin": {
                             "sha256": bench.file_digest(plugin)}}}})
            saved["workload_sha256"] = bench.digest(saved["workload"])
            bench.write_json(root / "workload.json", saved)
            ref = root / "references/block_0/result.json"
            bench.write_json(ref, {"energies": [float(i) for i in range(10)]})
            pool = [{"uuid": "GPU-test"}]
            trial_dir, job = bench.make_job(root, saved, "identity", pool, 0, 1000000, 1, 0)
            trial_dir.mkdir(parents=True)
            bench.write_json(trial_dir / "job.json", job)
            calls = []
            cudaq = types.ModuleType("cudaq")
            cudaq.__file__ = str(root / "cudaq/__init__.py")
            cudaq.set_target = lambda name: None
            cudaq.set_random_seed = lambda seed: None
            cudaq.get_target = lambda: types.SimpleNamespace(name=bench.TARGET, num_qpus=lambda: 1)
            cudaq.num_available_gpus = lambda: 1
            def observe(kernel, hamiltonian, *params, **kwargs):
                calls.append((list(params), kwargs))
                return types.SimpleNamespace(expectation=lambda: params[0])
            cudaq.observe = observe
            conversion = types.ModuleType("Qiskit_VQE.cudaq")
            conversion.qiskit_sparsepauliop_to_cudaq_spin = lambda op, **kwargs: op
            ansatz = types.ModuleType("Qiskit_VQE.efficientsu2")
            ansatz.efficient_su2_cudaq = lambda **kwargs: ("kernel", list(range(250)), [])
            qinfo = types.ModuleType("qiskit.quantum_info")
            qinfo.SparsePauliOp = types.SimpleNamespace(from_list=lambda terms: terms)
            modules = {"cudaq": cudaq, "qiskit": types.ModuleType("qiskit"),
                       "qiskit.quantum_info": qinfo,
                       "Qiskit_VQE": types.ModuleType("Qiskit_VQE"),
                       "Qiskit_VQE.cudaq": conversion, "Qiskit_VQE.efficientsu2": ansatz}
            original_read = Path.read_text
            def read(path, *args, **kwargs):
                if str(path) == "/proc/self/maps":
                    return str(plugin)
                return original_read(path, *args, **kwargs)
            environment = bench.child_environment(["GPU-test"])
            environment["CUDAQ_LOCAL"] = str(root)
            with patch.dict(os.environ, environment, clear=True), \
                 patch.dict("sys.modules", modules), patch.object(Path, "read_text", read):
                bench.run_worker(trial_dir / "job.json")
                result = bench.read_json(trial_dir / "worker_result.json")
                bench.validate_worker(result, job, block)
                self.assertEqual(len(calls), 13)
                self.assertEqual([params for params, _ in calls[3:]], parameters)
                self.assertTrue(all(options == {"shots_count": 1000000} for _, options in calls))
                self.assertEqual(result["energy_rmse"], 0)
                (trial_dir / "run.log").write_text("single GPU test\n")
                result["backend_evidence"] = bench.backend_trace("", 1, 1000000, 1)
                result["driver"] = {"returncode": 0,
                                   "log_sha256": bench.file_digest(trial_dir / "run.log")}
                result["payload_sha256"] = bench.digest(result)
                bench.write_json(trial_dir / "result.json", result)
                self.assertIsNotNone(bench.completed(trial_dir, job, block))
                bad = copy.deepcopy(result)
                bad["actual_evaluations"] = 9
                with self.assertRaises(ValueError):
                    bench.validate_worker(bad, job, block)
                result["seconds_per_energy_evaluation"] *= 2
                bench.write_json(trial_dir / "result.json", result)
                self.assertIsNone(bench.completed(trial_dir, job, block))


if __name__ == "__main__":
    unittest.main()
