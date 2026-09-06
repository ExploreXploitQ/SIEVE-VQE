"""Exercise the actual shell validator with a recorded 3-GPU result.

The fixture is the 2026-09-05 3ckz run on physical GPUs 5,6,7: one epoch,
92 objective evaluations. Its shot fields are adapted in memory to the new
million-shot contract; the resulting records are synthetic validation inputs,
not million-shot GPU measurements. The original fixture is unchanged.
Temporary ancillary files cover the driver's file
and provenance checks; these CPU tests never launch CUDA-Q or access a GPU.
Set JQ_BINARY to test another jq version without changing the system jq.
"""

import ast
import copy
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import types
import unittest


APP = Path(__file__).resolve().parent
DRIVER = APP.parent / "run_optimization_scaling.sh"
FIXTURE = APP / "test_data" / "epoch_scaling_3ckz_3gpu.json"
JQ = shutil.which(os.environ.get("JQ_BINARY", "jq"))


def add_synthetic_call_timings(data):
    """Extend the real legacy fixture with explicitly synthetic timing data."""
    for block in data["block_hamiltonian_batches"]:
        durations = [(block["block"] + 1) * (i + 1) / 1000 for i in range(block["nfev"])]
        block.update(evaluation_times_s=durations,
                     energy_evaluation_count=len(durations),
                     energy_evaluation_total_s=sum(durations),
                     average_energy_evaluation_time_s=sum(durations) / len(durations))
    count = sum(b["energy_evaluation_count"] for b in data["block_hamiltonian_batches"])
    total = sum(b["energy_evaluation_total_s"] for b in data["block_hamiltonian_batches"])
    data["block_phase_trace"][0].update(energy_evaluation_count=count,
                                       energy_evaluation_total_s=total,
                                       average_energy_evaluation_time_s=total / count)
    return data


class EnergyCallTimingTests(unittest.TestCase):
    def test_actual_optimizer_method_times_calls_without_optimizer_overhead(self):
        # Execute the real method with a controlled clock and fake energy backend.
        # AST extraction avoids CUDA-Q imports and GPU initialization on CPU hosts.
        source = APP / "Qiskit_VQE/subspace_vqe.py"
        tree = ast.parse(source.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SubspaceVQE")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_optimize_block_local")
        module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), method], type_ignores=[])
        clock = types.SimpleNamespace(value=0.0)
        durations = iter([0.125, 0.375, 0.5])

        def energy(k, params, qpus):
            clock.value += next(durations)
            return float(sum(params))

        def optimizer(cost, params, **kwargs):
            for _ in range(3):
                clock.value += 2.0  # Optimizer work before the energy call.
                value = cost(params)
                clock.value += 1.0  # Optimizer work after the energy call.
            return types.SimpleNamespace(x=params, fun=value)

        namespace = dict(os=types.SimpleNamespace(environ={}),
                         time=types.SimpleNamespace(perf_counter=lambda: clock.value),
                         np=types.SimpleNamespace(array=lambda x, **kw: list(x),
                                                  argmin=lambda x: min(range(len(x)), key=x.__getitem__)),
                         minimize=optimizer)
        exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
        instance = types.SimpleNamespace(
            _block_params=[[0.0] * 20], checkpoint_manager=None,
            _evaluate_block_energy_local=energy, _nfev_lock=threading.Lock(), nfev=0,
            block_maxiter=30, backend_hbatch=False, surplus_gpu_mode="shots", shots=1000,
            _block_qiskit_hamiltonians=[types.SimpleNamespace(to_list=lambda: [("ZZ", 1.0)])],
            _hamiltonian_blocks_cache=[[0, 1]], _hbatch_trace_lock=threading.Lock(),
            _block_hamiltonian_batch_trace=[], _block_energy_trace=[])
        namespace["_optimize_block_local"](instance, 0, [0])
        record = instance._block_hamiltonian_batch_trace[0]
        self.assertEqual(record["evaluation_times_s"], [0.125, 0.375, 0.5])
        self.assertEqual(record["energy_evaluation_count"], instance.nfev)
        self.assertEqual(instance.nfev, 3)
        self.assertEqual(record["energy_evaluation_total_s"], 1.0)
        self.assertAlmostEqual(record["average_energy_evaluation_time_s"], 1 / 3)
        self.assertEqual(record["wall_time_s"], 10.0)
        self.assertAlmostEqual(record["seconds_per_objective_evaluation"], 10 / 3)


@unittest.skipUnless(JQ, "jq is required")
class EpochValidatorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.project = self.root / "project"
        self.app = self.project / "VQE_Docking"
        self.app.mkdir(parents=True)
        self.driver = self.project / DRIVER.name
        self.source = DRIVER.read_text()
        self.driver.write_text(self.source)
        self.driver.chmod(0o755)
        self.loader = self.project / "load_driver.sh"
        # Load the actual initialization and functions, before the CLI dispatch.
        self.loader.write_text(self.source.split('\nmkdir -p "$BENCHMARK_ROOT"\n', 1)[0])
        for name in ["Main.py", "Qiskit_VQE/subspace_vqe.py", "Qiskit_VQE/graph_mincut.py"]:
            path = self.app / name
            path.parent.mkdir(exist_ok=True)
            path.write_text("# Inert source used for fingerprint tests.\n")
        launcher = self.app / "run.sh"
        launcher.write_text("#!/bin/bash\nprintf 'unexpected application launch\\n' >&2\nexit 91\n")
        launcher.chmod(0o755)
        (self.root / "setup_local_cudaq.sh").write_text("# Inert setup fixture.\n")
        local = self.root / "cudaq_local"
        plugin = local / "cudaq/lib/libnvqir-tensornet-mps-mqpu-shots.so"
        plugin.parent.mkdir(parents=True)
        plugin.write_text("inert backend fingerprint fixture\n")
        backend = self.root / "custom_backend"
        backend.mkdir()
        for name in ["simulator_mps_dist.cu", "sharded_mps.cuh"]:
            (backend / name).write_text("// Inert source fixture.\n")
        (self.app / "ground_truth_energies.json").write_text(json.dumps({"records": [{
            "protein_id": "3ckz", "sequence": "VKDRS", "residues": 5,
            "qubits": 7, "component_sizes": [7], "nonidentity_terms": 14,
        }]}))
        self.output = self.root / "results"
        self.case = self.output / "shots/3ckz/3gpu"
        self.result = self.case / "results/sieve_vqe_linear/3ckz"
        self.result.mkdir(parents=True)
        self.summary = self.result / "stage_summary.json"
        self.data = json.loads(FIXTURE.read_text())
        self.data["final_shots"] = 1000000
        for block in self.data["block_hamiltonian_batches"]:
            block["shots_per_qpu"] = [1000000]
            block["statistical_shots_per_term"] = 1000000
            block["aggregate_qpu_shots"] = 1000000
        self.summary.write_text(json.dumps(self.data))
        ancillary = {
            "System_Energy/energy_list_3ckz.txt": "14.2225\n7.3125\n",
            "Optimized_Parameters/final_params_3ckz.npy": "presence-check fixture",
            "Structures/3ckz_sieve_vqe_linear.xyz": "presence-check fixture",
            "Prob_distribution/prob_distribution_3ckz.txt": "0000000: 1.0\n",
        }
        for name, content in ancillary.items():
            p = self.result / name
            p.parent.mkdir(exist_ok=True)
            p.write_text(content)
        (self.result / "COMPLETED.json").write_text(json.dumps({
            "metadata": {"protein_id": "3ckz", "strategy": "sieve_vqe_linear", "shots": 1000000, "num_qubits": 7},
            "details": {
                "energy_file": "System_Energy/energy_list_3ckz.txt",
                "params_file": "Optimized_Parameters/final_params_3ckz.npy",
                "probability_file": "Prob_distribution/prob_distribution_3ckz.txt",
                "structure_directory": "Structures",
            },
        }))
        (self.case / "case_driver_timing.json").write_text(json.dumps({
            "application_exit_status": 0, "wall_time_s": 25.0,
            "started_at": "2026-09-05T17:21:12-04:00", "finished_at": "2026-09-05T17:21:37-04:00",
        }))
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        (bin_dir / "jq").symlink_to(JQ)
        # Any accidental hardware query fails the test rather than touching GPUs.
        gpu_query = bin_dir / "nvidia-smi"
        gpu_query.write_text("#!/bin/bash\nprintf 'unexpected GPU query\\n' >&2\nexit 92\n")
        gpu_query.chmod(0o755)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("VQE_", "CUDAQ_"))}
        self.env.update(
            PATH=str(bin_dir) + os.pathsep + self.env["PATH"],
            CUDAQ_LOCAL=str(local), CUDAQ_CUSTOM_BACKEND=str(backend),
            VQE_VISIBLE_GPUS="2,3,4,5,6,7", VQE_BENCHMARK_GPU_COUNTS="3",
            VQE_BENCHMARK_PROTEINS="3ckz", VQE_BENCHMARK_ROOT=str(self.output),
            VQE_BENCHMARK_SUMMARY_ONLY="1",
        )
        config = self.shell('expected_config 3ckz 3 "5,6,7"')
        self.assertEqual(config.returncode, 0, config.stderr)
        self.config = self.case / "benchmark_config.env"
        self.config.write_text(config.stdout)

    def shell(self, expression):
        return subprocess.run(
            ["bash", "-c", 'source "$1"; ' + expression, "test", str(self.loader)],
            env=self.env, cwd=self.project, capture_output=True, text=True,
        )

    def refresh(self):
        run = subprocess.run(["bash", str(self.driver)], env=self.env, cwd=self.project,
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stderr, "")
        with (self.output / "case_status.tsv").open() as f:
            return list(csv.DictReader(f, delimiter="\t"))[0]

    def use_legacy_config(self):
        run = self.shell('printf "%s\\n%s\\n" "$LEGACY_VALIDATOR_DRIVER_SHA256" "$LEGACY_VALIDATOR_SOURCE_FINGERPRINT"')
        self.assertEqual(run.returncode, 0, run.stderr)
        driver_hash, source_hash = run.stdout.splitlines()
        content = re.sub(r"(?m)^benchmark_driver_sha256=.*$", "benchmark_driver_sha256=" + driver_hash, self.config.read_text())
        content = re.sub(r"(?m)^source_fingerprint=.*$", "source_fingerprint=" + source_hash, content)
        self.config.write_text(content)

    def test_recorded_structure_with_synthetic_shot_budget_produces_summary_rows(self):
        self.assertEqual(self.refresh()["status"], "complete")
        with (self.output / "epoch_scaling_summary.tsv").open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["aggregate_objective_evaluations"], "92")
        self.assertEqual(rows[0]["runtime_block_sizes"], "2/3/2")
        self.assertEqual(rows[0]["shots"], "1000000")
        with (self.output / "block_scaling_summary.tsv").open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        self.assertEqual([int(r["actual_objective_evaluations"]) for r in rows], [30, 32, 30])
        self.assertTrue(all(r["average_energy_evaluation_time_s"] == "" for r in rows))

    def test_old_thousand_shot_result_is_not_reused(self):
        self.summary.write_text(FIXTURE.read_text())
        self.assertEqual(self.refresh()["status"], "incomplete_or_config_mismatch")

    def test_default_dry_run_selects_million_shots_and_four_gpu_counts(self):
        env = dict(self.env, VQE_BENCHMARK_DRY_RUN="1", VQE_VISIBLE_GPUS="0,1,2,3,4,5,6,7")
        env.pop("VQE_BENCHMARK_GPU_COUNTS")
        run = subprocess.run(["bash", str(self.driver)], env=env, cwd=self.project,
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("GPU counts: 1,2,4,8; total cases: 4", run.stdout)
        self.assertIn("shots=1000000", run.stdout)
        cases = [line.split("\t") for line in run.stdout.splitlines() if line.startswith("3ckz\t")]
        self.assertEqual([r[3] for r in cases], ["1 GPU(s)", "2 GPU(s)", "4 GPU(s)", "8 GPU(s)"])

    def test_direct_call_averages_are_exported_for_blocks_and_epoch(self):
        data = add_synthetic_call_timings(copy.deepcopy(self.data))
        self.summary.write_text(json.dumps(data))
        self.assertEqual(self.refresh()["status"], "complete")
        with (self.output / "block_scaling_summary.tsv").open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        blocks = sorted(data["block_hamiltonian_batches"], key=lambda b: b["block"])
        for row, block in zip(rows, blocks):
            self.assertEqual(float(row["average_energy_evaluation_time_s"]),
                             sum(block["evaluation_times_s"]) / block["nfev"])
            self.assertNotEqual(row["average_energy_evaluation_time_s"], row["seconds_per_objective_evaluation"])
        with (self.output / "epoch_scaling_summary.tsv").open() as f:
            epoch = list(csv.DictReader(f, delimiter="\t"))[0]
        weighted_mean = sum(b["energy_evaluation_total_s"] for b in blocks) / 92
        self.assertEqual(float(epoch["average_energy_evaluation_time_s"]), weighted_mean)
        self.assertEqual(int(epoch["energy_evaluation_count"]), 92)
        self.assertNotAlmostEqual(weighted_mean, sum(b["average_energy_evaluation_time_s"] for b in blocks) / 3)

    def test_legacy_validator_failure_is_recovered_without_rewriting_provenance(self):
        self.use_legacy_config()
        before = self.config.read_bytes()
        (self.case / "FAILED").write_text("status=0\n")
        self.assertEqual(self.refresh()["status"], "complete")
        self.assertFalse((self.case / "FAILED").exists())
        self.assertEqual(self.config.read_bytes(), before)

    def test_changed_scientific_source_still_rejects_legacy_results(self):
        self.use_legacy_config()
        (self.app / "Main.py").write_text("# Different experiment.\n")
        (self.case / "FAILED").write_text("status=0\n")
        self.assertEqual(self.refresh()["status"], "failed")
        self.assertTrue((self.case / "FAILED").exists())

    def test_unknown_driver_is_not_accepted(self):
        self.config.write_text(re.sub(r"(?m)^benchmark_driver_sha256=.*$", "benchmark_driver_sha256=" + "0" * 64, self.config.read_text()))
        self.assertEqual(self.refresh()["status"], "incomplete_or_config_mismatch")

    def test_failed_application_is_not_recovered(self):
        timing = self.case / "case_driver_timing.json"
        data = json.loads(timing.read_text())
        data["application_exit_status"] = 1
        timing.write_text(json.dumps(data))
        (self.case / "FAILED").write_text("status=1\n")
        self.assertEqual(self.refresh()["status"], "failed")
        self.assertTrue((self.case / "FAILED").exists())

    def test_invalid_records_are_rejected_without_jq_runtime_errors(self):
        expression = self.source.split('--argjson qubits "${PROTEIN_QUBITS[$protein_id]}" \'', 1)[1].split('\' "$stage_summary"', 1)[0]
        mutations = [
            ("num_blocks", lambda d: d["block_phase_trace"][0].update(num_blocks="3")),
            ("missing_blocks", lambda d: d["block_phase_trace"][0].pop("num_blocks")),
            ("fractional_blocks", lambda d: d["block_phase_trace"][0].update(num_blocks=2.5)),
            ("block_count", lambda d: d["block_phase_trace"][0].update(num_blocks=4)),
            ("qubit_coverage", lambda d: d["block_hamiltonian_batches"][0].update(block_qubits=[0, 0])),
            ("gpu_coverage", lambda d: d["block_hamiltonian_batches"][0].update(qpu_ids=[9])),
            ("shot_total", lambda d: d["block_hamiltonian_batches"][0].update(shots_per_qpu=[999])),
            ("term_count", lambda d: d["block_hamiltonian_batches"][0].update(hamiltonian_terms_per_qpu=[999])),
            ("nfev_total", lambda d: d.update(num_function_evaluations=93)),
            ("wrong_budget", lambda d: d.update(block_maxiter=20)),
        ]
        args = [JQ, "-e", "--arg", "strategy", "sieve_vqe_linear", "--arg", "target", "tensornet-mps-mqpu-shots",
                "--arg", "gpu_mask", "5,6,7", "--argjson", "shots", "1000000", "--argjson", "gpu_count", "3", "--argjson", "qubits", "7", expression]
        for label, mutate in mutations:
            with self.subTest(label=label):
                data = copy.deepcopy(self.data)
                mutate(data)
                run = subprocess.run(args, input=json.dumps(data), text=True, capture_output=True)
                self.assertEqual(run.returncode, 1, run.stderr)
                self.assertEqual(run.stdout.strip(), "false")
                self.assertEqual(run.stderr, "")

        timed = add_synthetic_call_timings(copy.deepcopy(self.data))
        timing_mutations = [
            ("missing_duration", lambda d: d["block_hamiltonian_batches"][0]["evaluation_times_s"].pop()),
            ("negative_duration", lambda d: d["block_hamiltonian_batches"][0]["evaluation_times_s"].__setitem__(0, -1)),
            ("nonnumeric_duration", lambda d: d["block_hamiltonian_batches"][0]["evaluation_times_s"].__setitem__(0, "bad")),
            ("wrong_average", lambda d: d["block_hamiltonian_batches"][0].update(average_energy_evaluation_time_s=100)),
            ("wrong_total", lambda d: d["block_hamiltonian_batches"][0].update(energy_evaluation_total_s=100)),
            ("missing_block_average", lambda d: d["block_hamiltonian_batches"][0].pop("average_energy_evaluation_time_s")),
            ("wrong_epoch_count", lambda d: d["block_phase_trace"][0].update(energy_evaluation_count=90)),
            ("wrong_epoch_average", lambda d: d["block_phase_trace"][0].update(average_energy_evaluation_time_s=100)),
            ("wrong_epoch_total", lambda d: d["block_phase_trace"][0].update(energy_evaluation_total_s=100)),
        ]
        for label, mutate in timing_mutations:
            with self.subTest(label=label):
                data = copy.deepcopy(timed)
                mutate(data)
                run = subprocess.run(args, input=json.dumps(data), text=True, capture_output=True)
                self.assertEqual(run.returncode, 1, run.stderr)
                self.assertEqual(run.stdout.strip(), "false")
                self.assertEqual(run.stderr, "")


if __name__ == "__main__":
    unittest.main()
