"""CPU integration checks for the additional SEQ shot sweep; no GPUs used."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import benchmark_protein_shot_scaling as b


class ShotSweepTests(unittest.TestCase):
    def clean_env(self):
        return {k: v for k, v in os.environ.items()
                if not k.startswith(('VQE_', 'CUDA_VISIBLE'))}

    def test_no_argument_sweep_matrix_and_separate_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'new results'
            env = self.clean_env()
            env.update(VQE_SEQ_SCALING_MODE='dry-run', VQE_SEQ_SHOT_SCALING_ROOT=str(root),
                       VQE_SEQ_SCALING_ROOT='/must/not/use/existing/1M',
                       VQE_FIXED_SCALING_PROFILE='sieve-vqe', VQE_SEQ_SCALING_SHOTS='1000000')
            r = subprocess.run([str(b.PROJECT/'run_shot_scaling.sh')], env=env,
                               check=True, capture_output=True, text=True)
            plans, remaining = [], r.stdout.strip()
            while remaining:
                plan, end = json.JSONDecoder().raw_decode(remaining)
                plans.append(plan)
                remaining = remaining[end:].strip()
            self.assertEqual(len(plans), 3)
            for shots, plan in zip([2000000, 4000000, 8000000], plans):
                config = plan['configuration']
                self.assertEqual(config['shots'], shots)
                self.assertEqual(config['profile'], 'seq-vqe')
                self.assertFalse(config['partitioning'])
                self.assertEqual(config['gpu_counts'], [1, 2, 4, 8])
                self.assertEqual(config['timed_evaluations'], 10)
                self.assertEqual(config['independent_repeats'], 1)
                self.assertEqual(config['entanglement'], 'linear')
                self.assertEqual(len(config['proteins']), 55)
                self.assertEqual(plan['output'], str(root/f'{shots}shots'))
            self.assertEqual(sum(p['cases'] for p in plans), 660)
            self.assertEqual(sum(p['timed_evaluations'] for p in plans), 6600)
            self.assertFalse(root.exists(), 'dry-run must not create result files')
            r = subprocess.run([str(b.PROJECT/'run_shot_scaling.sh'), 'unexpected'],
                               env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 2)

    def test_worker_uses_selected_shots_for_exactly_ten_timed_calls(self):
        # Exercise the actual SEQ worker and result validator with a CPU observe stub.
        # Backend runtime behavior is not simulated or claimed by this check.
        for shots in [2000000, 4000000, 8000000]:
            for gpus in [1, 2, 4, 8]:
                with self.subTest(shots=shots, gpus=gpus), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    plugin = root/'cudaq/lib/libnvqir-tensornet-mps-mqpu-shots.so'
                    plugin.parent.mkdir(parents=True)
                    plugin.write_text('CPU fixture only')
                    parameters = [[i/10, i/20] * 10 for i in range(10)]
                    terms = [('II', 1.), ('ZZ', 2.)]
                    w = dict(num_qubits=2, parameters=parameters, terms=terms,
                             parameter_count=20, parameters_sha256=b.digest(parameters),
                             hamiltonian_sha256=b.digest(terms), max_bond=2)
                    workloads = {'fixture': w}
                    b.write_json(root/'workloads.json', dict(workloads=workloads, identity_sha256='id'))
                    expected = [sum(p) for p in parameters]
                    reference = root/'reference.json'
                    b.write_json(reference, {'energies': expected})
                    uuids = [f'GPU-{i}' for i in range(gpus)]
                    job = dict(kind='sample', protein_id='fixture', gpus=gpus, shots=shots,
                               gpu_uuids=uuids, plugin_sha256=b.file_digest(plugin),
                               workloads_path=str(root/'workloads.json'), workloads_sha256=b.digest(workloads),
                               identity_sha256='id', measurement_seed=0,
                               reference_path=str(reference), reference_sha256=b.file_digest(reference),
                               worker_result_path=str(root/'worker_result.json'))
                    b.write_json(root/'job.json', job)
                    calls = []
                    cudaq = types.ModuleType('cudaq')
                    cudaq.__file__ = str(root/'cudaq.py')
                    cudaq.set_target = lambda name: None
                    cudaq.set_random_seed = lambda seed: None
                    cudaq.get_target = lambda: types.SimpleNamespace(name=b.TARGET, num_qpus=lambda: 1)
                    cudaq.num_available_gpus = lambda: gpus

                    def observe(kernel, ham, *params, **options):
                        calls.append((list(params), options))
                        return types.SimpleNamespace(expectation=lambda: sum(params))

                    cudaq.observe = observe
                    qi = types.ModuleType('qiskit.quantum_info')
                    qi.SparsePauliOp = types.SimpleNamespace(from_list=lambda terms: terms)
                    convert = types.ModuleType('Qiskit_VQE.cudaq')
                    convert.qiskit_sparsepauliop_to_cudaq_spin = lambda op, **kw: op
                    ansatz = types.ModuleType('Qiskit_VQE.efficientsu2')
                    ansatz.efficient_su2_cudaq = lambda **kw: ('kernel', list(range(20)), [])
                    modules = {'cudaq': cudaq, 'qiskit': types.ModuleType('qiskit'),
                               'qiskit.quantum_info': qi, 'Qiskit_VQE': types.ModuleType('Qiskit_VQE'),
                               'Qiskit_VQE.cudaq': convert, 'Qiskit_VQE.efficientsu2': ansatz}
                    read_text = Path.read_text

                    def read_maps(path, *args, **kwargs):
                        return str(plugin) if str(path) == '/proc/self/maps' else read_text(path, *args, **kwargs)

                    with patch.object(b, 'SHOTS', shots):
                        env = b.child_environment(uuids, w)
                        env['CUDAQ_LOCAL'] = str(root)
                        self.assertEqual(env['VQE_SEQ_SCALING_SHOTS'], str(shots))
                        with patch.dict(sys.modules, modules), patch.dict(os.environ, env, clear=True), \
                                patch.object(Path, 'read_text', read_maps), contextlib.redirect_stdout(io.StringIO()):
                            b.run_worker(root/'job.json')
                            result = b.read_json(root/'worker_result.json')
                            b.validate_worker(result, job, w)
                    self.assertEqual(len(calls), 13)  # Three excluded warmups plus ten timed calls.
                    self.assertTrue(all(options == {'shots_count': shots} for _, options in calls))
                    self.assertEqual([p for p, _ in calls[3:]], parameters)
                    self.assertEqual(result['actual_evaluations'], 10)
                    self.assertEqual(result['energies'], expected)
                    self.assertEqual(result['shots_per_gpu'], [shots//gpus] * gpus)
                    self.assertEqual(result['aggregate_shots'], shots)

    def test_sweep_stops_after_failure_and_keeps_stage_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copy2(b.PROJECT/'run_shot_scaling.sh', root/'run_shot_scaling.sh')
            stub = root/'run.sh'
            stub.write_text('#!/usr/bin/env python3\nimport os, sys\n'
                            'print("fixture shots=" + os.environ["VQE_SEQ_SCALING_SHOTS"], flush=True)\n'
                            'sys.exit(7 if os.environ["VQE_SEQ_SCALING_SHOTS"] == "4000000" else 0)\n')
            stub.chmod(0o755)
            env = self.clean_env()
            env['VQE_SEQ_SHOT_SCALING_ROOT'] = str(root/'results')
            r = subprocess.run([str(root/'run_shot_scaling.sh')], env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 7)
            log = (root/'results/progress.log').read_text()
            self.assertIn('fixture shots=2000000', log)
            self.assertIn('fixture shots=4000000', log)
            self.assertNotIn('fixture shots=8000000', log)
            self.assertIn('sweep stopped', log)

    def test_wrong_summary_budget_fails_before_rewriting_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary = root/'scaling_summary.tsv'
            summary.write_text('existing results\n')
            identity = {'configuration': {'shots': 2000000}}
            experiment = dict(identity=identity, identity_sha256=b.digest(identity))
            saved = dict(identity_sha256=b.digest(identity))
            with patch.object(b, 'SHOTS', 1000000), self.assertRaisesRegex(ValueError, 'recorded shot budget'):
                b.summarize(root, saved, experiment)
            self.assertEqual(summary.read_text(), 'existing results\n')


if __name__ == '__main__':
    unittest.main()
