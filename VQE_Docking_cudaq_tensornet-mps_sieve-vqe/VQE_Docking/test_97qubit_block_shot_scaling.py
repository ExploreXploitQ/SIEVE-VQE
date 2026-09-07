"""CPU checks for protein isolation, workload validation, and timing exports."""
import copy
import csv
import json
import os
from pathlib import Path
import subprocess
import tempfile
import types
import unittest
from unittest.mock import patch

import benchmark_97qubit_block_shot_scaling as suite

engine = suite.engine


class Other97QTests(unittest.TestCase):
    def test_launcher_contract_without_backend_or_gpu_access(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'absent'
            env = dict(os.environ, VQE_BLOCK_SCALING_MODE='dry-run',
                       VQE_97Q_BLOCK_SCALING_ROOT=str(root),
                       VQE_VISIBLE_GPUS='0,1,2,3,4,5,6,7', CUDAQ_LOCAL='/missing')
            result = subprocess.run([str(suite.LAUNCHER)], env=env, capture_output=True, text=True, check=True)
            plan = json.loads(result.stdout)
            self.assertFalse(root.exists())
            self.assertEqual(plan['configurations'], 384)
            self.assertEqual(plan['timed_sample_evaluations'], 3840)
            self.assertEqual(plan['analytic_reference_processes'], 24)
            self.assertEqual({p['protein'] for p in plan['proteins']},
                             {'3d7z', '4aoi', '4cig', '4clj', '4fp1', '4tmk', '5nkb', '6udv'})
            for p in plan['proteins']:
                self.assertEqual(p['gpu_counts'], [1, 2, 4, 8])
                self.assertEqual(p['shot_counts'], [1000000, 2000000, 4000000, 8000000])
                self.assertEqual(p['timed_evaluations'], 10)
                self.assertEqual(p['warmups'], 3)
                self.assertEqual(p['repeats'], 1)
                self.assertEqual(p['entanglement'], 'linear')
            self.assertEqual(plan['masks']['8'], list('76543210'))
            invalid = subprocess.run([str(suite.LAUNCHER), '--anything'], env=env, capture_output=True)
            self.assertEqual(invalid.returncode, 2)

    def test_preparation_and_resume_are_protein_specific(self):
        # Three connected chains give exact 25/36/36 components without GPU work.
        terms = [('I'*97, 3.)]
        for start, end in [(0, 25), (25, 61), (61, 97)]:
            for q in range(start, end-1):
                label = ['I'] * 97
                label[96-q] = label[95-q] = 'Z'
                terms.append((''.join(label), 1.))
        hamiltonian = types.SimpleNamespace(num_qubits=97, to_list=lambda: terms)
        module = types.ModuleType('ground_truth_energy')
        module.build_hamiltonian = lambda sequence: hamiltonian
        module.canonical_terms = lambda h: (3., [], 'catalog-hash')
        p = dict(protein_id='3d7z', sequence='sequence-a', qubits=97, hamiltonian_sha256='catalog-hash')
        q = dict(p, protein_id='6udv', sequence='sequence-b')
        with tempfile.TemporaryDirectory() as directory, patch.dict('sys.modules', {'ground_truth_energy': module}):
            root = Path(directory)
            identity = dict(configuration=suite.configuration(p))
            saved = suite.prepare(root/'3d7z', identity, p)
            other = suite.prepare(root/'6udv', dict(configuration=suite.configuration(q)), q)
            self.assertEqual(saved['workload']['protein'], '3d7z')
            self.assertEqual(other['workload']['protein'], '6udv')
            self.assertNotEqual(saved['workload_sha256'], other['workload_sha256'])
            for block in saved['workload']['blocks']:
                self.assertEqual(len(block['parameters']), 10)
                self.assertTrue(all(len(v) == 10*block['num_qubits'] for v in block['parameters']))
            self.assertEqual(suite.prepare(root/'3d7z', identity, p), saved)
            with self.assertRaisesRegex(ValueError, 'changed'):
                suite.prepare(root/'3d7z', dict(configuration=suite.configuration(q)), q)
            bad = copy.deepcopy(saved)
            bad['workload']['sequence'] = 'changed'
            engine.write_json(root/'3d7z/workload.json', bad)
            with self.assertRaisesRegex(ValueError, 'content hash'):
                suite.prepare(root/'3d7z', identity, p)
            with self.assertRaisesRegex(ValueError, 'differs from the original catalog'):
                suite.prepare(root/'wrong-hamiltonian', identity, dict(p, hamiltonian_sha256='wrong'))

    def test_combined_summary_keeps_protein_baselines_separate(self):
        # Synthetic times test bookkeeping only, never scientific performance.
        selected = suite.proteins()[:2]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for protein, factor in zip(selected, (1., 5.)):
                folder = root / protein['protein_id']
                saved = dict(workload_sha256=protein['protein_id'],
                    workload=dict(protein=protein['protein_id'], blocks=[{}, {}, {}]),
                    identity={'provenance': {'files': {'shots_plugin': {'sha256': 'test'}}}})
                experiment = dict(identity_sha256='test', hardware=[{'uuid': str(i)} for i in range(8)])
                for block in range(3):
                    engine.write_json(folder/f'references/block_{block}/result.json', {'energies': [0.]*10})

                def completed(path, job, block):
                    if job['block'] != 0 or job['shots'] != 1000000 or job['gpus'] not in (1, 2):
                        return None
                    t = factor / job['gpus']
                    result = dict(actual_evaluations=10, evaluation_phase_wall_s=t*10,
                        seconds_per_energy_evaluation=t, warmup_wall_s=.1,
                        driver={'process_wall_s': t*10+1}, energy_rmse=0., energy_errors=[0.]*10,
                        shots_per_gpu=engine.shot_counts(job['shots'], job['gpus']),
                        evaluation_times_s=[t]*10, energies=[0.]*10, reference_energies=[0.]*10,
                        parameters_sha256='parameters', hamiltonian_sha256=protein['protein_id'])
                    engine.write_json(path/'result.json', result)
                    return result

                with patch.object(engine, 'completed', side_effect=completed):
                    self.assertEqual(suite.summarize_protein(folder, saved, experiment), 2)
                self.assertTrue((folder/'REPORT.md').read_text().startswith(f'# {protein["protein_id"]} '))
            self.assertEqual(suite.aggregate(root, selected), 4)
            with (root/'matrix_summary.tsv').open() as stream:
                rows = list(csv.DictReader(stream, delimiter='\t'))
            self.assertEqual(len(rows), 4)
            self.assertEqual([float(r['mean_s_per_eval']) for r in rows], [1., .5, 5., 2.5])
            self.assertEqual([float(r['same_shot_speedup']) for r in rows], [1., 2., 1., 2.])
            with (root/'energy_evaluations.tsv').open() as stream:
                calls = list(csv.DictReader(stream, delimiter='\t'))
            self.assertEqual(len(calls), 40)
            self.assertEqual({r['protein_id'] for r in calls}, {p['protein_id'] for p in selected})
            self.assertTrue(all(r['protein_id'] == r['hamiltonian_sha256'] for r in calls))
            self.assertEqual(engine.read_json(root/'suite_status.json')['expected_configurations'], 96)


if __name__ == '__main__':
    unittest.main()
