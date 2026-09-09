"""CPU regression checks for variable partitions and isolated scaling baselines."""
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

import benchmark_remaining_block_shot_scaling as suite

engine = suite.engine


class RemainingProteinTests(unittest.TestCase):
    def test_no_argument_launcher_covers_exact_complement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'absent'
            env = dict(os.environ, VQE_BLOCK_SCALING_MODE='dry-run',
                       VQE_REMAINING_BLOCK_SCALING_ROOT=str(root),
                       VQE_VISIBLE_GPUS='0,1,2,3,4,5,6,7', CUDAQ_LOCAL='/missing')
            result = subprocess.run([str(suite.LAUNCHER)], env=env,
                                    text=True, capture_output=True, check=True)
            plan = json.loads(result.stdout)
            original = engine.read_json(suite.CATALOG)['proteins']
            self.assertEqual({p['protein'] for p in plan['proteins']},
                             {p['protein_id'] for p in original if p['qubits'] != 97})
            self.assertEqual(len(plan['proteins']), 46)
            self.assertEqual(plan['configurations'], 2016)
            self.assertEqual(plan['timed_sample_evaluations'], 20160)
            self.assertEqual(plan['analytic_reference_processes'], 126)
            self.assertFalse(root.exists())
            for p in plan['proteins']:
                self.assertEqual(p['gpu_counts'], [1, 2, 4, 8])
                self.assertEqual(p['shot_counts'], [1000000, 2000000, 4000000, 8000000])
                self.assertEqual(p['timed_evaluations'], 10)
                self.assertEqual(p['warmups'], 3)
                self.assertEqual(p['repeats'], 1)
                self.assertEqual(p['entanglement'], 'linear')
                self.assertEqual(p['target'], 'tensornet-mps-mqpu-shots')
                self.assertEqual(sum(p['block_sizes']), p['protein_qubits'])
            self.assertEqual(plan['masks']['8'], list('76543210'))
            invalid = subprocess.run([str(suite.LAUNCHER), '--anything'], env=env,
                                     capture_output=True)
            self.assertEqual(invalid.returncode, 2)

    def test_matrix_handles_one_two_and_three_blocks(self):
        for count in (1, 2, 3):
            with self.subTest(blocks=count):
                cases = list(suite.trials(count))
                expected = {(b, s, g, 0) for b in range(count)
                            for s in engine.SHOT_COUNTS for g in engine.GPU_COUNTS}
                self.assertEqual(set(cases), expected)
                self.assertEqual(len(cases), len(expected))
                self.assertEqual(cases, list(suite.trials(count)))
        by_qubits = {p['qubits']: p['block_sizes'] for p in suite.proteins()}
        self.assertEqual(by_qubits[7], [7])
        self.assertEqual(by_qubits[18], [9, 9])
        self.assertEqual(by_qubits[87], [23, 32, 32])

    def test_catalog_rejects_changed_or_missing_partitions(self):
        data = engine.read_json(suite.BLOCK_CATALOG)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'catalog.json'
            bad = copy.deepcopy(data)
            bad['source_catalog_sha256'] = 'changed'
            engine.write_json(path, bad)
            with patch.object(suite, 'BLOCK_CATALOG', path):
                with self.assertRaisesRegex(ValueError, 'catalog changed'):
                    suite.proteins()
                bad = copy.deepcopy(data)
                bad['proteins'].pop()
                engine.write_json(path, bad)
                with self.assertRaisesRegex(ValueError, 'exactly the remaining 46'):
                    suite.proteins()

    def test_preparation_reconstructs_variable_blocks_and_protects_resume(self):
        for sizes in ([7], [9, 9], [11, 11, 11]):
            with self.subTest(sizes=sizes), tempfile.TemporaryDirectory() as directory:
                # Synthetic disconnected chains exercise partition handling only.
                n = sum(sizes)
                terms, groups, start = [('I' * n, 3.)], [], 0
                for size in sizes:
                    group = list(range(start, start + size))
                    groups.append(group)
                    for q in group[:-1]:
                        label = ['I'] * n
                        label[n - 1 - q] = label[n - 2 - q] = 'Z'
                        terms.append((''.join(label), 1.))
                    start += size
                h = types.SimpleNamespace(num_qubits=n, to_list=lambda: terms)
                module = types.ModuleType('ground_truth_energy')
                module.build_hamiltonian = lambda sequence: h
                module.canonical_terms = lambda h: (3., [], 'catalog-hash')
                p = dict(protein_id='synthetic', sequence='synthetic', qubits=n,
                         hamiltonian_sha256='catalog-hash', block_sizes=sizes,
                         block_qubits=groups,
                         block_term_counts=[s - 1 + (i == 0) for i, s in enumerate(sizes)])
                identity = dict(configuration=suite.configuration(p))
                root = Path(directory)
                with patch.dict('sys.modules', {'ground_truth_energy': module}):
                    saved = suite.prepare(root, identity, p)
                    self.assertEqual(saved['workload']['num_qubits'], n)
                    self.assertEqual(saved['workload']['crossing_terms'], 0)
                    self.assertTrue(saved['workload']['reconstruction_verified'])
                    for i, block in enumerate(saved['workload']['blocks']):
                        self.assertEqual(block['qubits'], groups[i])
                        self.assertEqual(len(block['parameters']), 10)
                        self.assertTrue(all(len(v) == 10 * sizes[i] for v in block['parameters']))
                    initial_hash = engine.file_digest(root / 'workload.json')
                    self.assertEqual(suite.prepare(root, identity, p), saved)
                    self.assertEqual(engine.file_digest(root / 'workload.json'), initial_hash)
                    with self.assertRaisesRegex(ValueError, 'changed'):
                        suite.prepare(root, {}, p)
                    bad = copy.deepcopy(saved)
                    bad['workload']['blocks'][0]['parameters'][0][0] += .1
                    engine.write_json(root / 'workload.json', bad)
                    with self.assertRaisesRegex(ValueError, 'content hash'):
                        suite.prepare(root, identity, p)
                    with self.assertRaisesRegex(ValueError, 'differs from the original catalog'):
                        suite.prepare(root / 'wrong', identity, dict(p, hamiltonian_sha256='wrong'))
                    with self.assertRaisesRegex(ValueError, 'exact components differ'):
                        suite.prepare(root / 'wrong-blocks', identity, dict(p, block_qubits=[]))

    def test_summaries_plots_and_baselines_for_variable_blocks(self):
        # Synthetic timings validate bookkeeping; they are not GPU measurements.
        selected = [next(p for p in suite.proteins() if p['qubits'] == n) for n in (7, 18, 33)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for protein, factor in zip(selected, (1., 5., 11.)):
                folder = root / protein['protein_id']
                saved = dict(workload_sha256=protein['protein_id'],
                    workload=dict(protein=protein['protein_id'],
                                  blocks=[{'num_qubits': s} for s in protein['block_sizes']]),
                    identity={'provenance': {'files': {'shots_plugin': {'sha256': 'test'}}}})
                experiment = dict(identity_sha256='test', hardware=[{'uuid': str(i)} for i in range(8)])
                for block in range(len(protein['block_sizes'])):
                    engine.write_json(folder/f'references/block_{block}/result.json', {'energies': [0.]*10})

                def completed(path, job, block):
                    # Different protein/block baselines must never be mixed.
                    t = factor * (job['block'] + 1) * job['shots'] / 1000000 / job['gpus']
                    result = dict(actual_evaluations=10, evaluation_phase_wall_s=t*10,
                        seconds_per_energy_evaluation=t, warmup_wall_s=.1,
                        driver={'process_wall_s': t*10+1}, energy_rmse=0., energy_errors=[0.]*10,
                        shots_per_gpu=engine.shot_counts(job['shots'], job['gpus']),
                        evaluation_times_s=[t]*10, energies=[0.]*10, reference_energies=[0.]*10,
                        parameters_sha256='parameters', hamiltonian_sha256=protein['protein_id'])
                    engine.write_json(path/'result.json', result)
                    return result

                with patch.object(suite, 'completed', side_effect=completed):
                    self.assertEqual(suite.summarize_protein(folder, saved, experiment, plots=True),
                                     suite.configuration_count(protein))
                for row in engine.read_json(folder/'summary.json')['rows']:
                    self.assertEqual(row['same_shot_speedup'], row['gpus'])
                    if row['shots'] == 1000000 * row['gpus']:
                        self.assertEqual(row['weak_efficiency'], 1)
                for name in ('seconds_per_evaluation.png', 'strong_speedup.pdf',
                             'weak_scaling.png', 'timing_matrix.png'):
                    self.assertGreater((folder/name).stat().st_size, 0)

            self.assertEqual(suite.aggregate(root, selected), 96)
            with (root/'energy_evaluations.tsv').open() as stream:
                calls = list(csv.DictReader(stream, delimiter='\t'))
            self.assertEqual(len(calls), 960)
            self.assertEqual({int(r['protein_qubits']) for r in calls}, {7, 18, 33})
            self.assertEqual({int(r['block_qubits']) for r in calls}, {7, 9, 11})
            self.assertTrue(all(r['protein_id'] == r['hamiltonian_sha256'] for r in calls))
            self.assertEqual(engine.read_json(root/'suite_status.json')['expected_configurations'], 96)

            def partial(path, job, block):
                if job['block'] == 1 and job['gpus'] == 1 and job['shots'] == 1000000:
                    return None
                return completed(path, job, block)

            with patch.object(suite, 'completed', side_effect=partial):
                self.assertEqual(suite.summarize_protein(folder, saved, experiment), 47)
            rows = engine.read_json(folder/'summary.json')['rows']
            self.assertTrue(all(r['weak_efficiency'] is None for r in rows
                                if r['block'] == 1 and r['shots'] == 1000000*r['gpus']))
            self.assertTrue(all(r['same_shot_speedup'] is None for r in rows
                                if r['block'] == 1 and r['shots'] == 1000000))
            self.assertEqual(suite.aggregate(root, selected), 95)


if __name__ == '__main__':
    unittest.main()
