"""Contracts for sampled statevector scaling; CPU-only tests."""
import csv
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from benchmark_dense_scaling import configuration
from dense_scaling_backends import energy_from_counts
from dense_scaling_common import aggregate, task_layout, allocate_groups
from dense_shot_summary import write_whole_protein_scaling
from statevector_shot_worker import qiskit_order_counts

class SampledStatevectorTests(unittest.TestCase):
    def test_config_separates_analytic_and_sampled(self):
        with patch.dict(os.environ, {'VQE_FIXED_SCALING_PROFILE':'sieve-vqe'}, clear=True):
            old=configuration()
            self.assertEqual((old['shots'],old['parallel_modes']),(0,['hamiltonian']))
            with patch.dict(os.environ,{'VQE_DENSE_SHOTS':'1000'}):
                new=configuration()
                self.assertEqual((new['shots'],new['parallel_modes']),(1000,['shots']))
                self.assertEqual(new['gpu_counts'],[1,2,4,8])
                self.assertEqual(len(new['proteins']),55)
                self.assertEqual(new['evaluations'],10)
                self.assertIsNone(new['optimizer'])
                with patch.dict(os.environ,{'VQE_DENSE_PARALLEL_MODES':'hamiltonian'}):
                    with self.assertRaises(ValueError):configuration()

    def test_bit_order_and_sampled_energy(self):
        # CUDA-Q q0 q1: |10>; Pauli IZ acts on q0, ZI on q1.
        counts=qiskit_order_counts({'10':750,'01':250},2)
        self.assertEqual(counts,{'01':750,'10':250})
        self.assertEqual(energy_from_counts(counts,[['II',.5],['IZ',1],['ZI',2]],1000),1.)
        with self.assertRaises(ValueError):qiskit_order_counts({'100':1000},2)
        with self.assertRaises(ValueError):energy_from_counts({'01':999},[['IZ',1]],1000)

    def test_all_terms_on_each_shard_with_fixed_total_samples(self):
        bs=[dict(block=i,num_qubits=q,term_count=20,terms=[['II',5],['IZ',1],['ZI',2]])
            for i,q in enumerate([25,36,36])]
        for g in (1,2,4,8):
            groups=allocate_groups(dict(partitioning=True,blocks=bs),g)
            self.assertEqual(sorted(q for group in groups for q in group),list(range(g)))
            if g>=3:self.assertEqual(len(groups),3)
            for group in groups:
                const,tasks=task_layout(bs[0],group,'shots',1000)
                self.assertEqual(sum(t['shots'] for t in tasks),1000)
                self.assertTrue(all(t['term_indices']==[1,2] for t in tasks))
                energies=[(-1 if i%2 else 1) for i in range(len(tasks))]
                expected=5+sum(t['shots']*e for t,e in zip(tasks,energies))/1000
                self.assertAlmostEqual(aggregate(const,tasks,energies),expected)

    def test_scaling_uses_whole_wall_and_matched_cohort(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'identity.json').write_text(json.dumps({'configuration':{'gpu_counts':[1,2,4,8]}}))
            rows=[]
            for pid in ('a','b'):
                for g in (1,2,4,8):
                    rows.append(dict(backend='statevector',precision='fp64',parallel_mode='shots',shots=1000,
                        protein_id=pid,gpus=g,status='failed' if pid=='b' and g==8 else 'complete',
                        average_energy_evaluation_time_s=999,
                        whole_protein_average_energy_evaluation_time_s=8/g if pid=='a' else 1000))
            write_whole_protein_scaling(root,rows)
            with (root/'whole_protein_scaling.csv').open() as stream:
                result=list(csv.DictReader(stream))
            self.assertEqual(len(result),4)
            for r in result:
                self.assertEqual(r['proteins'],'a')
                self.assertEqual(float(r['speedup_vs_1gpu']),int(r['gpus']))
                self.assertEqual(float(r['mean_whole_protein_evaluation_time_s']),8/int(r['gpus']))

if __name__=='__main__':unittest.main()
