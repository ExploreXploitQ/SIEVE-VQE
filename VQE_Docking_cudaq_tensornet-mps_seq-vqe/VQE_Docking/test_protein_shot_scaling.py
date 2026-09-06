"""CPU checks for fixed work, native shot evidence, timing integrity and resume."""
import copy
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import benchmark_protein_shot_scaling as b


class ScalingTests(unittest.TestCase):
    def test_default_matrix_and_work(self):
        with patch.dict(os.environ, {}, clear=True):
            proteins, gpus = b.selection()
            config = b.contract(proteins, gpus)
            cases = b.schedule(proteins, gpus)
        self.assertEqual(len(proteins), 55)
        self.assertEqual(len({p['sequence'] for p in proteins}), 50)
        self.assertEqual(gpus, list(range(1, 9)))
        self.assertEqual(len(set(cases)), 440)
        self.assertEqual(cases, b.schedule(proteins, gpus))
        self.assertEqual(config['timed_evaluations'], 10)
        self.assertEqual(config['independent_repeats'], 1)
        self.assertEqual(config['shots'], 1000000)
        self.assertIsNone(config['optimizer'])
        self.assertFalse(config['partitioning'])
        self.assertEqual({p['qubits'] for p in proteins}, {7,18,33,41,49,58,67,77,87,97})

    def test_masks_and_subset_are_explicit(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(b.gpu_pool_tokens(8), ['7','6','5','4','3','2','1','0'])
        with patch.dict(os.environ, {'VQE_VISIBLE_GPUS':'2,3'}, clear=True):
            self.assertEqual(b.gpu_pool_tokens(2), ['3','2'])
            with self.assertRaises(ValueError):
                b.gpu_pool_tokens(8)
        with patch.dict(os.environ, {'VQE_SEQ_SCALING_PROTEINS':'3ckz,4jpy',
                                     'VQE_SEQ_SCALING_GPU_COUNTS':'1,2'}, clear=True):
            ps, gs = b.selection()
            self.assertEqual(len(b.schedule(ps, gs)), 4)
        for env in [{'VQE_SEQ_SCALING_GPU_COUNTS':'2,4'},
                    {'VQE_SEQ_SCALING_PROTEINS':'3ckz,3ckz'},
                    {'VQE_SEQ_SCALING_PROTEINS':'unknown'}]:
            with patch.dict(os.environ, env, clear=True), self.assertRaises(ValueError):
                b.selection()

    def test_complete_hamiltonian_preserves_identity_and_small_terms(self):
        terms = b.canonicalize([('II', 3), ('ZZ', 2), ('ZI', 1e-20), ('IZ', 2), ('IZ',-2)])
        self.assertEqual(terms, [('II',3),('ZI',1e-20),('ZZ',2)])
        for term in [('X',1), ('Z',float('nan')), ('Z',1j)]:
            with self.assertRaises(ValueError):
                b.canonicalize([term])

    def test_trace_proves_shot_sharding_and_exact_budget(self):
        for g in range(1,9):
            counts = b.shot_counts(1000,g)
            self.assertEqual(sum(counts),1000)
            self.assertLessEqual(max(counts)-min(counts),1)
        log = 'shared diagonal sampling: 15 terms, 1000 total shots, 3 physical GPU shot shards\n'
        log += '\n'.join(f'worker {i}: CUDA device {i}, {s} shots, 15 shared terms'
                         for i,s in enumerate([334,333,333]))
        self.assertEqual(len(b.backend_trace(log,3,1000,15)['workers']),3)
        for invalid in [log.replace('334 shots','333 shots'),
                        log.replace('CUDA device 2','CUDA device 1'),
                        'Hamiltonian batch: 15 terms, 3 physical GPU workers']:
            with self.assertRaises(ValueError):
                b.backend_trace(invalid,3,1000,15)

    def fixture(self, directory):
        w = dict(num_qubits=7, max_bond=8, parameter_count=70,
                 parameters_sha256='params', hamiltonian_sha256='ham', term_count=15)
        reference = directory/'reference.json'
        b.write_json(reference, {'energies':[1.0]*10})
        job = dict(kind='sample',protein_id='3ckz',gpus=1,shots=1000000,gpu_uuids=['GPU-A'],
                   plugin_sha256='plugin',reference_path=str(reference),
                   reference_sha256=b.file_digest(reference))
        r = dict(job_sha256=b.digest(job),kind='sample',protein_id='3ckz',target=b.TARGET,
                 logical_qpus=1,physical_gpus=1,visible_gpu_uuids=['GPU-A'],num_qubits=7,
                 shots=1000000,measurement_seed=0,partitioning=False,optimizer=None,gate_noise=False,
                 parameter_count=70,parameters_sha256='params',hamiltonian_sha256='ham',
                 actual_evaluations=10,warmup_evaluations=3,loaded_plugin_sha256='plugin',
                 worker_setup_wall_s=.5,warmup_wall_s=.3,warmup_energies=[1.]*3,
                 energies=[1.2]*10,evaluation_times_s=[.1]*10,
                 evaluation_start_offsets_s=[i*.11 for i in range(10)],
                 evaluation_phase_wall_s=1.1,energy_evaluation_total_s=1.,
                 average_energy_evaluation_time_s=.1,phase_seconds_per_evaluation=.11,
                 backend_environment={k:v for k,v in b.child_environment(['GPU-A'],w).items()
                                      if k.startswith(('CUDAQ_MPS_','CUDAQ_MQPU_'))},
                 shots_per_gpu=[1000000],aggregate_shots=1000000,parallel_mode='backend_shot_sharding',
                 reference_energies=[1.]*10,energy_errors=[1.2-1.]*10,energy_rmse=1.2-1.,
                 mean_energy_error=1.2-1.)
        return w,job,r

    def test_exact_counts_timings_and_reference_validation(self):
        with tempfile.TemporaryDirectory() as d:
            w,job,r = self.fixture(Path(d))
            b.validate_worker(r,job,w)
            for key,value in [('actual_evaluations',9), ('shots',8000), ('physical_gpus',2),
                              ('energies',[1.]*9), ('evaluation_times_s',[float('nan')]*10),
                              ('average_energy_evaluation_time_s',.2),
                              ('evaluation_phase_wall_s',.5),
                              ('evaluation_start_offsets_s',[0.]*10),
                              ('reference_energies',[0.]*10), ('shots_per_gpu',[8000])]:
                bad = copy.deepcopy(r)
                bad[key] = value
                with self.subTest(key=key), self.assertRaises(ValueError):
                    b.validate_worker(bad,job,w)

    def test_completed_requires_matching_job_raw_files_and_success(self):
        with tempfile.TemporaryDirectory() as d:
            directory=Path(d)
            w,job,r=self.fixture(directory)
            for name in ['run.log','telemetry.jsonl','circuit.mlir']:
                (directory/name).write_text('evidence\n')
            r['driver']=dict(returncode=0,process_wall_s=3.,
                             log_sha256=b.file_digest(directory/'run.log'),
                             telemetry_sha256=b.file_digest(directory/'telemetry.jsonl'),
                             circuit_sha256=b.file_digest(directory/'circuit.mlir'))
            r['backend_evidence']=b.backend_trace('evidence',1,1000000,15)
            r['payload_sha256']=b.digest(r)
            b.write_json(directory/'result.json',r)
            self.assertIsNotNone(b.completed(directory,job,w))
            (directory/'run.log').write_text('changed\n')
            self.assertIsNone(b.completed(directory,job,w))
            (directory/'run.log').write_text('evidence\n')
            job['gpus']=2
            self.assertIsNone(b.completed(directory,job,w))

    def test_baselines_are_per_protein_and_missing_is_not_speedup(self):
        rows=[dict(protein_id=p,gpus=g,average_energy_evaluation_time_s=t,
                   evaluation_phase_wall_s=10*t,process_wall_s=10*t+2)
              for p,g,t in [('a',2,1.),('a',1,2.),('b',2,3.)]]
        b.scaling_rows(rows)
        self.assertEqual(rows[0]['energy_evaluation_speedup'],2.)
        self.assertEqual(rows[0]['strong_efficiency'],1.)
        self.assertNotEqual(rows[0]['process_speedup'],2.)
        self.assertIsNone(rows[2]['energy_evaluation_speedup'])

    def test_worker_failure_is_recorded_and_never_completed(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            w,job,_=self.fixture(root)
            directory=root/'cases'/'3ckz'/'1gpu'
            with patch.object(b.sys,'executable','/usr/bin/false'), \
                 patch.object(b,'telemetry',return_value={'at':b.now(),'foreign_compute_processes':[]}):
                with self.assertRaisesRegex(RuntimeError,'status 1'):
                    b.execute_trial(root,directory,job,w,[{'uuid':'GPU-A'}])
            self.assertTrue((directory/'FAILED.json').is_file())
            self.assertEqual(b.read_json(directory/'driver.json')['returncode'],1)
            self.assertFalse((directory/'result.json').exists())
            self.assertIsNone(b.completed(directory,job,w))

    def test_launcher_no_arguments_dry_run(self):
        env={k:v for k,v in os.environ.items() if not k.startswith(('VQE_', 'CUDA_VISIBLE'))}
        env['VQE_SEQ_SCALING_MODE']='dry-run'
        r=subprocess.run([str(b.PROJECT/'run.sh')],env=env,check=True,capture_output=True,text=True)
        plan=json.loads(r.stdout)
        self.assertEqual(plan['cases'],440)
        self.assertEqual(plan['timed_evaluations'],4400)
        r=subprocess.run([str(b.PROJECT/'run.sh'),'unexpected'],env=env,capture_output=True,text=True)
        self.assertEqual(r.returncode,2)


if __name__=='__main__':
    unittest.main()
