"""CPU integration tests: complete energies, block concurrency and exact counts."""
import copy
import os
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch

import benchmark_protein_shot_scaling as b
import fixed_partition_energy as p


class PartitionTests(unittest.TestCase):
    def workload(self, profile):
        terms = [("IIIIII",3.), ("IIIIZZ",2.), ("IIZZII",4.), ("ZZIIII",5.)]
        w = dict(num_qubits=6, terms=terms, term_count=4,
                 hamiltonian_sha256=b.digest(terms))
        return p.prepare_workload(w, profile, 10, b.digest)

    def test_lossless_components_and_identity(self):
        w = self.workload("sieve-vqe")
        self.assertEqual([r["qubits"] for r in w["blocks"]], [[0,1],[2,3],[4,5]])
        self.assertEqual(sum(len(r["terms"]) for r in w["blocks"]),4)
        self.assertIn(["II",3.],w["blocks"][0]["terms"])
        self.assertEqual(w["parameter_count"],60)
        self.assertEqual(len(w["parameters"]),10)
        adapt = self.workload("sieve-adapt-vqe")
        self.assertEqual(adapt["parameter_count"],6)
        self.assertEqual(adapt["max_bond"],1)
        self.assertTrue(all(op[0]=="ry" for block in adapt["blocks"] for op in block["operators"]))

    def test_groups_are_disjoint_and_use_every_requested_gpu(self):
        for g in [1,2,4]:
            w = self.workload("sieve-vqe")
            groups = p.gpu_groups(w,g)
            self.assertEqual(sorted(q for group in groups for q in group),list(range(g)))
            self.assertEqual([group[0] for group in groups],list(range(len(groups))))
            self.assertEqual(p.environment(w,g)["CUDAQ_MQPU_NGPUS"],str(g))

    def test_real_worker_control_flow_ten_complete_energies(self):
        for profile in ["sieve-vqe","sieve-adapt-vqe"]:
            for g in [1,2,4]:
                with self.subTest(profile=profile,gpus=g), tempfile.TemporaryDirectory() as tmp:
                    root=Path(tmp)
                    plugin=root/'cudaq/lib/libnvqir-tensornet-mps-mqpu-shots.so'
                    plugin.parent.mkdir(parents=True);plugin.write_text('CPU fixture')
                    w=self.workload(profile)
                    ref=root/'reference.json'
                    expected=[sum(sum(block['parameters'][i]) for block in w['blocks']) for i in range(10)]
                    b.write_json(ref,{'energies':expected})
                    uuids=[f'GPU-{i}' for i in range(g)]
                    job=dict(kind='sample',protein_id='fixture',gpus=g,shots=1000000,
                             gpu_uuids=uuids,plugin_sha256=b.file_digest(plugin),
                             reference_path=str(ref),reference_sha256=b.file_digest(ref),
                             worker_result_path=str(root/'worker_result.json'))
                    calls=[]
                    cudaq=types.ModuleType('cudaq');cudaq.__file__=str(root/'cudaq.py')
                    cudaq.set_target=lambda name:None
                    cudaq.set_random_seed=lambda seed:None
                    cudaq.get_target=lambda:types.SimpleNamespace(name=b.TARGET,num_qpus=lambda:g)
                    cudaq.num_available_gpus=lambda:g
                    def observe(kernel, ham, *params, **options):
                        calls.append((list(params),options))
                        time.sleep(.0001)
                        return types.SimpleNamespace(get=lambda:types.SimpleNamespace(expectation=lambda:sum(params)))
                    cudaq.observe_async=observe
                    qinfo=types.ModuleType('qiskit.quantum_info')
                    qinfo.SparsePauliOp=types.SimpleNamespace(from_list=lambda terms:terms)
                    convert=types.ModuleType('Qiskit_VQE.cudaq')
                    convert.qiskit_sparsepauliop_to_cudaq_spin=lambda op,**kwargs:op
                    ansatz=types.ModuleType('Qiskit_VQE.efficientsu2')
                    ansatz.efficient_su2_cudaq=lambda **kw:('kernel',list(range(10*kw['num_qubits'])),[])
                    adapt=types.ModuleType('Qiskit_VQE.adapt_vqe')
                    adapt._make_adapt_kernel=lambda n,ops:('adapt kernel',len(ops))
                    modules={'cudaq':cudaq,'qiskit':types.ModuleType('qiskit'),'qiskit.quantum_info':qinfo,
                             'Qiskit_VQE':types.ModuleType('Qiskit_VQE'),'Qiskit_VQE.cudaq':convert,
                             'Qiskit_VQE.efficientsu2':ansatz,'Qiskit_VQE.adapt_vqe':adapt}
                    read=Path.read_text
                    def fake_read(path,*args,**kwargs):
                        return str(plugin) if str(path)=='/proc/self/maps' else read(path,*args,**kwargs)
                    env=b.child_environment(uuids,w);env['CUDAQ_LOCAL']=str(root)
                    before_path=list(sys.path)
                    try:
                        with patch.dict(sys.modules,modules),patch.dict(os.environ,env,clear=True),patch.object(Path,'read_text',fake_read):
                            p.run_worker(job,w,b)
                            r=b.read_json(root/'worker_result.json')
                            p.validate_worker(r,job,w,b)
                            self.assertEqual(r['actual_evaluations'],10)
                            self.assertEqual(r['block_energy_evaluation_count'],30)
                            self.assertEqual(len(calls),3*(10+b.WARMUPS))
                            self.assertTrue(all(o['shots_count']==1000000 for _,o in calls))
                            self.assertEqual(r['energies'],expected)
                            for change in ['missing_block','wrong_sum','wrong_count','wrong_parameters','wrong_budget']:
                                bad=copy.deepcopy(r)
                                if change=='missing_block':bad['block_records'][0].pop()
                                elif change=='wrong_sum':bad['energies'][0]+=1
                                elif change=='wrong_count':bad['actual_evaluations']=9
                                elif change=='wrong_parameters':bad['block_records'][0][0]['parameters_sha256']='wrong'
                                else:bad['aggregate_shots_per_block']=1000
                                with self.assertRaises(ValueError):p.validate_worker(bad,job,w,b)
                    finally:sys.path[:]=before_path


if __name__=='__main__':unittest.main()
