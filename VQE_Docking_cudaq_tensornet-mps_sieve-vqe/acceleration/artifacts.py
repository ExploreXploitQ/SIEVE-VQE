"""Portable supplementary reconstruction metadata, saved before readout."""
from campaign_optimizer import optimizer_name
import hashlib
import json
import os
from pathlib import Path
import numpy as np


def jsonable(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,complex):return [value.real,value.imag]
    if isinstance(value,dict):return {str(k):jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [jsonable(v) for v in value]
    if isinstance(value,(str,int,float,bool)) or value is None:return value
    raise TypeError(type(value).__name__)


def save_artifacts(solver,params,hamiltonian,root,protein,manager,kernel=None):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    parameters=np.asarray(params,dtype=float)
    if not np.isfinite(parameters).all():raise ValueError('Nonfinite saved parameters')
    terms=[[label,float(complex(c).real),float(complex(c).imag)] for label,c in hamiltonian.to_list()]
    hfile=root/'analytic_hamiltonian.json';hfile.write_text(json.dumps(terms)+'\n')
    saved=manager.load() if manager is not None else None
    meta=dict(schema='analytic_mps_state.v1',protein_id=protein,method=os.environ['RECOVERY_METHOD'],
        optimizer=optimizer_name(),parameter_count=parameters.size,parameters=parameters.tolist(),
        hamiltonian_file=hfile.name,hamiltonian_sha256=hashlib.sha256(hfile.read_bytes()).hexdigest(),
        checkpoint=saved,shots=int(os.environ.get('VQE_SHOTS','-1')),readout_performed=False,shot_noise_enabled=int(os.environ.get('VQE_SHOTS','-1'))>0,backend='tensornet-mps-mqpu-shots',
        note='Optimized parameterized state before optional readout; original bond caps retained.')
    attrs=('reps','entanglement','su2_gates','param_order','_current_param_order',
        'selected_ops','cluster_selected_ops','cluster_params','clusters','blocks',
        'ops_a','ops_b','left_ops','right_ops','left_qubits','right_qubits',
        'schmidt_rank','stage_summaries','stage_plan','_block_params',
        'global_refinement','_hamiltonian_blocks_cache')
    for name in attrs:
        if hasattr(solver,name):
            try:meta[name]=jsonable(getattr(solver,name))
            except TypeError:pass
    if hasattr(solver,'algorithm_metadata'):meta['algorithm_metadata']=solver.algorithm_metadata()
    if hasattr(solver,'_algorithm_checkpoint_state'):meta['algorithm_state']=solver._algorithm_checkpoint_state()
    if kernel is not None:(root/'analytic_circuit.mlir').write_text(str(kernel)+'\n')
    tmp=root/'analytic_saved_state.tmp';tmp.write_text(json.dumps(jsonable(meta),indent=2)+'\n')
    os.replace(tmp,root/'analytic_saved_state.json')
