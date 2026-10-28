"""Persist the exact returned best circuit before readout/structure processing."""
from campaign_optimizer import optimizer_name as campaign_optimizer_name
import hashlib
import json
import os
from pathlib import Path
import numpy as np


def atomic_json(path, value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item())+'\n')
    os.replace(tmp,path)


def export_state(solver, params, hamiltonian, root, protein, strategy, manager, ansatz):
    root=Path(root);params=np.asarray(params,dtype=float).reshape(-1);n=hamiltonian.num_qubits
    method=os.environ['RECOVERY_METHOD']
    blocks=getattr(solver,'_hamiltonian_blocks_cache',None)
    if blocks is None and method.startswith('sieve-'):
        blocks=solver._partition_hamiltonian_graph()
    blocks=blocks or [list(range(n))]
    if sorted(q for b in blocks for q in b)!=list(range(n)):raise ValueError('Invalid qubit partition')
    data=dict(schema='mps_recovery_state.v1',method=method,protein_id=protein,strategy=strategy,
        num_qubits=n,parameter_count=len(params),shots=-1,readout_shots=0,
        target='tensornet-mps-mqpu-shots',blocks=blocks,optimizer=campaign_optimizer_name(),
        early_stopping=dict(energy_tol=solver.energy_tol,patience=solver.patience,window=solver.window),
        source='fresh MPS recovery optimization; distinct from historical results/mps',
        parameter_file=f'Optimized_Parameters/final_params_{protein}.npy',
        max_iterations=os.environ.get('VQE_MAX_ITER','1000000'))
    if method in ('adapt-vqe','sieve-adapt-vqe'):
        saved=manager.load()
        if saved is None:raise ValueError('Adaptive circuit checkpoint missing')
        if not np.isfinite(saved['energy']):raise ValueError('Cannot export a nonfinite optimized energy')
        state=saved['state'];key='best_ops' if method=='adapt-vqe' else 'selected_ops'
        if key not in state:raise ValueError('Best adaptive operators missing')
        ops=state[key]
        np.testing.assert_array_equal(np.asarray(saved['best_params']),params)
        if len(ops)!=len(params):raise ValueError('Best operator/parameter count mismatch')
        for gate,q0,q1 in ops:
            if gate not in ('ry','rz','rzz') or not 0<=q0<n or (q1 is not None and not 0<=q1<n):
                raise ValueError('Invalid adaptive operator')
        data.update(reference_state='Hadamard on every qubit (|+>^n)',selected_ops=ops,
            gate_definition='ry/rz(theta); rzz(theta)=CX(q0,q1),Rz(theta,q1),CX(q0,q1)',
            parameter_layout='one angle per selected_ops entry, in saved order',
            gradient_threshold=solver.gradient_threshold,eigenvalue_threshold=solver.eigenvalue_threshold)
        local=[]
        for block in blocks:
            ids=[i for i,(_,a,b) in enumerate(ops) if a in block and (b is None or b in block)]
            local.append(dict(qubits=block,parameter_indices=ids,selected_ops=[
                [ops[i][0],block.index(ops[i][1]),None if ops[i][2] is None else block.index(ops[i][2])] for i in ids]))
        data['block_circuits']=local
        data['cross_block_operator_indices']=[i for i in range(len(ops)) if not any(i in b['parameter_indices'] for b in local)]
        atomic_json(root/'selected_operators.json',dict(selected_ops=ops,block_circuits=local))
    else:
        order=list(solver.param_order)
        if len(order)!=len(params):raise ValueError('Fixed parameter layout mismatch')
        data.update(reference_state='|0>^n',reps=solver.reps,su2_gates=list(solver.su2_gates),
            entanglement=solver.entanglement,parameter_order=order,
            global_refinement=solver.global_refinement,state_kind='product_of_block_circuits')
    data['cross_block_hamiltonian_terms'] = sum(sum(any(label[n-1-q] != 'I' for q in block) for block in blocks) > 1 for label, c in hamiltonian.to_list() if abs(c) > 1e-12)
    data['energy_note'] = 'Reevaluate the full Hamiltonian at this saved state; a cut optimization objective may omit cross-block terms.'
    terms=[[label,float(complex(c).real),float(complex(c).imag)] for label,c in hamiltonian.to_list()]
    atomic_json(root/'hamiltonian.json',terms)
    data['hamiltonian_sha256']=hashlib.sha256((root/'hamiltonian.json').read_bytes()).hexdigest()
    param_path=root/data['parameter_file']
    if not np.isfinite(params).all():raise ValueError('Nonfinite parameters')
    np.testing.assert_array_equal(np.load(param_path,allow_pickle=False),params)
    data['parameters_sha256']=hashlib.sha256(param_path.read_bytes()).hexdigest()
    (root/'parameterized_circuit.mlir').write_text(str(ansatz)+'\n')
    atomic_json(root/'saved_state.json',data)
    atomic_json(root/'STATE_READY.json',dict(schema=data['schema'],
        saved_state_sha256=hashlib.sha256((root/'saved_state.json').read_bytes()).hexdigest(),
        parameters_sha256=data['parameters_sha256']))
    print(f'[saved state] {protein}: {len(params)} parameters; complete circuit metadata saved',flush=True)
