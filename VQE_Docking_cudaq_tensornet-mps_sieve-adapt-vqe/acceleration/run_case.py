"""One protein, one physical GPU, analytic MPS with a selected optimizer."""
import fcntl
import json
import hashlib
import os
from pathlib import Path
import runpy
import sys
import time
import traceback
from job_state import reserve_case
from record_storage import atomic_json, prepare_record_storage, repair_append_logs, logical_case_path, best_effort

from campaign_optimizer import optimizer_name, optimizer_key, OPTIMIZERS
from campaign_matrix import ADAPTIVE_METHODS, ENTANGLEMENTS

ROOT=Path(__file__).resolve().parents[1]
FILTERS={'seq-vqe':'baseline_linear','cvar-vqe':'cvar_vqe_linear',
         'sharc-vqe':'sharc_vqe_h12_linear','sieve-vqe':'sieve_vqe_linear'}


def selected_gpus():
    gpus=tuple(int(g) for g in os.environ.get('ANALYTIC_MPS_GPUS','0,1,2,3,4,5,6,7').split(','))
    if not gpus or len(set(gpus)) != len(gpus) or any(g not in range(8) for g in gpus):
        raise ValueError('Invalid analytic campaign GPU list')
    return gpus


def case_environment(job, case):
    method=job['method']
    pattern=job.get('entanglement','linear')
    if pattern == 'adapt' and method in ADAPTIVE_METHODS:
        pattern='linear'  # Auxiliary source setting; the ansatz uses its operator pool.
    if pattern not in ENTANGLEMENTS:
        raise ValueError(f'Unsupported entanglement: {pattern}')
    if int(job['gpu']) not in range(8):raise ValueError('Invalid manifest GPU')
    gpus=selected_gpus()
    gpu=str(os.environ.get('ANALYTIC_MPS_CAMPAIGN_GPU', gpus[int(job['gpu']) % len(gpus)]))
    if int(gpu) not in gpus:raise ValueError('Assigned GPU is outside this campaign')
    optimizer=job.get('optimizer',os.environ.get('ANALYTIC_MPS_OPTIMIZER','cobyla'))
    if optimizer not in OPTIMIZERS:raise ValueError(f'Unknown optimizer: {optimizer}')
    env=dict(os.environ)
    # Do not inherit another experiment's masks, manifests, strategy filters,
    # backend groups or algorithm overrides.
    for key in list(env):
        if key.startswith(('VQE_','CUDAQ_MPS_','CUDAQ_MQPU_','EQC_','EDEF_','CLUSTER_')):
            del env[key]
    env.update(ANALYTIC_MPS_OPTIMIZER=optimizer,CUDA_VISIBLE_DEVICES=gpu,VQE_VISIBLE_GPUS=gpu,VQE_ASSIGNED_GPU=gpu,
        VQE_NUM_GPUS='1',CUDAQ_MQPU_NGPUS='1',CUDAQ_MPS_NUM_GPUS='1',CUDAQ_MPS_HBATCH_NGPUS='1',
        VQE_CUDAQ_TARGET='tensornet-mps-mqpu-shots',VQE_BACKEND='shots',
        VQE_BACKEND_HBATCH='1',VQE_SURPLUS_GPU_MODE='hamiltonian_terms',
        VQE_GPU_SCHEDULE='blocks_then_backend_fixed_budget_shots',
        CUDAQ_MPS_ANALYTIC_MODE=os.environ.get('ANALYTIC_MPS_EXPECT_MODE','shared'),VQE_SHOTS=os.environ.get('VQE_SUITE_SHOTS','-1'),CUDAQ_MPS_ABS_CUTOFF='0',CUDAQ_MPS_RELATIVE_CUTOFF='0',VQE_SEED='0',VQE_ENTANGLEMENT=pattern,
        VQE_PROTEIN_MANIFEST=str(case/'protein_manifest.json'),RECOVERY_METHOD=method,
        VQE_ENABLE_CHECKPOINTS='1',VQE_CHECKPOINT_EVERY='1',
        ANALYTIC_MPS_TRACE_DIR=str(case), ANALYTIC_MPS_CENTRAL_STOP='1',
        ANALYTIC_MPS_IMMEDIATE_ENERGY_TOL=env.get('ANALYTIC_MPS_IMMEDIATE_ENERGY_TOL','1'),
        VQE_ENERGY_TOL='1',
        VQE_MAX_ITER=env.get('ANALYTIC_MPS_MAX_ITER','1000000'),VQE_MAX_EPOCHS=env.get('ANALYTIC_MPS_MAX_ITER','1000000'),
        ANALYTIC_MPS_METRICS=str(case/f'{optimizer}_evaluations.jsonl'),
        ANALYTIC_MPS_LBFGS_METRICS=str(case/'lbfgs_evaluations.jsonl'),
        ANALYTIC_MPS_SPSA_METRICS=str(case/'spsa_evaluations.jsonl'),
        ANALYTIC_MPS_LBFGS_MAX_ITER=env.get('ANALYTIC_MPS_MAX_ITER','1000000'),
        ANALYTIC_MPS_SPSA_MAX_ITER=env.get('ANALYTIC_MPS_MAX_ITER','1000000'),
        ANALYTIC_MPS_SPSA_STATE_DIR=str(case/'spsa_states'),
        ANALYTIC_MPS_BACKEND_METRICS=str(case/'backend_evaluations.jsonl'),
        EQC_CLIENT_GPUS=gpu,EQC_MAX_ITERATIONS=env.get('ANALYTIC_MPS_MAX_ITER','1000000'))
    if method in FILTERS:env['VQE_STRATEGY_FILTER']=FILTERS[method][:-len('linear')]+pattern
    # Preserve restored archived adaptive pools, partitions and outer-loop settings.
    outer=env.get('ANALYTIC_MPS_ADAPT_ENERGY_TOL','1')
    env.update(ANALYTIC_MPS_ADAPT_ENERGY_TOL=outer,CLUSTER_INNER_MAXITER=env['VQE_MAX_ITER'],CLUSTER_ADAPT_STEPS='12',
        CLUSTER_GRADIENT_THRESHOLD='0.001',CLUSTER_EIGENVALUE_THRESHOLD=outer,
        CLUSTER_SCF_SWEEPS='4',CLUSTER_SCF_ENERGY_TOL=outer,CLUSTER_SCF_PATIENCE='1',
        CLUSTER_MI_SAMPLES='4000',CLUSTER_MI_BURNIN='1000',CLUSTER_MI_BETA='1.0',
        CLUSTER_POOL_MAX='0',CLUSTER_MPS_MAX_BOND='4096',CLUSTER_READOUT_MAX_BOND='0',
        EDEF_ADAPT_STEPS='12',EDEF_GRADIENT_THRESHOLD='0.001',EDEF_EIGENVALUE_THRESHOLD=outer,
        EDEF_POOL_MAX='0',EDEF_SCHMIDT_RANK='2',EDEF_READOUT_LOCAL_TOP='64')
    return env


def main():
    case=logical_case_path(sys.argv[1])
    job=json.loads((case/'job.json').read_text());source=ROOT/'VQE_Docking'
    lock, reason = reserve_case(case, int(sys.argv[2]) if len(sys.argv)>2 else None)
    if reason:
        print(f'Skipping {case}: {reason}', flush=True)
        return
    prepare_record_storage(case)
    repair_append_logs(case)
    env=case_environment(job,case)
    os.environ.clear();os.environ.update(env)
    os.chdir(case)
    sys.path.insert(0,str(source))
    # Keep a complete immutable protocol record beside every job's outputs.
    protocol=dict(job,gpu=int(env['VQE_ASSIGNED_GPU']),optimizer=optimizer_name(),shots=int(env['VQE_SHOTS']),readout_performed=int(env['VQE_SHOTS'])>0,
        entanglement=('original operator pool' if job['method'] in ADAPTIVE_METHODS
                      else env['VQE_ENTANGLEMENT']),
        target=env['VQE_CUDAQ_TARGET'],max_iterations=int(env['VQE_MAX_ITER']),
        work_recording='vqe_work.v1',
        env={k:v for k,v in env.items()
        if k.startswith(('VQE_','CUDAQ_MPS_','CUDAQ_MQPU_','EQC_','EDEF_','CLUSTER_','ANALYTIC_MPS_'))},
        source=str(source.relative_to(ROOT)),start_time=time.time())
    if 'ANALYTIC_MPS_IMMEDIATE_ENERGY_TOL' in env:
        protocol['effective_energy_stopping']=dict(
            criterion='absolute difference between consecutive non-probe objective evaluations',
            tolerance=float(env['ANALYTIC_MPS_IMMEDIATE_ENERGY_TOL']),patience=0,window=0,
            scope='each optimizer solve, including partition/adaptive inner solves',
            outer_tolerance=float(env['ANALYTIC_MPS_ADAPT_ENERGY_TOL']),
            outer_scope='consecutive ADAPT/EDEF steps, SIEVE epochs and Cluster SCF sweeps')
    if optimizer_key()=='lbfgs':
        protocol['optimizer_settings']=dict(gradient=('reverse_all_v2' if os.environ.get('ANALYTIC_MPS_LBFGS_REVERSE_MODE') in ('required','hybrid')
                                                     else 'reverse_supported_else_central_difference'),
            derivative_target='analytic expectation (surrogate for sampled energies)' if int(env['VQE_SHOTS']) > 0 else 'analytic expectation',
            reverse_mode=os.environ.get('ANALYTIC_MPS_LBFGS_REVERSE_MODE','auto'),
            step=float(env.get('ANALYTIC_MPS_LBFGS_FD_STEP','1e-5')),
            ftol=float(env.get('ANALYTIC_MPS_LBFGS_FTOL','1e-9')),
            gtol=float(env.get('ANALYTIC_MPS_LBFGS_GTOL','1e-3')))
    elif optimizer_key()=='spsa':
        from spsa_optimizer import settings
        protocol['optimizer_settings']=settings()
    install=os.environ.get('ANALYTIC_MPS_BACKEND_INSTALL')
    if install:
        plugin=Path(install)/'lib/libnvqir-tensornet-mps-mqpu-shots.so'
        protocol['backend_acceleration']=dict(mode=env['CUDAQ_MPS_ANALYTIC_MODE'],
            library=str(plugin),sha256=hashlib.sha256(plugin.read_bytes()).hexdigest())
    previous=case/'protocol.json'
    if previous.exists():
        old=json.loads(previous.read_text())
        for key in ('method','protein_id','sequence','optimizer','shots','entanglement','target','optimizer_settings'):
            if key in old and old[key] != protocol[key]:
                raise RuntimeError(f'Incompatible resume setting {key}: {old[key]!r} -> {protocol[key]!r}; use a fresh case directory')
    atomic_json(case/'protocol.json',protocol)
    print(json.dumps({k:v for k,v in protocol.items() if k!='env'},indent=2),flush=True)
    import work_trace as work
    work.start(case, method=job['method'], protein_id=job['protein_id'],
               optimizer=optimizer_name(), shots=int(env['VQE_SHOTS']),
               entanglement=job.get('entanglement'), gpu=int(env['VQE_ASSIGNED_GPU']))
    try:
        if int(env['VQE_SHOTS']) == -1:
            from analytic_execution import install
        else:
            from sampled_execution import install
        from work_instrumentation import install as instrument, install_backend
        with work.Span('setup'):
            install(job['method'])
            instrument(job['method'])
            install_backend()
        with work.Span('case_execution'):
            runpy.run_path(str(source/'Main.py'),run_name='__main__')
        markers=list((case/'Result/process_data').glob('*/*/COMPLETED.json'))
        if not markers:raise RuntimeError('Main returned without a completed protein result')
        from summarize import summarize
        atomic_json(case/'energy_summary.json', summarize(case))
        work.stop('complete')
        from work_report import write_report
        report=write_report(case)
        if report['issues'] or report['unclosed_current_attempt']:
            raise RuntimeError('Work recording validation failed; see work_summary.json')
        atomic_json(case/'job_status.json',dict(status='complete',finished=time.time(),completion_markers=[str(p.relative_to(case)) for p in markers]))
    except BaseException:
        failure=traceback.format_exc()
        best_effort('interrupted work marker', work.stop, 'interrupted_or_failed')
        if (case/'work_events.jsonl').exists():
            from work_report import write_report
            try:write_report(case)
            except Exception as report_error:
                print(f'Could not summarize interrupted work ledger: {report_error}',file=sys.stderr)
        best_effort('failed job status', atomic_json, case/'job_status.json',dict(status='failed',finished=time.time(),traceback=failure))
        raise

if __name__=='__main__':main()
