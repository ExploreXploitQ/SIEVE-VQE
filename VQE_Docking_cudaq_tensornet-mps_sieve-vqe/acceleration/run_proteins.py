"""Run this strategy on a list of proteins: one protein per process, one process per GPU at a time.

Each protein runs in <output>/<profile>/<optimizer>/<entanglement>/<protein_id>/ (profile: exact for
shots=-1, else <N>shots) and keeps every record there: parameters and energy of each evaluation,
optimizer steps, time per phase, memory, checkpoints and the final result. Finished proteins are
skipped; interrupted ones resume from their checkpoints when run again.
"""
import argparse
import collections
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from campaign_matrix import ADAPTIVE_METHODS, ENTANGLEMENTS
from campaign_optimizer import OPTIMIZERS
from job_state import is_complete
from record_storage import atomic_json

ROOT = Path(__file__).resolve().parents[1]
THREAD_LIMITS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')


def default_gpus():
    if os.environ.get('CUDA_VISIBLE_DEVICES'):
        return os.environ['CUDA_VISIBLE_DEVICES']
    count = len(subprocess.check_output(['nvidia-smi', '-L'], text=True).splitlines())
    return ','.join(map(str, range(count)))


def parse_args():
    catalog = json.loads((ROOT/'proteins.json').read_text())
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--proteins', help='comma-separated protein IDs (default: all of --dataset)')
    parser.add_argument('--dataset', choices=sorted({p['dataset'] for p in catalog['proteins']}), default='QDockBank')
    parser.add_argument('--shots', type=int, default=-1, help='-1: exact expectations, no readout; N > 0: N shots with readout')
    parser.add_argument('--optimizer', choices=sorted(OPTIMIZERS), default='cobyla')
    parser.add_argument('--entanglement', choices=ENTANGLEMENTS, default='linear',
                        help='fixed-ansatz pattern (ignored by adaptive strategies, which use their operator pool)')
    parser.add_argument('--energy-tol', type=float, default=1.0,
                        help='stop a solve when consecutive energies differ by less than this; also the outer-loop tolerance')
    parser.add_argument('--gpus', default=default_gpus(), help='comma-separated physical GPU indices')
    parser.add_argument('--output', type=Path, default=ROOT/'results')
    parser.add_argument('--dry-run', action='store_true', help='list the proteins without running them')
    args = parser.parse_args()
    if args.shots == 0 or args.shots < -1:
        parser.error('--shots must be -1 or positive')
    method = catalog['method']
    proteins = [p for p in catalog['proteins'] if p['dataset'] == args.dataset]
    if args.proteins:
        wanted = args.proteins.split(',')
        known = {p['protein_id']: p for p in catalog['proteins']}
        unknown = sorted(set(wanted) - set(known))
        if unknown:
            parser.error(f'unknown protein IDs: {unknown}')
        proteins = [known[p] for p in wanted]
    gpus = tuple(int(g) for g in args.gpus.split(','))
    if not gpus or len(set(gpus)) != len(gpus) or any(g not in range(8) for g in gpus):
        parser.error('--gpus must list distinct GPUs 0-7')
    entanglement = 'adapt' if method in ADAPTIVE_METHODS else args.entanglement
    return args, method, proteins, gpus, entanglement


def prepare_case(case, job):
    manifest = case/'job.json'
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if {k: v for k, v in old.items() if k != 'gpu'} != {k: v for k, v in job.items() if k != 'gpu'}:
            raise RuntimeError(f'{case} holds a different job; use another --output')
    atomic_json(manifest, job)
    protein = {k: v for k, v in job.items() if k not in ('method', 'gpu', 'entanglement', 'optimizer', 'dataset')}
    atomic_json(case/'protein_manifest.json', dict(proteins=[protein]))


def worker_preexec():
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG: die with the launcher
    if os.getppid() == 1:
        os._exit(1)


def main():
    args, method, proteins, gpus, entanglement = parse_args()
    profile = 'exact' if args.shots == -1 else f'{args.shots}shots'
    root = args.output.resolve()/profile/args.optimizer/entanglement
    queue = collections.deque()
    for p in proteins:
        case = root/p['protein_id']
        if is_complete(case):
            print(f'Complete, skipped: {case}', flush=True)
        else:
            queue.append((p, case))
    print(f'{method}: {len(queue)} proteins to run on GPUs {gpus}; shots={args.shots}, optimizer={args.optimizer}, '
          f'ansatz={entanglement}, |dE| < {args.energy_tol} stopping; records under {root}', flush=True)
    if args.dry_run or not queue:
        for p, case in queue:
            print(f"  {p['protein_id']} ({p['residues']} residues, {p['simulation_qubits']} qubits)")
        return 0
    if args.optimizer == 'lbfgs':
        import torch
        if not torch.version.cuda:
            raise RuntimeError('L-BFGS-B reverse gradients need CUDA-enabled PyTorch')
    base = {k: v for k, v in os.environ.items() if k not in THREAD_LIMITS}
    running, failed = {}, []

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)
    try:
        while queue or running:
            for gpu in gpus:
                if gpu in running or not queue:
                    continue
                p, case = queue.popleft()
                job = dict(p, method=method, entanglement=entanglement, optimizer=args.optimizer, gpu=gpu)
                case.mkdir(parents=True, exist_ok=True)
                prepare_case(case, job)
                env = dict(base, VQE_SUITE_SHOTS=str(args.shots), ANALYTIC_MPS_GPUS=','.join(map(str, gpus)),
                           CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(gpu), ANALYTIC_MPS_CAMPAIGN_GPU=str(gpu),
                           ANALYTIC_MPS_OPTIMIZER=args.optimizer, ANALYTIC_MPS_EXPECT_MODE='shared',
                           ANALYTIC_MPS_IMMEDIATE_ENERGY_TOL=str(args.energy_tol),
                           ANALYTIC_MPS_ADAPT_ENERGY_TOL=str(args.energy_tol),
                           ANALYTIC_MPS_LBFGS_REVERSE_MODE='required' if args.shots == -1 else 'hybrid')
                with (case/'run.log').open('a') as log:
                    process = subprocess.Popen([sys.executable, str(ROOT/'acceleration/run_case.py'), str(case)],
                                               env=env, stdout=log, stderr=subprocess.STDOUT,
                                               start_new_session=True, preexec_fn=worker_preexec)
                running[gpu] = (process, case)
                print(f"Started GPU {gpu}: {p['protein_id']}", flush=True)
            for gpu, (process, case) in list(running.items()):
                if process.poll() is None:
                    continue
                try:
                    os.killpg(process.pid, signal.SIGKILL)  # leftover children release the GPU
                except ProcessLookupError:
                    pass
                del running[gpu]
                ok = process.returncode == 0 and is_complete(case)
                if not ok:
                    failed.append(case)
                print(f"{'Finished' if ok else 'FAILED'} GPU {gpu}: {case.name} (exit {process.returncode}; log {case/'run.log'})",
                      flush=True)
            time.sleep(1)
    except KeyboardInterrupt:
        print('Stopping; interrupted proteins resume from their checkpoints on the next run.', flush=True)
        for process, _ in running.values():
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = time.monotonic()+60
        for process, _ in running.values():
            try:
                process.wait(timeout=max(0, deadline-time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        return 130
    print(f'{len(failed)} failed' + (': ' + ', '.join(c.name for c in failed) if failed else ''), flush=True)
    return int(bool(failed))


if __name__ == '__main__':
    raise SystemExit(main())
