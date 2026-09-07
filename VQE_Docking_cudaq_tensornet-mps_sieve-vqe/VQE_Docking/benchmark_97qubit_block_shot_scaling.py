#!/usr/bin/env python3
"""Extend the unchanged 4jpy measurement engine to the other 97-qubit proteins.

All workers, GPU grouping, timing, validation, and scaling formulas come from
benchmark_4jpy_block_shot_scaling. Only workload selection and orchestration
are new. No CUDA-Q module is imported by this controller.
"""
from __future__ import annotations

import csv
import fcntl
import json
import os
from pathlib import Path
import re
import sys
import time

import benchmark_4jpy_block_shot_scaling as engine

PROJECT = engine.PROJECT
CATALOG = PROJECT.parent / 'VQE_Docking_cudaq_tensornet-mps_seq-vqe/VQE_Docking/protein_scaling_catalog.json'
LAUNCHER = PROJECT / 'run_97qubit_block_shot_scaling.sh'
DEFAULT_ROOT = PROJECT / 'GPU_scaling_other_97qubit_block_shots_linear_1000000_to_8000000_single_run'


def proteins():
    rows = engine.read_json(CATALOG)['proteins']
    selected = sorted((row for row in rows if row['qubits'] == 97 and row['protein_id'] != '4jpy'),
                      key=lambda row: row['protein_id'])
    ids = [row['protein_id'] for row in selected]
    if not selected or len(ids) != len(set(ids)) or any(
            not re.fullmatch(r'[a-z0-9]+', pid) for pid in ids):
        raise ValueError('Invalid or empty 97-qubit protein catalog')
    return selected


def configuration(protein):
    result = engine.contract()
    result.update(schema='97qubit-block-shot-matrix-v1', protein=protein['protein_id'],
                  sequence=protein['sequence'], catalog_hamiltonian_sha256=protein['hamiltonian_sha256'])
    return result


def provenance():
    result = engine.provenance()
    for name, path in [('suite_launcher', LAUNCHER), ('suite_controller', Path(__file__)),
                       ('protein_catalog', CATALOG)]:
        result['files'][name] = dict(path=str(path.resolve()), sha256=engine.file_digest(path))
    return result


def prepare(root, identity, protein):
    path = root / 'workload.json'
    if path.exists():
        saved = engine.read_json(path)
        if saved['identity'] != identity:
            raise ValueError(f'{protein["protein_id"]}: source/configuration changed; use a new VQE_97Q_BLOCK_SCALING_ROOT')
        if saved['workload_sha256'] != engine.digest(saved['workload']):
            raise ValueError('Cached workload failed its content hash')
        return saved
    import numpy as np
    from ground_truth_energy import build_hamiltonian, canonical_terms
    started = time.perf_counter()
    hamiltonian = build_hamiltonian(protein['sequence'])
    if hamiltonian.num_qubits != 97:
        raise ValueError(f'{protein["protein_id"]}: expected 97 qubits')
    catalog_hash = canonical_terms(hamiltonian)[2]
    if catalog_hash != protein['hamiltonian_sha256']:
        raise ValueError(f'{protein["protein_id"]}: Hamiltonian differs from the original catalog')
    terms = engine.canonicalize(hamiltonian.to_list())
    groups, local_terms = engine.exact_blocks(97, terms)
    if [len(group) for group in groups] != engine.SIZES:
        raise ValueError(f'{protein["protein_id"]}: expected exact 25/36/36-qubit components')
    blocks = []
    for index, (group, local) in enumerate(zip(groups, local_terms)):
        parameters = np.random.default_rng(index).uniform(
            -np.pi, np.pi, (engine.EVALUATIONS, 10 * len(group))).tolist()
        blocks.append(dict(index=index, qubits=group, num_qubits=len(group),
                           terms=local, term_count=len(local), hamiltonian_sha256=engine.digest(local),
                           parameter_count=10 * len(group), parameters=parameters,
                           parameters_sha256=engine.digest(parameters)))
    workload = dict(protein=protein['protein_id'], sequence=protein['sequence'], num_qubits=97,
                    canonical_terms=len(terms), hamiltonian_sha256=engine.digest(terms),
                    catalog_hamiltonian_sha256=catalog_hash, crossing_terms=0,
                    reconstruction_verified=True, identity_assignment='block 0 only', blocks=blocks)
    saved = dict(identity=identity, created_at=engine.now(), workload=workload,
                 workload_sha256=engine.digest(workload), preparation_wall_s=time.perf_counter()-started)
    engine.write_json(path, saved)
    return saved


def summarize_protein(root, saved, experiment, plots=False):
    complete = engine.summarize(root, saved, experiment, plots=plots)
    # The legacy report has a fixed heading; its tables and plots use the
    # supplied workload and jobs. Give this report its actual protein name.
    report = root / 'REPORT.md'
    text = report.read_text()
    heading, rest = text.split('\n', 1)
    if heading != '# 4jpy block shot scaling':
        raise ValueError('Unexpected measurement-engine report format')
    report.write_text(f'# {saved["workload"]["protein"]} block shot scaling\n' + rest)
    return complete


def aggregate(root, selected):
    """Combine per-protein tables; scaling baselines never cross proteins."""
    for filename in ('matrix_summary.tsv', 'weak_scaling_summary.tsv',
                     'trial_summary.tsv', 'case_status.tsv'):
        rows, columns = [], None
        for protein in selected:
            path = root / protein['protein_id'] / filename
            if not path.exists():
                continue
            with path.open() as stream:
                reader = csv.DictReader(stream, delimiter='\t')
                if columns is not None and columns != reader.fieldnames:
                    raise ValueError('Inconsistent per-protein table columns')
                columns = reader.fieldnames
                rows.extend(dict(protein_id=protein['protein_id'], sequence=protein['sequence'],
                                 protein_qubits=97, **row) for row in reader)
        if columns is not None:
            engine.write_tsv(root / filename, rows, ['protein_id', 'sequence', 'protein_qubits'] + columns)
    statuses, evaluations = [], []
    for protein in selected:
        folder = root / protein['protein_id']
        summary = engine.read_json(folder / 'summary.json') if (folder / 'summary.json').exists() else {}
        valid = [r for r in summary.get('status', []) if r['status'] == 'complete']
        statuses.append(dict(protein_id=protein['protein_id'], qubits=97,
                             complete_configurations=len(valid), expected_configurations=engine.CONFIGURATION_COUNT,
                             status='complete' if len(valid) == engine.CONFIGURATION_COUNT else 'pending_or_incomplete'))
        for case in valid:
            path = engine.case_path(folder, case['block'], case['shots'], case['gpus'], case['repeat']) / 'result.json'
            result = engine.read_json(path)
            for index, (elapsed, energy, reference) in enumerate(zip(
                    result['evaluation_times_s'], result['energies'], result['reference_energies'])):
                evaluations.append(dict(protein_id=protein['protein_id'], block=case['block'],
                    block_qubits=engine.SIZES[case['block']], shots=case['shots'], gpus=case['gpus'],
                    repeat=case['repeat'], evaluation=index, elapsed_s=elapsed,
                    energy=energy, reference_energy=reference, energy_error=energy-reference,
                    parameters_sha256=result['parameters_sha256'],
                    hamiltonian_sha256=result['hamiltonian_sha256'], result_path=str(path)))
    engine.write_tsv(root / 'protein_status.tsv', statuses, list(statuses[0]))
    fields = ['protein_id', 'block', 'block_qubits', 'shots', 'gpus', 'repeat', 'evaluation',
              'elapsed_s', 'energy', 'reference_energy', 'energy_error', 'parameters_sha256',
              'hamiltonian_sha256', 'result_path']
    engine.write_tsv(root / 'energy_evaluations.tsv', evaluations, fields)
    completed = sum(r['complete_configurations'] for r in statuses)
    expected = len(selected) * engine.CONFIGURATION_COUNT
    engine.write_json(root / 'suite_status.json', dict(updated_at=engine.now(), proteins=statuses,
        complete_configurations=completed, expected_configurations=expected, timed_sample_evaluations=len(evaluations)))
    (root / 'REPORT.md').write_text(
        '# Other 97-qubit proteins: single-block shot scaling\n\n'
        f'Complete configurations: {completed}/{expected}; {len(evaluations)} recorded sampling evaluations.\n\n'
        'Proteins: ' + ', '.join(p['protein_id'] for p in selected) + '. 4jpy uses its existing separate runner.\n\n'
        'Each protein has three exact 25/36/36-qubit blocks. Every block runs separately at '
        '1M/2M/4M/8M total shots on 1/2/4/8 physical GPUs, with one logical QPU. '
        'This is shot parallelism only. Each case contains ten fixed energy evaluations, '
        'three excluded warmups, and one run with no independent repeats.\n\n'
        'Primary time: evaluation-phase wall seconds / 10. Raw individual-call durations, '
        'energies and analytic references are in energy_evaluations.tsv. Full phase, warmup '
        'and process times are in trial_summary.tsv and the per-case JSON records. '
        'Source/plugin hashes, parameters, GPU snapshots and native shot-sharding traces '
        'are retained in each protein folder.\n\n'
        'Strong speedup compares the same protein, block and total shots on one versus P GPUs. '
        'Weak efficiency follows (1 GPU,1M), (2,2M), (4,4M), (8,8M). '
        'These fixed evaluation workloads do not measure optimizer convergence. '
        'Recorded timings, including slow cases, are retained.\n')
    return completed


def run_protein(root, saved, experiment, selected, suite_root, mode):
    pool = experiment['hardware']
    identity_sha = experiment['identity_sha256']
    if mode == 'summary':
        summarize_protein(root, saved, experiment, plots=True)
        aggregate(suite_root, selected)
        return
    try:
        for block in range(len(engine.SIZES)):
            directory, job = engine.make_job(root, saved, identity_sha, pool, block, -1, 1, 0, kind='reference')
            print(f'  Analytic reference: block {block} ({engine.SIZES[block]}q)', flush=True)
            engine.execute_trial(root, directory, job, saved['workload']['blocks'][block], pool)
        for index, (block, shots, gpus, repeat) in enumerate(engine.trials(), 1):
            directory, job = engine.make_job(root, saved, identity_sha, pool, block, shots, gpus, repeat)
            print(f'  [{index}/{engine.TRIAL_COUNT}] {saved["workload"]["protein"]} '
                  f'block={block} shots={shots} GPUs={gpus}; 10 timed evaluations', flush=True)
            result = engine.execute_trial(root, directory, job, saved['workload']['blocks'][block], pool)
            print(f'    {result["seconds_per_energy_evaluation"]:.9f} s/evaluation; log: {directory / "run.log"}', flush=True)
            if index % 16 == 0:
                summarize_protein(root, saved, experiment)
                aggregate(suite_root, selected)
    finally:
        complete = summarize_protein(root, saved, experiment, plots=True)
        aggregate(suite_root, selected)
    if complete != engine.CONFIGURATION_COUNT:
        raise RuntimeError(f'{saved["workload"]["protein"]}: incomplete; rerun the launcher to resume')


def main():
    mode = os.environ.get('VQE_BLOCK_SCALING_MODE', 'run')
    if mode not in {'run', 'dry-run', 'prepare', 'summary'}:
        raise ValueError('VQE_BLOCK_SCALING_MODE must be run, dry-run, prepare, or summary')
    selected = proteins()
    root = Path(os.environ.get('VQE_97Q_BLOCK_SCALING_ROOT', DEFAULT_ROOT)).resolve()
    tokens = engine.gpu_pool_tokens()
    if mode == 'dry-run':
        print(json.dumps(dict(output=str(root), proteins=[configuration(p) for p in selected],
            configurations=len(selected)*engine.CONFIGURATION_COUNT,
            timed_sample_evaluations=len(selected)*engine.TRIAL_COUNT*engine.EVALUATIONS,
            analytic_reference_processes=len(selected)*len(engine.SIZES),
            masks={p: tokens[:p] for p in engine.GPU_COUNTS}), indent=2))
        return
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'workload.json').exists():
        raise ValueError('Use a separate suite output directory, not an existing single-protein directory')
    with (root / '.controller.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sources = provenance()
        identity = dict(schema='other-97qubit-block-shot-suite-v1', proteins=[configuration(p) for p in selected], provenance=sources)
        manifest = root / 'suite.json'
        if manifest.exists() and engine.read_json(manifest) != identity:
            raise ValueError('Source/configuration changed; use a new VQE_97Q_BLOCK_SCALING_ROOT')
        engine.write_json(manifest, identity)
        pool = None
        if mode == 'run':
            pool = engine.hardware_inventory()
            engine.require_idle(pool)
        for index, protein in enumerate(selected, 1):
            folder = root / protein['protein_id']
            print(f'[{index}/{len(selected)} proteins] {protein["protein_id"]}: {protein["sequence"]}; output: {folder}', flush=True)
            entry_identity = dict(configuration=configuration(protein), provenance=sources)
            saved = prepare(folder, entry_identity, protein)
            if mode == 'prepare':
                print('  CPU validation passed: 97 qubits, exact 25/36/36 blocks, catalog Hamiltonian verified', flush=True)
                continue
            path = folder / 'experiment.json'
            if mode == 'summary':
                if not path.exists():
                    print('  No GPU experiment recorded yet', flush=True)
                    continue
                experiment = engine.read_json(path)
                if experiment['identity'] != entry_identity:
                    raise ValueError('Experiment provenance changed')
            else:
                experiment = dict(identity=entry_identity, identity_sha256=engine.digest(entry_identity), hardware=pool)
                if path.exists() and engine.read_json(path) != experiment:
                    raise ValueError('Experiment/hardware changed; use a new VQE_97Q_BLOCK_SCALING_ROOT')
                engine.write_json(path, experiment)
            run_protein(folder, saved, experiment, selected, root, mode)
        completed = aggregate(root, selected)
        expected = len(selected)*engine.CONFIGURATION_COUNT
        print(f'Results: {root}; complete configurations: {completed}/{expected}', flush=True)
        if mode == 'run' and completed != expected:
            raise RuntimeError('Suite incomplete; rerun the launcher to resume')


if __name__ == '__main__':
    if len(sys.argv) != 1:
        raise SystemExit('Use run_97qubit_block_shot_scaling.sh without arguments')
    main()
