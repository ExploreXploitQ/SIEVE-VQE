#!/usr/bin/env python3
"""Extend the unchanged 4jpy measurement engine to the 46 smaller proteins.

All workers, GPU grouping, timing, validation, and scaling formulas come from
benchmark_4jpy_block_shot_scaling. Only workload selection and orchestration
are new. No CUDA-Q module is imported by this controller.
"""
from __future__ import annotations

import csv
import fcntl
import json
import os
import math
import random
import statistics
from pathlib import Path
import re
import sys
import time

import benchmark_4jpy_block_shot_scaling as engine

from benchmark_4jpy_block_shot_scaling import (
    GPU_COUNTS, SHOT_COUNTS, WEAK_BASE_SHOTS, EVALUATIONS, WARMUPS, REPEATS,
    completed, timing_statistics, scaling_metrics, write_tsv, write_json, now,
    file_digest,
)

PROJECT = engine.PROJECT
CATALOG = PROJECT.parent / 'VQE_Docking_cudaq_tensornet-mps_seq-vqe/VQE_Docking/protein_scaling_catalog.json'
BLOCK_CATALOG = Path(__file__).with_name('remaining_protein_block_catalog.json')
LAUNCHER = PROJECT / 'run_remaining_block_shot_scaling.sh'
DEFAULT_ROOT = PROJECT / 'GPU_scaling_remaining_46_block_shots_linear_1000000_to_8000000_single_run'


def proteins():
    catalog = engine.read_json(CATALOG)['proteins']
    selected = sorted((row for row in catalog if row['qubits'] != 97),
                      key=lambda row: (row['qubits'], row['protein_id']))
    ids = [row['protein_id'] for row in selected]
    if (len(catalog) != 55 or len(selected) != 46 or len(ids) != len(set(ids))
            or any(not re.fullmatch(r'[a-z0-9]+', pid) for pid in ids)):
        raise ValueError('Expected the 46 distinct non-97-qubit proteins from the 55-protein catalog')
    partitions = engine.read_json(BLOCK_CATALOG)
    if partitions['source_catalog_sha256'] != engine.file_digest(CATALOG):
        raise ValueError('Protein catalog changed; regenerate and validate the block catalog')
    indexed = {p['protein_id']: p for p in partitions['proteins']}
    if len(indexed) != len(partitions['proteins']) or set(indexed) != set(ids):
        raise ValueError('Block catalog does not cover exactly the remaining 46 proteins')
    for original in selected:
        p = indexed[original['protein_id']]
        if any(p.get(key) != value for key, value in original.items()):
            raise ValueError('Block catalog protein metadata differs from the source catalog')
        groups = p['block_qubits']
        if (not groups or any(not group for group in groups)
                or [len(group) for group in groups] != p['block_sizes']
                or sorted(q for group in groups for q in group) != list(range(p['qubits']))
                or len(p['block_term_counts']) != len(groups)):
            raise ValueError('Invalid exact-block catalog')
    return [indexed[pid] for pid in ids]


def configuration_count(protein):
    return len(protein['block_sizes']) * len(engine.SHOT_COUNTS) * len(engine.GPU_COUNTS)


def configuration(protein):
    result = engine.contract()
    result.update(schema='remaining-protein-block-shot-matrix-v1', protein=protein['protein_id'],
                  sequence=protein['sequence'], protein_qubits=protein['qubits'],
                  block_sizes=protein['block_sizes'],
                  parameter_seeds=list(range(len(protein['block_sizes']))),
                  partition_policy='exact Hamiltonian connected components; zero dropped terms',
                  catalog_hamiltonian_sha256=protein['hamiltonian_sha256'])
    return result


def provenance():
    result = engine.provenance()
    for name, path in [('suite_launcher', LAUNCHER), ('suite_controller', Path(__file__)),
                       ('protein_catalog', CATALOG), ('exact_block_catalog', BLOCK_CATALOG)]:
        result['files'][name] = dict(path=str(path.resolve()), sha256=engine.file_digest(path))
    return result


def prepare(root, identity, protein):
    path = root / 'workload.json'
    if path.exists():
        saved = engine.read_json(path)
        if saved['identity'] != identity:
            raise ValueError(f'{protein["protein_id"]}: source/configuration changed; use a new VQE_REMAINING_BLOCK_SCALING_ROOT')
        if saved['workload_sha256'] != engine.digest(saved['workload']):
            raise ValueError('Cached workload failed its content hash')
        return saved
    import numpy as np
    from ground_truth_energy import build_hamiltonian, canonical_terms
    started = time.perf_counter()
    hamiltonian = build_hamiltonian(protein['sequence'])
    if hamiltonian.num_qubits != protein['qubits']:
        raise ValueError(f'{protein["protein_id"]}: qubit count differs from the catalog')
    catalog_hash = canonical_terms(hamiltonian)[2]
    if catalog_hash != protein['hamiltonian_sha256']:
        raise ValueError(f'{protein["protein_id"]}: Hamiltonian differs from the original catalog')
    terms = engine.canonicalize(hamiltonian.to_list())
    groups, local_terms = engine.exact_blocks(protein['qubits'], terms)
    if (groups != protein['block_qubits']
            or [len(local) for local in local_terms] != protein['block_term_counts']):
        raise ValueError(f'{protein["protein_id"]}: exact components differ from the validated block catalog')
    blocks = []
    for index, (group, local) in enumerate(zip(groups, local_terms)):
        parameters = np.random.default_rng(index).uniform(
            -np.pi, np.pi, (engine.EVALUATIONS, 10 * len(group))).tolist()
        blocks.append(dict(index=index, qubits=group, num_qubits=len(group),
                           terms=local, term_count=len(local), hamiltonian_sha256=engine.digest(local),
                           parameter_count=10 * len(group), parameters=parameters,
                           parameters_sha256=engine.digest(parameters)))
    workload = dict(protein=protein['protein_id'], sequence=protein['sequence'], num_qubits=protein['qubits'],
                    canonical_terms=len(terms), hamiltonian_sha256=engine.digest(terms),
                    catalog_hamiltonian_sha256=catalog_hash, crossing_terms=0,
                    reconstruction_verified=True, identity_assignment='block 0 only', blocks=blocks)
    saved = dict(identity=identity, created_at=engine.now(), workload=workload,
                 workload_sha256=engine.digest(workload), preparation_wall_s=time.perf_counter()-started)
    engine.write_json(path, saved)
    return saved


def trials(block_count):
    cases = [(b, s, p) for b in range(block_count) for s in SHOT_COUNTS for p in GPU_COUNTS]
    for repeat in range(REPEATS):
        order = list(cases)
        random.Random(20260904 + repeat).shuffle(order)
        for block, shots, gpus in order:
            yield block, shots, gpus, repeat


def case_path(root, block, block_qubits, shots, gpus, repeat):
    return root / f"block_{block}_{block_qubits}q" / f"{shots}shots" / f"{gpus}gpu" / f"repeat_{repeat}"


def make_job(root, saved, identity_sha, pool, block, shots, gpus, repeat, kind="sample"):
    directory = (root / "references" / f"block_{block}" if kind == "reference"
                 else case_path(root, block, saved["workload"]["blocks"][block]["num_qubits"], shots, gpus, repeat))
    job = dict(kind=kind, identity_sha256=identity_sha,
               workload_path=str(root / "workload.json"),
               workload_sha256=saved["workload_sha256"], block=block,
               shots=shots, gpus=gpus, repeat=repeat, measurement_seed=repeat,
               plugin_sha256=saved["identity"]["provenance"]["files"]["shots_plugin"]["sha256"],
               gpu_uuids=[row["uuid"] for row in pool[:gpus]],
               worker_result_path=str(directory / "worker_result.json"))
    if kind == "sample":
        job["reference_path"] = str(root / "references" / f"block_{block}" / "result.json")
        job["reference_sha256"] = file_digest(job["reference_path"])
    return directory, job


def summarize_protein(root, saved, experiment, plots=False):
    sizes = [b["num_qubits"] for b in saved["workload"]["blocks"]]
    expected = len(sizes) * len(SHOT_COUNTS) * len(GPU_COUNTS)
    rows, status, trial_rows = [], [], []
    pool = experiment["hardware"]
    for block in range(len(sizes)):
        for shots in SHOT_COUNTS:
            for gpus in GPU_COUNTS:
                results = []
                for repeat in range(REPEATS):
                    try:
                        directory, job = make_job(root, saved, experiment["identity_sha256"],
                                                  pool, block, shots, gpus, repeat)
                        result = completed(directory, job, saved["workload"]["blocks"][block])
                    except OSError:
                        result = None
                    status.append(dict(block=block, shots=shots, gpus=gpus, repeat=repeat,
                                       status="complete" if result else "pending_or_invalid"))
                    if result:
                        results.append(result)
                        trial_rows.append(dict(block=block, block_qubits=sizes[block],
                            shots=shots, gpus=gpus, repeat=repeat,
                            actual_evaluations=result["actual_evaluations"],
                            evaluation_phase_wall_s=result["evaluation_phase_wall_s"],
                            seconds_per_energy_evaluation=result["seconds_per_energy_evaluation"],
                            warmup_wall_s=result["warmup_wall_s"],
                            process_wall_s=result["driver"]["process_wall_s"],
                            energy_rmse=result["energy_rmse"],
                            shots_per_gpu=json.dumps(result["shots_per_gpu"])))
                if results:
                    row = dict(block=block, block_qubits=sizes[block], shots=shots, gpus=gpus,
                        completed_repeats=len(results), evaluations_per_repeat=EVALUATIONS,
                        energy_rmse=math.sqrt(statistics.mean(
                            error*error for r in results for error in r["energy_errors"])))
                    row.update(timing_statistics([r["seconds_per_energy_evaluation"] for r in results]))
                    rows.append(row)
    scaling_metrics(rows)
    fields = ["block", "block_qubits", "shots", "gpus", "completed_repeats",
              "evaluations_per_repeat", "mean_s_per_eval", "median_s_per_eval",
              "repeat_stddev_s", "ci95_low_s", "ci95_high_s", "shots_per_second",
              "same_shot_speedup", "strong_efficiency", "weak_efficiency",
              "scaled_shot_throughput_gain", "energy_rmse"]
    write_tsv(root / "matrix_summary.tsv", rows, fields)
    write_tsv(root / "weak_scaling_summary.tsv",
              [r for r in rows if r["shots"] == WEAK_BASE_SHOTS*r["gpus"]], fields)
    write_tsv(root / "trial_summary.tsv", trial_rows,
              ["block", "block_qubits", "shots", "gpus", "repeat", "actual_evaluations",
               "evaluation_phase_wall_s", "seconds_per_energy_evaluation", "warmup_wall_s",
               "process_wall_s", "energy_rmse", "shots_per_gpu"])
    write_tsv(root / "case_status.tsv", status, ["block", "shots", "gpus", "repeat", "status"])
    write_json(root / "summary.json", dict(rows=rows, status=status, updated_at=now()))
    complete = sum(r["completed_repeats"] == REPEATS for r in rows)
    (root / "REPORT.md").write_text(
        f"# {saved['workload']['protein']} block shot scaling\n\n"
        f"Complete configurations: {complete}/{expected}; "
        f"one run of {EVALUATIONS} timed evaluations per configuration; no repeats.\n\n"
        "Unit: evaluation-phase wall seconds / completed energy evaluations. Timing includes "
        "full observe execution and result reduction, after three warm-ups per process. "
        "Hamiltonian preparation, analytic references, validation and file I/O are excluded.\n\n"
        "Complete I/Z block Hamiltonians; linear EfficientSU2, four repetitions, bond cap 16; "
        "identical parameter sequences across the matrix. These are fixed evaluation workloads, "
        "not optimizer convergence experiments.\n\n"
        f"At fixed shots S: speedup = t(1,S)/t(P,S). On the S={WEAK_BASE_SHOTS}P diagonal: "
        f"weak efficiency = t(1,{WEAK_BASE_SHOTS})/t(P,{WEAK_BASE_SHOTS}P). "
        "Shots/second = S/t(P,S). P times weak efficiency is a scaled-work "
        "throughput gain, not fixed-work speedup. With the selected shot counts, "
        f"both weak-scaling points and fixed-shot comparisons use GPUs {', '.join(map(str, GPU_COUNTS))}.\n\n"
        "A flat weak curve alone can reflect fixed overhead when sampling is cheap. Check "
        "same-shot speedup before claiming GPU acceleration. This is single-block shot scaling, "
        "not full SIEVE epoch scaling.\n\n"
        "One independent run per configuration: no repeat-based error bars or confidence intervals. "
        "Energy RMSE is relative to analytic expectations at the same parameter vectors.\n")
    if plots:
        plot_results(root, rows, sizes)
    return complete


def plot_results(root, rows, sizes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    complete = [r for r in rows if r["completed_repeats"] == REPEATS]
    for metric, filename, ylabel in [
        ("mean_s_per_eval", "seconds_per_evaluation", "Seconds / energy evaluation"),
        ("same_shot_speedup", "strong_speedup", "Speedup at the same total shots"),
    ]:
        fig, axes = plt.subplots(1, len(sizes), squeeze=False, figsize=(5 * len(sizes), 4.5), constrained_layout=True)
        for block, ax in enumerate(axes.ravel()):
            for shots in SHOT_COUNTS:
                points = sorted([r for r in complete if r["block"] == block and r["shots"] == shots
                                 and r[metric] is not None], key=lambda r: r["gpus"])
                ax.plot([r["gpus"] for r in points], [r[metric] for r in points], "o-",
                        label=f"{shots} shots")
            if metric == "same_shot_speedup":
                ax.plot(GPU_COUNTS, GPU_COUNTS, "k--", label="Ideal")
            ax.set(title=f"Block {block}: {sizes[block]} qubits", xlabel="GPUs", ylabel=ylabel,
                   xticks=GPU_COUNTS)
            ax.grid(alpha=.25)
        axes.ravel()[-1].legend(fontsize=7)
        for extension in ("png", "pdf"):
            fig.savefig(root / f"{filename}.{extension}", dpi=180)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for block in range(len(sizes)):
        points = sorted([r for r in complete if r["block"] == block and r["shots"] == WEAK_BASE_SHOTS*r["gpus"]],
                        key=lambda r: r["gpus"])
        axes[0].plot([r["gpus"] for r in points], [r["mean_s_per_eval"] for r in points],
                     "o-", label=f"Block {block} ({sizes[block]}q)")
        efficient = [r for r in points if r["weak_efficiency"] is not None]
        axes[1].plot([r["gpus"] for r in efficient], [100*r["weak_efficiency"] for r in efficient],
                     "o-", label=f"Block {block} ({sizes[block]}q)")
    axes[0].set_ylabel("Seconds / energy evaluation (one run)")
    axes[1].set_ylabel("Weak efficiency (%)")
    axes[1].axhline(100, color="black", linestyle="--")
    for ax in axes:
        ax.set(xlabel=f"GPUs; total shots = {WEAK_BASE_SHOTS:,} × GPUs", xticks=GPU_COUNTS)
        ax.grid(alpha=.25)
        ax.legend()
    for extension in ("png", "pdf"):
        fig.savefig(root / f"weak_scaling.{extension}", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, len(sizes), squeeze=False, figsize=(4.7 * len(sizes), 4), constrained_layout=True)
    shot_index = {shots: index for index, shots in enumerate(SHOT_COUNTS)}
    gpu_index = {gpus: index for index, gpus in enumerate(GPU_COUNTS)}
    for block, ax in enumerate(axes.ravel()):
        grid = np.full((len(SHOT_COUNTS), len(GPU_COUNTS)), np.nan)
        for row in complete:
            if row["block"] == block:
                grid[shot_index[row["shots"]], gpu_index[row["gpus"]]] = row["mean_s_per_eval"]
        im = ax.imshow(grid, origin="lower", aspect="auto")
        ax.set(xticks=range(len(GPU_COUNTS)), xticklabels=GPU_COUNTS,
               yticks=range(len(SHOT_COUNTS)), yticklabels=SHOT_COUNTS,
               xlabel="GPUs", ylabel="Total shots", title=f"Block {block}: {sizes[block]}q")
        fig.colorbar(im, ax=ax, label="Seconds / energy evaluation")
    fig.savefig(root / "timing_matrix.png", dpi=180)
    plt.close(fig)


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
                                 protein_qubits=protein['qubits'], **row) for row in reader)
        if columns is not None:
            engine.write_tsv(root / filename, rows, ['protein_id', 'sequence', 'protein_qubits'] + columns)
    statuses, evaluations = [], []
    for protein in selected:
        folder = root / protein['protein_id']
        summary = engine.read_json(folder / 'summary.json') if (folder / 'summary.json').exists() else {}
        valid = [r for r in summary.get('status', []) if r['status'] == 'complete']
        statuses.append(dict(protein_id=protein['protein_id'], qubits=protein['qubits'],
                             blocks=len(protein['block_sizes']),
                             complete_configurations=len(valid), expected_configurations=configuration_count(protein),
                             status='complete' if len(valid) == configuration_count(protein) else 'pending_or_incomplete'))
        for case in valid:
            path = case_path(folder, case['block'], protein['block_sizes'][case['block']],
                             case['shots'], case['gpus'], case['repeat']) / 'result.json'
            result = engine.read_json(path)
            for index, (elapsed, energy, reference) in enumerate(zip(
                    result['evaluation_times_s'], result['energies'], result['reference_energies'])):
                evaluations.append(dict(protein_id=protein['protein_id'], block=case['block'],
                    protein_qubits=protein['qubits'], block_qubits=protein['block_sizes'][case['block']], shots=case['shots'], gpus=case['gpus'],
                    repeat=case['repeat'], evaluation=index, elapsed_s=elapsed,
                    energy=energy, reference_energy=reference, energy_error=energy-reference,
                    parameters_sha256=result['parameters_sha256'],
                    hamiltonian_sha256=result['hamiltonian_sha256'], result_path=str(path)))
    engine.write_tsv(root / 'protein_status.tsv', statuses, list(statuses[0]))
    fields = ['protein_id', 'protein_qubits', 'block', 'block_qubits', 'shots', 'gpus', 'repeat', 'evaluation',
              'elapsed_s', 'energy', 'reference_energy', 'energy_error', 'parameters_sha256',
              'hamiltonian_sha256', 'result_path']
    engine.write_tsv(root / 'energy_evaluations.tsv', evaluations, fields)
    completed = sum(r['complete_configurations'] for r in statuses)
    expected = sum(configuration_count(p) for p in selected)
    engine.write_json(root / 'suite_status.json', dict(updated_at=engine.now(), proteins=statuses,
        complete_configurations=completed, expected_configurations=expected, timed_sample_evaluations=len(evaluations)))
    (root / 'REPORT.md').write_text(
        '# Remaining 46 proteins: single-block shot scaling\n\n'
        f'Complete configurations: {completed}/{expected}; {len(evaluations)} recorded sampling evaluations.\n\n'
        'Proteins: ' + ', '.join(p['protein_id'] for p in selected) + '. The nine 97-qubit proteins use their existing separate runners.\n\n'
        'Partitions are exact Hamiltonian components: 7q proteins have one 7q block; '
        '18q proteins have two 9q blocks; 33q to 87q proteins have three blocks. '
        'No crossing Hamiltonian terms are removed. Every block runs separately at '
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
    blocks = saved['workload']['blocks']
    expected = len(blocks) * len(SHOT_COUNTS) * len(GPU_COUNTS)
    if mode == 'summary':
        summarize_protein(root, saved, experiment, plots=True)
        aggregate(suite_root, selected)
        return
    try:
        for block in range(len(blocks)):
            directory, job = make_job(root, saved, identity_sha, pool, block, -1, 1, 0, kind='reference')
            print(f'  Analytic reference: block {block} ({blocks[block]["num_qubits"]}q)', flush=True)
            engine.execute_trial(root, directory, job, saved['workload']['blocks'][block], pool)
        for index, (block, shots, gpus, repeat) in enumerate(trials(len(blocks)), 1):
            directory, job = make_job(root, saved, identity_sha, pool, block, shots, gpus, repeat)
            print(f'  [{index}/{expected * REPEATS}] {saved["workload"]["protein"]} '
                  f'block={block} shots={shots} GPUs={gpus}; 10 timed evaluations', flush=True)
            result = engine.execute_trial(root, directory, job, saved['workload']['blocks'][block], pool)
            print(f'    {result["seconds_per_energy_evaluation"]:.9f} s/evaluation; log: {directory / "run.log"}', flush=True)
            if index % 16 == 0:
                summarize_protein(root, saved, experiment)
                aggregate(suite_root, selected)
    finally:
        complete = summarize_protein(root, saved, experiment, plots=True)
        aggregate(suite_root, selected)
    if complete != expected:
        raise RuntimeError(f'{saved["workload"]["protein"]}: incomplete; rerun the launcher to resume')


def main():
    mode = os.environ.get('VQE_BLOCK_SCALING_MODE', 'run')
    if mode not in {'run', 'dry-run', 'prepare', 'summary'}:
        raise ValueError('VQE_BLOCK_SCALING_MODE must be run, dry-run, prepare, or summary')
    selected = proteins()
    root = Path(os.environ.get('VQE_REMAINING_BLOCK_SCALING_ROOT', DEFAULT_ROOT)).resolve()
    tokens = engine.gpu_pool_tokens()
    if mode == 'dry-run':
        print(json.dumps(dict(output=str(root), proteins=[configuration(p) for p in selected],
            configurations=sum(configuration_count(p) for p in selected),
            timed_sample_evaluations=sum(configuration_count(p) for p in selected)*engine.REPEATS*engine.EVALUATIONS,
            analytic_reference_processes=sum(len(p['block_sizes']) for p in selected),
            masks={p: tokens[:p] for p in engine.GPU_COUNTS}), indent=2))
        return
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'workload.json').exists():
        raise ValueError('Use a separate suite output directory, not an existing single-protein directory')
    with (root / '.controller.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sources = provenance()
        identity = dict(schema='remaining-46-protein-block-shot-suite-v1', proteins=[configuration(p) for p in selected], provenance=sources)
        manifest = root / 'suite.json'
        if manifest.exists() and engine.read_json(manifest) != identity:
            raise ValueError('Source/configuration changed; use a new VQE_REMAINING_BLOCK_SCALING_ROOT')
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
                print(f'  CPU validation passed: {protein["qubits"]} qubits, exact '
                      f'{protein["block_sizes"]} blocks, catalog Hamiltonian verified', flush=True)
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
                    raise ValueError('Experiment/hardware changed; use a new VQE_REMAINING_BLOCK_SCALING_ROOT')
                engine.write_json(path, experiment)
            run_protein(folder, saved, experiment, selected, root, mode)
        completed = aggregate(root, selected)
        expected = sum(configuration_count(p) for p in selected)
        print(f'Results: {root}; complete configurations: {completed}/{expected}', flush=True)
        if mode == 'run' and completed != expected:
            raise RuntimeError('Suite incomplete; rerun the launcher to resume')


if __name__ == '__main__':
    if len(sys.argv) != 1:
        raise SystemExit('Use run_remaining_block_shot_scaling.sh without arguments')
    main()
