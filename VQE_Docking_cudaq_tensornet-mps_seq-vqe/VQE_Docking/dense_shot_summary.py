"""Whole-protein wall-time scaling on the same completed protein cohort."""
from __future__ import annotations
import statistics
from dense_scaling_common import read_json, write_csv, write_json


def write_whole_protein_scaling(root, statuses):
    identity = root/'identity.json'
    counts = (read_json(identity)['configuration']['gpu_counts'] if identity.exists()
              else sorted({r['gpus'] for r in statuses}))
    groups = {}
    for row in statuses:
        key = (row['backend'], row['precision'], row['parallel_mode'], row['shots'])
        groups.setdefault(key, []).append(row)
    rows, cohorts = [], []
    for key, candidates in sorted(groups.items()):
        complete = {g:{} for g in counts}
        for r in candidates:
            if r['status']=='complete' and r['gpus'] in complete:
                complete[r['gpus']][r['protein_id']] = r
        ids = sorted(set.intersection(*(set(complete[g]) for g in counts))) if counts else []
        cohorts.append(dict(backend=key[0],precision=key[1],parallel_mode=key[2],shots=key[3],
            required_gpu_counts=counts,common_proteins=ids,
            excluded_proteins=sorted({r['protein_id'] for r in candidates}-set(ids))))
        if not ids or 1 not in counts:
            continue
        means = {g:statistics.mean(complete[g][p]['whole_protein_average_energy_evaluation_time_s']
                                  for p in ids) for g in counts}
        for g in counts:
            rows.append(dict(backend=key[0],precision=key[1],parallel_mode=key[2],shots=key[3],
                gpus=g,protein_count=len(ids),proteins=','.join(ids),
                mean_whole_protein_evaluation_time_s=means[g],speedup_vs_1gpu=means[1]/means[g],
                speed_increase_percent=100*(means[1]/means[g]-1)))
    write_csv(root/'whole_protein_scaling.csv', rows, ['backend','precision','parallel_mode','shots',
        'gpus','protein_count','proteins','mean_whole_protein_evaluation_time_s',
        'speedup_vs_1gpu','speed_increase_percent'])
    write_json(root/'whole_protein_scaling_cohort.json', dict(cohorts=cohorts,
        definition='Mean across the same proteins of ten timed whole-protein calls per protein; '
        'includes partition scheduling, IPC, sampling, reduction and energy aggregation. '
        'Excludes process startup, circuit setup, three warmup calls and output-file writes.'))
